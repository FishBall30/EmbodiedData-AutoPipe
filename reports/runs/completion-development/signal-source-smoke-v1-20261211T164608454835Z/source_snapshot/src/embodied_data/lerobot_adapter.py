"""Read three complete pinned ALOHA simulation episodes without inferring units."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from typing import Any

DATASET = "lerobot/aloha_sim_insertion_human"
REVISION = "a7de9cf6a59d1ad641d4c8e17e4f586abfe70580"
MAX_FRAMES = 100_000
MAX_PARQUET_BYTES = 32 * 1024 * 1024
REQUIRED_COLUMNS = ("episode_index", "frame_index", "timestamp", "observation.state", "action", "task_index")
ALLOWED_SOURCE_FILES = {"README.md", "meta/info.json", "meta/episodes.jsonl", "meta/tasks.jsonl"}
ALLOWED_SOURCE_FILES.update(f"data/chunk-000/episode_{i:06d}.parquet" for i in range(3))
ALLOWED_SOURCE_FILES.update(f"videos/chunk-000/observation.images.top/episode_{i:06d}.mp4" for i in range(3))


def verify_source_file(path: Path, entry: dict) -> dict:
    """Read-only integrity check shared by the fetcher and pipeline verifier."""
    expected_size = entry["expected_size_bytes"]
    if type(expected_size) is not int or not 0 < expected_size <= 64 * 1024 * 1024:
        raise ValueError("invalid expected source-file size")
    if path.stat().st_size != expected_size:
        raise ValueError(f"size mismatch for {entry['path']}; refusing overwrite")
    sha256 = hashlib.sha256()
    git_blob = hashlib.sha1(f"blob {expected_size}\0".encode("ascii"))
    with path.open("rb") as stream:
        while chunk := stream.read(65536):
            sha256.update(chunk)
            git_blob.update(chunk)
    actual_sha256, actual_git = sha256.hexdigest(), git_blob.hexdigest()
    if not entry.get("expected_sha256") and not entry.get("git_blob_sha1"):
        raise ValueError("source file has no expected hash")
    if entry.get("expected_sha256", actual_sha256) != actual_sha256 or entry.get("git_blob_sha1", actual_git) != actual_git:
        raise ValueError(f"hash mismatch for {entry['path']}; refusing overwrite")
    return {"path": entry["path"], "size_bytes": expected_size, "sha256": actual_sha256,
            "git_blob_sha1": actual_git, "verified": True}


def verify_dataset_files(data_dir: Path) -> dict[str, str]:
    """Verify all ten files against the repository's pinned official manifest."""
    manifest_path = Path(__file__).resolve().parents[2] / "data/manifests/aloha_source.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("dataset_id") != DATASET or manifest.get("revision") != REVISION:
        raise ValueError("source manifest does not match the pinned dataset revision")
    entries = manifest.get("files", [])
    if len(entries) != 10 or {entry.get("path") for entry in entries} != ALLOWED_SOURCE_FILES:
        raise ValueError("source manifest must contain exactly the ten allowed paths")
    return {entry["path"]: verify_source_file(Path(data_dir) / entry["path"], entry)["sha256"]
            for entry in entries}


def _jsonl(path: Path, key: str) -> dict:
    if path.stat().st_size > 4 * 1024 * 1024:
        raise ValueError("metadata exceeds size bound")
    rows = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        index = row.get(key)
        if type(index) is not int or index < 0 or index in rows:
            raise ValueError(f"invalid/duplicate {key} at metadata line {line_number}")
        rows[index] = row
    return rows


def _decode_video(path: Path) -> dict:
    import av

    pts = []
    sizes: Counter[tuple[int, int]] = Counter()
    try:
        with av.open(str(path)) as container:
            if len(container.streams.video) != 1:
                raise ValueError("expected exactly one video stream")
            stream = container.streams.video[0]
            fps = float(stream.average_rate) if stream.average_rate is not None else None
            codec = stream.codec_context.name
            for frame in container.decode(video=0):
                if len(pts) >= MAX_FRAMES:
                    raise ValueError("decoded frame count exceeds bound")
                # Only actual decoded PTS and time base are used. No fps fallback.
                base = frame.time_base if frame.time_base is not None else stream.time_base
                timestamp = float(frame.pts * base) if frame.pts is not None and base is not None else None
                pts.append(timestamp if timestamp is None or math.isfinite(timestamp) else None)
                sizes[(frame.width, frame.height)] += 1
    except (OSError, av.error.FFmpegError) as exc:
        raise ValueError(f"video decode failed for {path.name}: {type(exc).__name__}") from exc
    if not pts:
        raise ValueError("video contains no decoded frames")
    first_size = next(iter(sizes))
    return {"pts": pts, "decoded_frames": len(pts), "width": first_size[0], "height": first_size[1],
            "fps": fps, "codec": codec, "pts_available": sum(value is not None for value in pts),
            "frame_sizes": [{"width": w, "height": h, "count": count} for (w, h), count in sorted(sizes.items())]}


def _normalize_numbers(value: Any, counters: Counter) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        counters["nonfinite_replaced_with_null"] += 1
        return None
    if value is None:
        counters["source_null_values"] += 1
        return None
    if isinstance(value, (list, tuple)):
        return [_normalize_numbers(item, counters) for item in value]
    return value


def _channel_names(feature: dict) -> Any:
    names = feature.get("names")
    return names.get("motors") if isinstance(names, dict) else names


def load_episodes(data_dir: Path) -> tuple[list[dict], dict]:
    """Preserve rows and inspect frames; call verify_dataset_files before official use.

    Separating byte verification permits synthetic reader tests without falsely
    treating synthetic files as official source bytes. The pipeline must verify
    integrity before attributing its actual inputs to the pinned revision.
    """
    import pyarrow
    import pyarrow.parquet as pq
    import av
    from .quality import split_group

    data_dir = Path(data_dir)
    info_path = data_dir / "meta/info.json"
    if info_path.stat().st_size > 1024 * 1024:
        raise ValueError("info metadata exceeds size bound")
    info = json.loads(info_path.read_text(encoding="utf-8"))
    if info.get("codebase_version") != "v2.1" or info.get("fps") != 50:
        raise ValueError("adapter expects the pinned v2.1 source with nominal 50 fps")
    features = info.get("features")
    if not isinstance(features, dict):
        raise ValueError("source feature metadata is missing")
    for key in ("observation.state", "action"):
        if features.get(key, {}).get("shape") != [14]:
            raise ValueError(f"source metadata must declare a 14-dimensional {key}")
    episode_metadata = _jsonl(data_dir / "meta/episodes.jsonl", "episode_index")
    tasks = _jsonl(data_dir / "meta/tasks.jsonl", "task_index")
    episodes, audits = [], []
    for number in range(3):
        if number not in episode_metadata:
            raise ValueError(f"metadata missing episode {number}")
        parquet_path = data_dir / f"data/chunk-000/episode_{number:06d}.parquet"
        if parquet_path.stat().st_size > MAX_PARQUET_BYTES:
            raise ValueError("parquet file exceeds size bound")
        parquet = pq.ParquetFile(parquet_path)
        columns = parquet.schema_arrow.names
        missing = sorted(set(REQUIRED_COLUMNS) - set(columns))
        if missing:
            raise ValueError("missing required columns: " + ", ".join(missing))
        if not 0 < parquet.metadata.num_rows <= MAX_FRAMES:
            raise ValueError("parquet episode row count is empty or exceeds bound")
        rows = parquet.read(columns=list(REQUIRED_COLUMNS)).to_pylist()
        if any(type(row["episode_index"]) is not int or row["episode_index"] != number for row in rows):
            raise ValueError(f"episode_index mismatch in episode {number}")
        video = _decode_video(data_dir / f"videos/chunk-000/observation.images.top/episode_{number:06d}.mp4")
        frames = []
        counters: Counter = Counter()
        dimensions = {"state": Counter(), "action": Counter()}
        task_indices = set()
        for row in rows:
            index = row["frame_index"]
            available = type(index) is int and 0 <= index < video["decoded_frames"]
            state = _normalize_numbers(row["observation.state"], counters)
            action = _normalize_numbers(row["action"], counters)
            for key, values in (("state", state), ("action", action)):
                dimensions[key][str(len(values)) if isinstance(values, list) else "missing_or_invalid"] += 1
            task_index = row["task_index"]
            task_indices.add(task_index if type(task_index) is int else None)
            frames.append({"frame_index": index, "timestamp": _normalize_numbers(row["timestamp"], counters),
                           "state": state, "action": action, "rgb_valid": available,
                           "rgb_timestamp": video["pts"][index] if available else None})
        task_labels = sorted({tasks[index]["task"] for index in task_indices
                              if index in tasks and isinstance(tasks[index].get("task"), str)})
        unresolved_tasks = sum(1 for index in task_indices if index not in tasks or not isinstance(tasks[index].get("task"), str))
        task = task_labels[0] if len(task_labels) == 1 and not unresolved_tasks else None
        episode_id = f"aloha-{number:06d}"
        state_semantics = "Source observed joint/gripper channels; physical units and end-effector XYZ are not established."
        action_semantics = "Source action joint/gripper channels, not measured state; units and absolute/incremental command semantics are unverified."
        normalized = {
            "schema_version": 1, "episode_id": episode_id, "original_episode_id": episode_id,
            "source_type": "simulation", "source_revision": REVISION, "group_id": episode_id,
            "split": split_group(episode_id), "task": task, "nominal_fps": 50, "timestamp_unit": "s",
            "state": {"dimension": 14, "unit": "unknown", "semantics": state_semantics},
            "action": {"dimension": 14, "unit": "unknown", "semantics": action_semantics},
            "capabilities": {"rgb": True, "depth": "absent", "intrinsics": False, "extrinsics": False, "mask": False},
            "frames": frames,
        }
        episodes.append(normalized)
        audits.append({"episode_id": episode_id, "original_episode_index": number,
                       "split": normalized["split"], "parquet_rows": len(rows),
                       "metadata_frames": episode_metadata[number].get("length"),
                       "metadata_length_matches": episode_metadata[number].get("length") == len(rows),
                       "state_dimensions": dict(dimensions["state"]), "action_dimensions": dict(dimensions["action"]),
                       "decoded_frames": video["decoded_frames"], "decoded_width": video["width"],
                       "decoded_height": video["height"], "decoded_fps": video["fps"], "video_codec": video["codec"],
                       "pts_available": video["pts_available"], "frame_sizes": video["frame_sizes"],
                       "rows_with_rgb": sum(row["rgb_valid"] for row in frames),
                       "known_columns": columns, "task_labels": task_labels, "unknown_task_indices": unresolved_tasks,
                       "value_normalization": dict(counters)})
    return episodes, {"schema_version": 1, "dataset_id": DATASET, "source_revision": REVISION,
                      "source_type": "simulation", "episode_count": len(episodes),
                      "source_feature_names": list(features), "source_state_names": _channel_names(features["observation.state"]),
                      "source_action_names": _channel_names(features["action"]),
                      "source_integrity": "not_checked_by_loader; caller_must_use_verify_dataset_files",
                      "units_status": "unknown; no metric geometry or physical-speed claims",
                      "dependencies": {"pyarrow": pyarrow.__version__, "av": av.__version__}, "episodes": audits}
