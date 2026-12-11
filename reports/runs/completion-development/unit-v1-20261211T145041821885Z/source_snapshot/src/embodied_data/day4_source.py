"""Independent fixed ten-episode Day 4 adapter; the Day 2 three-episode API is unchanged.

No download occurs during import. The loader preserves source rows and decoded
PTS and retains unknown physical units. Verify bytes before and after official
use; loading synthetic adapter fixtures alone does not establish source identity.
"""
from __future__ import annotations
from collections import Counter
import json
from pathlib import Path
import re
from .lerobot_adapter import (
    DATASET, REVISION, MAX_FRAMES, MAX_PARQUET_BYTES, REQUIRED_COLUMNS,
    verify_source_file, _jsonl, _decode_video, _normalize_numbers, _channel_names,
)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DIR = ROOT / "data/raw/aloha-v21-day4"
MANIFEST = ROOT / "data/manifests/aloha_day4_source.json"
EPISODE_INDICES = tuple(range(10))
ALLOWED_SOURCE_FILES = {"README.md", "meta/info.json", "meta/episodes.jsonl", "meta/tasks.jsonl"}
ALLOWED_SOURCE_FILES.update(f"data/chunk-000/episode_{i:06d}.parquet" for i in EPISODE_INDICES)
ALLOWED_SOURCE_FILES.update(f"videos/chunk-000/observation.images.top/episode_{i:06d}.mp4" for i in EPISODE_INDICES)


def day4_manifest(path=MANIFEST, max_file_bytes=8 * 1024 * 1024):
    path = Path(path)
    if path.stat().st_size > 128 * 1024:
        raise ValueError("Day 4 source manifest exceeds size bound")
    value = json.loads(path.read_text(encoding="utf-8"))
    if (type(value) is not dict or value.get("dataset_id") != DATASET
            or value.get("revision") != REVISION or value.get("source_type") != "simulation"
            or value.get("license_declared_by_dataset_card") != "MIT"
            or type(value.get("episode_indices")) is not list
            or any(type(i) is not int for i in value["episode_indices"])
            or value["episode_indices"] != list(EPISODE_INDICES)):
        raise ValueError("Day 4 manifest must identify the fixed ten simulation episodes")
    entries = value.get("files")
    if (type(entries) is not list or len(entries) != 24
            or any(type(e) is not dict or type(e.get("path")) is not str for e in entries)
            or {entry["path"] for entry in entries} != ALLOWED_SOURCE_FILES):
        raise ValueError("Day 4 manifest requires exactly the 24 allowed paths")
    for entry in entries:
        size, sha, blob = entry.get("expected_size_bytes"), entry.get("expected_sha256"), entry.get("git_blob_sha1")
        if type(size) is not int or not 0 < size <= max_file_bytes:
            raise ValueError("invalid Day 4 source-file size")
        if bool(sha) == bool(blob):
            raise ValueError("each source file needs exactly one official hash")
        if (sha and (type(sha) is not str or not re.fullmatch("[0-9a-f]{64}", sha))
                or blob and (type(blob) is not str or not re.fullmatch("[0-9a-f]{40}", blob))):
            raise ValueError("invalid official source hash")
    if type(value.get("total_expected_bytes")) is not int or sum(e["expected_size_bytes"] for e in entries) != value["total_expected_bytes"]:
        raise ValueError("Day 4 source total bytes disagree")
    return value


def verify_day4_dataset_files(data_dir: Path) -> dict[str, str]:
    """Return stable relative-path -> actual SHA256 for all 24 pinned inputs."""
    directory = Path(data_dir)
    return {e["path"]: verify_source_file(directory / e["path"], e)["sha256"]
            for e in day4_manifest()["files"]}


def load_day4_episodes(data_dir: Path) -> tuple[list[dict], dict]:
    """Preserve rows and inspect frames; call verify_day4_dataset_files before official use.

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
    for number in EPISODE_INDICES:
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
                      "source_integrity": "not_checked_by_loader; caller_must_use_verify_day4_dataset_files",
                      "units_status": "unknown; no metric geometry or physical-speed claims",
                      "dependencies": {"pyarrow": pyarrow.__version__, "av": av.__version__}, "episodes": audits}
