"""Fixed LeRobot v3 real ALOHA coffee, 50 episode groups and exact PTS samples."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
from .completion_assets import ROOT, verify_resource, resource_info


def episode_splits(seed=20261211):
    if type(seed) is not int: raise ValueError("integer seed required")
    order = sorted(range(50), key=lambda episode: hashlib.sha256(f"{seed}:{episode}".encode()).hexdigest())
    return {episode: ("development" if i < 30 else "validation" if i < 40 else "test") for i, episode in enumerate(order)}


def sample_indices(length, count=5):
    if type(length) is not int or type(count) is not int or not 2 <= count <= length: raise ValueError("invalid sample count")
    return [i*(length-1)//(count-1) for i in range(count)]


def load_coffee_tables(directory=None):
    """Return local source rows; callers must not publish individual trajectories."""
    import pyarrow.parquet as pq
    base = Path(directory) if directory is not None else ROOT / resource_info("coffee")["directory"]
    metadata = json.loads((base/"meta/info.json").read_text(encoding="utf-8"))
    if metadata["codebase_version"] != "v3.0" or metadata["total_episodes"] != 50 or metadata["total_frames"] != 55000 or metadata["fps"] != 50:
        raise ValueError("unexpected fixed coffee dataset metadata")
    episodes = pq.read_table(base/"meta/episodes/chunk-000/file-000.parquet").to_pylist()
    rows = pq.read_table(base/"data/chunk-000/file-000.parquet").to_pylist()
    if len(episodes) != 50 or len(rows) != 55000 or [x["episode_index"] for x in episodes] != list(range(50)): raise ValueError("episode table identity mismatch")
    groups = []
    for episode in episodes:
        eid = episode["episode_index"]
        start, end = episode["dataset_from_index"], episode["dataset_to_index"]
        batch = rows[start:end]
        if start != eid*1100 or end != start+1100 or len(batch) != episode["length"]: raise ValueError("episode range mismatch")
        if any(row["episode_index"] != eid or row["frame_index"] != i or row["index"] != start+i for i,row in enumerate(batch)):
            raise ValueError("source frame ordering mismatch")
        for field in ("observation.state","action"):
            array = np.asarray([row[field] for row in batch])
            if array.shape != (1100,14) or not np.isfinite(array).all(): raise ValueError("source state/action contract mismatch")
        timestamps = np.array([row["timestamp"] for row in batch], dtype=float)
        if not np.isfinite(timestamps).all() or np.any(np.diff(timestamps) <= 0) or np.max(np.abs(timestamps-np.arange(1100)/50)) > 1e-5: raise ValueError("source timestamp mismatch")
        prefix = "videos/observation.images.cam_high/"
        if episode[prefix+"chunk_index"] != 0 or episode[prefix+"file_index"] != 0: raise ValueError("unexpected video file")
        groups.append({"episode_id":eid,"source_start_index":start,"video_start_s":episode[prefix+"from_timestamp"],
                       "video_end_s":episode[prefix+"to_timestamp"],"timestamps_s":timestamps,
                       "state":np.asarray([r["observation.state"] for r in batch],dtype=float),
                       "action":np.asarray([r["action"] for r in batch],dtype=float),"task":episode["tasks"][0]})
    return groups


def extract_coffee_samples(output, *, directory=None, count=5):
    """Actually decode the complete selected camera stream once; save only samples."""
    import av
    from PIL import Image
    output = Path(output).resolve()
    if not output.is_relative_to((ROOT/"data/processed").resolve()): raise ValueError("source samples must remain local ignored data/processed")
    output.mkdir(parents=True, exist_ok=False)
    before = verify_resource("coffee", directory)
    base = Path(directory) if directory is not None else ROOT/resource_info("coffee")["directory"]
    groups = load_coffee_tables(base)
    wanted = {g["source_start_index"]+i:(g,i) for g in groups for i in sample_indices(1100,count)}
    samples, decoded, previous = [], 0, None
    with av.open(str(base/"videos/observation.images.cam_high/chunk-000/file-000.mp4")) as container:
        for index, frame in enumerate(container.decode(video=0)):
            decoded += 1
            if frame.pts is None or frame.time_base is None: raise ValueError("missing source video PTS")
            pts = float(frame.pts*frame.time_base)
            if previous is not None and pts <= previous: raise ValueError("nonmonotonic PTS")
            previous = pts
            if index not in wanted: continue
            group, local = wanted[index]
            if abs(pts-(group["video_start_s"]+group["timestamps_s"][local])) > .002: raise ValueError("video/table time alignment failed")
            rgb = frame.to_ndarray(format="rgb24")
            if rgb.shape != (480,640,3) or rgb.dtype != np.uint8: raise ValueError("source RGB shape")
            relative = f"episode-{group['episode_id']:03d}/frame-{local:04d}.png"
            path = output/relative
            path.parent.mkdir(exist_ok=True)
            Image.fromarray(rgb).save(path)
            samples.append({"episode_id":group["episode_id"],"frame_id":local,"global_frame_index":index,
                            "video_pts_s":pts,"episode_timestamp_s":float(group["timestamps_s"][local]),
                            "rgb_sha256":hashlib.sha256(rgb.tobytes(order="C")).hexdigest(),"image":relative,
                            "split":episode_splits()[group["episode_id"]]})
    if decoded != 55000 or len(samples) != 50*count or verify_resource("coffee",base) != before: raise ValueError("source length/integrity changed")
    record = {"source":before,"source_type":"real_robot","decoded_frames":decoded,"sampled_frames":len(samples),
              "frame_ids":sample_indices(1100,count),"sampling_scope":"sparse keyframes, not full-frame annotation",
              "physical_state_units":"unknown","intrinsics":None,"metric_depth":None,"samples":samples}
    (output/"samples.json").write_text(json.dumps(record,indent=2,allow_nan=False)+"\n",encoding="utf-8",newline="\n")
    return record
