"""Real pinned SAM2 smoke on development episode 0 only; public hashes/counts."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[4]
FOLDER = Path(__file__).resolve().parent

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def now():
    return datetime.now(timezone.utc).isoformat()

def worker():
    import av
    import numpy as np
    sys.path.insert(0, str(ROOT / "src"))
    from embodied_data.sam2_backend import Sam2Tracker
    source = ROOT / "data/raw/aloha-v21/videos/chunk-000/observation.images.top/episode_000000.mp4"
    frames, mapping = [], []
    with av.open(str(source)) as container:
        for index, frame in enumerate(container.decode(video=0)):
            if index in (0, 40, 80):
                rgb = frame.to_ndarray(format="rgb24")
                frames.append(rgb)
                mapping.append({"source_frame_index": index, "pts": frame.pts,
                    "time_base": str(frame.time_base), "timestamp_s": float(frame.pts * frame.time_base),
                    "rgb_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(), "shape": list(rgb.shape)})
            if index >= 80:
                break
    assert len(frames) == 3
    tracker = Sam2Tracker(ROOT / "checkpoints/sam2-tiny")
    prompts = [{"object_id": 1, "points": [[381, 263]], "labels": [1]},
               {"object_id": 2, "points": [[261, 286]], "labels": [1]}]
    start = time.perf_counter()
    outputs = tracker.track(frames, prompts)
    elapsed = time.perf_counter() - start
    masks = []
    assert len(outputs) == 3
    for expected_index, output in enumerate(outputs):
        assert output["sample_index"] == expected_index
        assert [o["object_id"] for o in output["objects"]] == [1, 2]
        for obj in output["objects"]:
            mask = obj["mask"]
            assert mask.dtype == np.bool_ and mask.shape == (480, 640)
            masks.append({"sample_index": expected_index, "object_id": obj["object_id"],
                "mask_sha256": hashlib.sha256(mask.tobytes()).hexdigest(), "foreground_pixels": int(mask.sum())})
    assert tracker.verify_unchanged()
    print(json.dumps({"status": "completed", "purpose": "real model execution smoke, not segmentation accuracy",
        "development_episode": 0, "frame_count": len(frames), "mask_count": len(masks),
        "source_video_sha256": sha(source), "source_frames": mapping,
        "prompt_provenance": "AI-assisted source-frame point selection, not human ground truth",
        "prompts": prompts, "model": tracker.metadata(), "masks": masks, "inference_elapsed_seconds": elapsed}, indent=2))

def main():
    if "--worker" in sys.argv:
        worker()
        return 0
    command = [sys.executable, "-B", str(Path(__file__).resolve()), "--worker"]
    record = {"schema_version": 1, "status": "running", "started_at": now(), "command": command,
        "python": sys.version, "script_sha256": sha(Path(__file__)),
        "backend_sha256": sha(ROOT / "src/embodied_data/sam2_backend.py"),
        "manifest_sha256": sha(ROOT / "data/manifests/sam2_model.json"),
        "stdout": "stdout.txt", "stderr": "stderr.txt"}
    with (FOLDER / "stdout.txt").open("xb") as out, (FOLDER / "stderr.txt").open("xb") as err:
        try:
            code = subprocess.run(command, cwd=ROOT, stdout=out, stderr=err, timeout=1800).returncode
        except subprocess.TimeoutExpired:
            code = 124
            err.write(b"smoke timeout\n")
    record.update(exit_code=code, status="completed" if code == 0 else "failed", finished_at=now(),
        backend_unchanged=record["backend_sha256"] == sha(ROOT / "src/embodied_data/sam2_backend.py"))
    with (FOLDER / "run.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(record, stream, indent=2)
        stream.write("\n")
    print(json.dumps({"status": record["status"], "exit_code": code, "record": str(FOLDER / "run.json")}))
    return code

if __name__ == "__main__":
    raise SystemExit(main())
