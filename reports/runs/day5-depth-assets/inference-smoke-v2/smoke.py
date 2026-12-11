"""Real local checkpoint + existing simulation RGB; aggregate-only smoke evidence."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import sys
import time

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
import av
import numpy as np
from embodied_data.depth_backend import DepthEstimator

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    path = ROOT / "data/raw/aloha-v21-day4/videos/chunk-000/observation.images.top/episode_000000.mp4"
    with av.open(str(path)) as container:
        frame = next(container.decode(video=0))
        rgb = frame.to_ndarray(format="rgb24")
        pts = frame.pts
        time_base = str(frame.time_base)
        timestamp = float(frame.pts * frame.time_base)
    original = rgb.copy()
    begin = time.perf_counter()
    estimator = DepthEstimator()
    load_seconds = time.perf_counter() - begin
    begin = time.perf_counter()
    first = estimator.infer(rgb)
    first_seconds = time.perf_counter() - begin
    begin = time.perf_counter()
    second = estimator.infer(rgb)
    second_seconds = time.perf_counter() - begin
    assert first.dtype == np.float32 and first.shape == rgb.shape[:2]
    assert np.isfinite(first).all() and np.array_equal(first, second)
    assert np.array_equal(rgb, original) and estimator.verify_unchanged()
    result = {
        "scope": "real pretrained CPU relative-depth inference on one development simulation frame, not accuracy or metric-scale validation",
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "model": estimator.metadata(),
        "input": {"source_type": "simulation", "split": "development", "video": path.relative_to(ROOT).as_posix(),
                  "video_sha256": sha(path), "frame_index": 0, "pts": pts, "time_base": time_base,
                  "timestamp_s": timestamp, "rgb_shape": list(rgb.shape),
                  "rgb_sha256": hashlib.sha256(rgb.tobytes(order="C")).hexdigest()},
        "output": {"shape": list(first.shape), "dtype": str(first.dtype),
                   "finite_pixels": int(np.isfinite(first).sum()), "negative_pixels": int((first < 0).sum()),
                   "zero_pixels": int((first == 0).sum()), "min": float(first.min()), "max": float(first.max()),
                   "raw_float32_sha256": hashlib.sha256(first.tobytes(order="C")).hexdigest(),
                   "second_raw_float32_sha256": hashlib.sha256(second.tobytes(order="C")).hexdigest()},
        "load_seconds": load_seconds, "first_inference_seconds": first_seconds,
        "second_inference_seconds": second_seconds, "repeat_exact": True,
        "input_unchanged": True, "model_assets_unchanged": True,
        "metric_depth_accuracy": None, "calibration": None,
    }
    destination = Path(__file__).with_name("result.json")
    with destination.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(result, allow_nan=False))

if __name__ == "__main__":
    main()
