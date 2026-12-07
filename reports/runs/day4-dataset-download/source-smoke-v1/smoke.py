"""Verify/decode the ten actual episodes and create local-only first-frame views."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[4]
FOLDER = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def worker():
    sys.path.insert(0, str(ROOT / "src"))
    from embodied_data.day4_source import DEFAULT_DIR, verify_day4_dataset_files, load_day4_episodes
    from embodied_data.lerobot_adapter import verify_dataset_files, load_episodes
    import av
    import numpy as np
    from PIL import Image, ImageDraw
    start = time.perf_counter()
    inputs = verify_day4_dataset_files(DEFAULT_DIR)
    old_inputs = verify_dataset_files(ROOT / "data/raw/aloha-v21")
    if any(inputs[name] != value for name, value in old_inputs.items()):
        raise ValueError("expanded source changed an original Day 2 input")
    episodes, audit = load_day4_episodes(DEFAULT_DIR)
    original, original_audit = load_episodes(ROOT / "data/raw/aloha-v21")
    if episodes[:3] != original or audit["episodes"][:3] != original_audit["episodes"]:
        raise ValueError("the first three episodes changed semantics")
    destination = ROOT / "data/processed/day4-prompt-inspection"
    destination.mkdir(parents=True, exist_ok=False)
    first_frames = []
    images = {}
    for number in range(10):
        video = DEFAULT_DIR / f"videos/chunk-000/observation.images.top/episode_{number:06d}.mp4"
        with av.open(str(video)) as container:
            if len(container.streams.video) != 1:
                raise ValueError("expected one video stream")
            frame = next(container.decode(video=0))
            base = frame.time_base if frame.time_base is not None else container.streams.video[0].time_base
            if frame.pts is None or base is None:
                raise ValueError("first frame PTS unavailable")
            rgb = np.ascontiguousarray(frame.to_ndarray(format="rgb24"))
            if rgb.dtype != np.uint8 or rgb.shape != (480, 640, 3):
                raise ValueError("unexpected frame RGB profile")
            image = Image.fromarray(rgb)
            name = f"episode-{number}.png"
            image.save(destination / name)
            images[number] = image
            first_frames.append({"episode_index": number, "frame_index": 0,
                "width": 640, "height": 480, "timestamp": float(frame.pts * base),
                "pts": frame.pts, "time_base": str(base),
                "rgb_sha256": hashlib.sha256(rgb.tobytes(order="C")).hexdigest(),
                "rgb_hash_definition": "decoded rgb24 uint8 HWC C-order bytes; not PNG file hash",
                "png_path": name, "png_sha256": digest(destination / name)})
    sheet = Image.new("RGB", (1280, 4 * 504), "#202020")
    draw = ImageDraw.Draw(sheet)
    for position, number in enumerate(range(3, 10)):
        x, y = (position % 2) * 640, (position // 2) * 504
        draw.text((x + 8, y + 5), f"episode {number}, frame 0 | original 640x480 | prompts pending", fill="white")
        sheet.paste(images[number], (x, y + 24))
    sheet.save(destination / "contact-sheet.png")
    first = {"schema_version": 1, "scope": "local prompt selection views, not human truth or model evaluation",
        "source_manifest_sha256": digest(ROOT / "data/manifests/aloha_day4_source.json"),
        "source_inputs_sha256": inputs, "frames": first_frames}
    (destination / "first_frames.json").write_text(json.dumps(first, indent=2) + "\n", encoding="utf-8", newline="\n")
    if verify_day4_dataset_files(DEFAULT_DIR) != inputs:
        raise ValueError("source changed during decode")
    report = {"status": "completed", "actual_source_decoding": True, "model_inference_performed": False,
        "episode_count": len(episodes), "parquet_rows": sum(len(e["frames"]) for e in episodes),
        "decoded_video_frames": sum(e["decoded_frames"] for e in audit["episodes"]),
        "splits": dict(Counter(e["split"] for e in episodes)),
        "source_input_files": len(inputs), "source_unchanged_during_run": True,
        "first_three_inputs_and_normalized_outputs_unchanged": True,
        "dependencies": {name: importlib.metadata.version(name) for name in ("pyarrow", "av", "numpy", "pillow")},
        "local_only_directory": destination.relative_to(ROOT).as_posix(),
        "local_only_outputs_sha256": {p.name: digest(p) for p in sorted(destination.iterdir()) if p.is_file()},
        "first_frame_count": len(first_frames), "human_review_status": "pending",
        "elapsed_seconds": time.perf_counter() - start}
    print(json.dumps(report, indent=2, allow_nan=False))


def main():
    if "--worker" in sys.argv:
        worker()
        return 0
    command = [sys.executable, "-B", str(Path(__file__).resolve()), "--worker"]
    record = {"status": "running", "started_at": datetime.now(timezone.utc).isoformat(),
        "command": command, "script_sha256": digest(__file__), "execution_snapshot_sha256": {}}
    for relative in ("src/embodied_data/day4_source.py", "src/embodied_data/lerobot_adapter.py", "data/manifests/aloha_day4_source.json"):
        name = Path(relative).name + ".executed"
        payload = (ROOT / relative).read_bytes()
        with (FOLDER / name).open("xb") as stream:
            stream.write(payload)
        record["execution_snapshot_sha256"][name] = hashlib.sha256(payload).hexdigest()
    with (FOLDER / "stdout.txt").open("xb") as out, (FOLDER / "stderr.txt").open("xb") as err:
        try:
            code = subprocess.run(command, cwd=ROOT, stdout=out, stderr=err, timeout=180).returncode
        except subprocess.TimeoutExpired:
            code = 124
            err.write(b"\nsource smoke timed out\n")
    record.update(status="completed" if code == 0 else "failed", exit_code=code,
                  finished_at=datetime.now(timezone.utc).isoformat())
    with (FOLDER / "run.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(record, stream, indent=2)
        stream.write("\n")
    print(json.dumps({"status": record["status"], "exit_code": code, "record": str(FOLDER / "run.json")}))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
