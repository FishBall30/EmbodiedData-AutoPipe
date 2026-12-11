"""Synthetic Parquet and actual short-video decoding tests; no network access."""

from __future__ import annotations

from fractions import Fraction
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from embodied_data.lerobot_adapter import load_episodes, verify_source_file, verify_dataset_files  # noqa: E402
from embodied_data.quality import validate_episode  # noqa: E402


def write_video(path: Path, count: int = 3) -> None:
    import av

    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=50)
        stream.width, stream.height, stream.pix_fmt = 32, 24, "yuv420p"
        for index in range(count):
            frame = av.VideoFrame(32, 24, "yuv420p")
            for plane in frame.planes:
                plane.update(bytes(plane.buffer_size))
            frame.pts, frame.time_base = index, Fraction(1, 50)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def rows_for(number: int) -> dict:
    return {"episode_index": [number] * 3, "frame_index": [0, 1, 2],
            "timestamp": [0.0, 0.02, 0.04], "observation.state": [[float(i)] * 14 for i in range(3)],
            "action": [[0.0] * 14 for _ in range(3)], "task_index": [0] * 3,
            "index": [900, 901, 902]}


def write_parquet(root: Path, number: int, rows: dict) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = root / f"data/chunk-000/episode_{number:06d}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(rows), path)


def make_fixture(root: Path) -> None:
    (root / "meta").mkdir()
    info = {"codebase_version": "v2.1", "fps": 50, "features": {
        "observation.state": {"shape": [14], "names": {"motors": [f"joint_{i}" for i in range(14)]}},
        "action": {"shape": [14], "names": {"motors": [f"joint_{i}" for i in range(14)]}},
        "observation.images.top": {"shape": [24, 32, 3]},
    }}
    (root / "meta/info.json").write_text(json.dumps(info), encoding="utf-8")
    (root / "meta/tasks.jsonl").write_text(json.dumps({"task_index": 0, "task": "Synthetic test task."}) + "\n", encoding="utf-8")
    (root / "meta/episodes.jsonl").write_text("".join(json.dumps({"episode_index": i, "length": 3}) + "\n" for i in range(3)), encoding="utf-8")
    for number in range(3):
        write_parquet(root, number, rows_for(number))
        write_video(root / f"videos/chunk-000/observation.images.top/episode_{number:06d}.mp4")


class AdapterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        make_fixture(self.root)

    def test_actual_decode_uses_frame_index_and_pts_and_preserves_row_order(self) -> None:
        rows = rows_for(0)
        for key in rows:
            rows[key] = [rows[key][2], rows[key][0], rows[key][1]]
        write_parquet(self.root, 0, rows)
        episodes, audit = load_episodes(self.root)
        self.assertEqual(len(episodes), 3)
        for episode in episodes:
            validate_episode(episode)
        first = episodes[0]
        self.assertEqual([frame["frame_index"] for frame in first["frames"]], [2, 0, 1])
        self.assertEqual([frame["state"][0] for frame in first["frames"]], [2, 0, 1])
        for frame, expected in zip(first["frames"], [0.04, 0.0, 0.02]):
            self.assertTrue(frame["rgb_valid"])
            self.assertAlmostEqual(frame["rgb_timestamp"], expected, places=5)
        self.assertEqual(first["source_type"], "simulation")
        self.assertEqual(first["state"]["unit"], "unknown")
        self.assertEqual(first["capabilities"]["depth"], "absent")
        self.assertFalse(first["capabilities"]["intrinsics"])
        self.assertEqual(first["task"], "Synthetic test task.")
        self.assertEqual(audit["episodes"][0]["decoded_frames"], 3)
        self.assertEqual(audit["episodes"][0]["decoded_width"], 32)
        self.assertIn("index", audit["episodes"][0]["known_columns"])
        self.assertNotIn("frames", audit["episodes"][0])
        json.dumps(episodes, allow_nan=False)

    def test_short_video_marks_missing_rgb_without_inventing_timestamp(self) -> None:
        write_video(self.root / "videos/chunk-000/observation.images.top/episode_000001.mp4", count=2)
        episodes, audit = load_episodes(self.root)
        last = episodes[1]["frames"][2]
        self.assertFalse(last["rgb_valid"])
        self.assertIsNone(last["rgb_timestamp"])
        self.assertEqual(audit["episodes"][1]["decoded_frames"], 2)

    def test_null_nonfinite_and_unknown_task_remain_unknown_with_audit(self) -> None:
        rows = rows_for(0)
        rows["observation.state"][0] = None
        rows["action"][1][2] = float("nan")
        rows["task_index"] = [42] * 3
        write_parquet(self.root, 0, rows)
        episodes, audit = load_episodes(self.root)
        self.assertIsNone(episodes[0]["frames"][0]["state"])
        self.assertIsNone(episodes[0]["frames"][1]["action"][2])
        self.assertIsNone(episodes[0]["task"])
        self.assertEqual(audit["episodes"][0]["value_normalization"]["nonfinite_replaced_with_null"], 1)
        json.dumps(episodes, allow_nan=False)

    def test_missing_required_column_is_rejected(self) -> None:
        rows = rows_for(0)
        del rows["action"]
        write_parquet(self.root, 0, rows)
        with self.assertRaisesRegex(ValueError, "missing required columns: action"):
            load_episodes(self.root)

    def test_wrong_episode_index_is_rejected(self) -> None:
        rows = rows_for(0)
        rows["episode_index"] = [1] * 3
        write_parquet(self.root, 0, rows)
        with self.assertRaisesRegex(ValueError, "episode_index mismatch"):
            load_episodes(self.root)

    def test_empty_or_corrupt_video_is_rejected(self) -> None:
        video = self.root / "videos/chunk-000/observation.images.top/episode_000000.mp4"
        for contents in (b"", b"not a video"):
            with self.subTest(contents=contents):
                video.write_bytes(contents)
                with self.assertRaisesRegex(ValueError, "video decode failed"):
                    load_episodes(self.root)

    def test_integrity_checks_use_git_blob_header_and_detect_same_size_changes(self) -> None:
        path = self.root / "integrity.txt"
        payload = b"hello\n"
        path.write_bytes(payload)
        blob_sha = hashlib.sha1(b"blob 6\0" + payload).hexdigest()
        entry = {"path": "integrity.txt", "expected_size_bytes": 6, "git_blob_sha1": blob_sha}
        verified = verify_source_file(path, entry)
        self.assertEqual(verified["sha256"], hashlib.sha256(payload).hexdigest())
        path.write_bytes(b"HELLO\n")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            verify_source_file(path, entry)
        self.assertEqual(path.read_bytes(), b"HELLO\n")

    def test_synthetic_fixture_is_not_accepted_as_pinned_official_bytes(self) -> None:
        with self.assertRaises((FileNotFoundError, ValueError)):
            verify_dataset_files(self.root)


if __name__ == "__main__":
    unittest.main()
