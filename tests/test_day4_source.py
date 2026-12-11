"""Offline ten-episode adapter and bounded fetch tests with original fixtures."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
from embodied_data import day4_source as source
from embodied_data.lerobot_adapter import load_episodes, ALLOWED_SOURCE_FILES
from embodied_data.quality import split_group
import fetch_day4_dataset as fetcher
from test_adapter import make_fixture, write_parquet, rows_for, write_video


class Day4ManifestTests(unittest.TestCase):
    def test_fixed_contiguous_manifest_and_old_subset_identifiers(self):
        value = source.day4_manifest()
        old = json.loads((ROOT / "data/manifests/aloha_source.json").read_text(encoding="utf-8"))
        self.assertEqual(value["episode_indices"], list(range(10)))
        self.assertEqual(len(value["files"]), 24)
        entries = {row["path"]: row for row in value["files"]}
        for entry in old["files"]:
            self.assertEqual(entries[entry["path"]], entry)
        self.assertEqual(len(ALLOWED_SOURCE_FILES), 10)
        self.assertEqual(source.REVISION, old["revision"])

    def _rejected(self, mutate):
        value = deepcopy(source.day4_manifest())
        mutate(value)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.json"
            path.write_text(json.dumps(value), encoding="utf-8")
            with self.assertRaises(ValueError):
                source.day4_manifest(path)

    def test_manifest_rejects_wrong_revision_or_source_identity(self):
        for key, value in (("revision", "0" * 40), ("source_type", "real_robot"),
                           ("license_declared_by_dataset_card", "unknown")):
            with self.subTest(key=key):
                self._rejected(lambda d: d.update({key: value}))

    def test_manifest_rejects_bool_episode_and_missing_or_duplicate_file(self):
        self._rejected(lambda d: d["episode_indices"].__setitem__(0, False))
        self._rejected(lambda d: d["files"].pop())
        self._rejected(lambda d: d["files"].__setitem__(1, deepcopy(d["files"][0])))

    def test_manifest_rejects_traversal_size_and_malformed_hash(self):
        self._rejected(lambda d: d["files"][0].update(path="../outside"))
        self._rejected(lambda d: d["files"][0].update(expected_size_bytes=True))
        self._rejected(lambda d: d["files"][0].update(expected_sha256="x" * 64))
        self._rejected(lambda d: d.update(total_expected_bytes=0))


class Day4ReaderTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        make_fixture(self.root)
        (self.root / "meta/episodes.jsonl").write_text(
            "".join(json.dumps({"episode_index": i, "length": 3}) + "\n" for i in range(10)),
            encoding="utf-8")
        for number in range(3, 10):
            write_parquet(self.root, number, rows_for(number))
            write_video(self.root / f"videos/chunk-000/observation.images.top/episode_{number:06d}.mp4")

    def test_ten_actual_decodes_keep_first_three_behavior_and_split(self):
        episodes, audit = source.load_day4_episodes(self.root)
        original, _ = load_episodes(self.root)
        self.assertEqual(len(episodes), 10)
        self.assertEqual(episodes[:3], original)
        self.assertEqual(audit["episode_count"], 10)
        self.assertIn("not_checked_by_loader", audit["source_integrity"])
        for number, episode in enumerate(episodes):
            self.assertEqual(episode["episode_id"], f"aloha-{number:06d}")
            self.assertEqual(episode["split"], split_group(episode["group_id"]))
            self.assertEqual(episode["state"]["unit"], "unknown")
            self.assertEqual(episode["capabilities"]["depth"], "absent")
            self.assertEqual(audit["episodes"][number]["decoded_frames"], 3)
            self.assertAlmostEqual(episode["frames"][2]["rgb_timestamp"], 0.04)

    def test_last_episode_mismatch_or_missing_column_is_rejected(self):
        rows = rows_for(9)
        rows["episode_index"] = [8] * 3
        write_parquet(self.root, 9, rows)
        with self.assertRaisesRegex(ValueError, "episode_index mismatch"):
            source.load_day4_episodes(self.root)
        rows = rows_for(9)
        del rows["action"]
        write_parquet(self.root, 9, rows)
        with self.assertRaisesRegex(ValueError, "missing required columns"):
            source.load_day4_episodes(self.root)

    def test_new_episode_missing_rgb_and_nonfinite_remain_unknown(self):
        rows = rows_for(9)
        rows["action"][0][0] = float("nan")
        write_parquet(self.root, 9, rows)
        write_video(self.root / "videos/chunk-000/observation.images.top/episode_000009.mp4", count=2)
        episodes, audit = source.load_day4_episodes(self.root)
        self.assertIsNone(episodes[9]["frames"][0]["action"][0])
        self.assertIsNone(episodes[9]["frames"][2]["rgb_timestamp"])
        self.assertFalse(episodes[9]["frames"][2]["rgb_valid"])
        self.assertEqual(audit["episodes"][9]["value_normalization"]["nonfinite_replaced_with_null"], 1)
        json.dumps(episodes, allow_nan=False)

    def test_missing_new_episode_metadata_fails(self):
        path = self.root / "meta/episodes.jsonl"
        path.write_text("\n".join(path.read_text(encoding="utf-8").splitlines()[:9]) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "metadata missing episode 9"):
            source.load_day4_episodes(self.root)


class Day4IntegrityAndFetchTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.destination = self.root / "data/raw/synthetic-download-test"
        self.manifest = deepcopy(source.day4_manifest())
        for number, entry in enumerate(self.manifest["files"]):
            payload = f"original synthetic integrity fixture {number}\n".encode()
            entry.clear()
            entry.update(path=sorted(source.ALLOWED_SOURCE_FILES)[number], expected_size_bytes=len(payload),
                         expected_sha256=hashlib.sha256(payload).hexdigest())
            target = self.destination / entry["path"]
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)
        self.manifest["total_expected_bytes"] = sum(e["expected_size_bytes"] for e in self.manifest["files"])
        self.path = self.root / "synthetic-manifest.json"
        self.path.write_text(json.dumps(self.manifest), encoding="utf-8")

    def test_verifier_checks_all_24_and_detects_new_episode_tampering(self):
        with patch.object(source, "day4_manifest", return_value=self.manifest):
            actual = source.verify_day4_dataset_files(self.destination)
            self.assertEqual(set(actual), source.ALLOWED_SOURCE_FILES)
            target = self.destination / "data/chunk-000/episode_000009.parquet"
            before = target.read_bytes()
            target.write_bytes(b"X" + before[1:])
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                source.verify_day4_dataset_files(self.destination)
            self.assertEqual(target.read_bytes(), b"X" + before[1:])

    def test_fetch_reuses_verified_files_without_network_and_preserves_receipt(self):
        with patch.object(fetcher, "ROOT", self.root), patch.object(fetcher.urllib.request, "build_opener") as opener:
            first = fetcher.fetch(self.path, self.destination, None)
            original = (self.destination / "download.json").read_bytes()
            second = fetcher.fetch(self.path, self.destination, None)
            opener.return_value.open.assert_not_called()
        self.assertEqual(len(first["files"]), 24)
        self.assertTrue(all(row["action"] == "reused_verified" for row in first["files"]))
        self.assertEqual(second["record_action"], "preserved_existing_download_record")
        self.assertEqual((self.destination / "download.json").read_bytes(), original)

    def test_fetch_refuses_escape_and_does_not_overwrite_corruption(self):
        with patch.object(fetcher, "ROOT", self.root):
            with self.assertRaisesRegex(ValueError, "subdirectory"):
                fetcher.fetch(self.path, self.root / "outside", None)
            target = self.destination / self.manifest["files"][0]["path"]
            target.write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "size mismatch"):
                fetcher.fetch(self.path, self.destination, None)
            self.assertEqual(target.read_bytes(), b"bad")

    def test_connection_retry_is_bounded_and_preserves_attempt_reasons(self):
        response = object()
        opener = Mock()
        opener.open.side_effect = [TimeoutError("synthetic timeout"),
                                   fetcher.urllib.error.URLError(ConnectionResetError(10054, "synthetic reset")), response]
        events = []
        with patch.object(fetcher.time, "sleep"):
            actual = fetcher.open_with_retry(opener, object(), 1, time.monotonic() + 10, events.append)
        self.assertIs(actual, response)
        self.assertEqual(opener.open.call_count, 3)
        self.assertEqual([e["status"] for e in events], ["failed", "failed", "connected"])
        self.assertEqual(events[1]["reason_type"], "ConnectionResetError")
        opener.open.side_effect = TimeoutError("synthetic timeout")
        opener.open.reset_mock()
        with patch.object(fetcher.time, "sleep"), self.assertRaises(TimeoutError):
            fetcher.open_with_retry(opener, object(), 1, time.monotonic() + 10)
        self.assertEqual(opener.open.call_count, 3)

    def test_tls_error_permanent_http_and_expired_deadline_are_not_retried(self):
        cases = [fetcher.urllib.error.URLError(fetcher.ssl.SSLCertVerificationError("synthetic cert")),
                 fetcher.urllib.error.HTTPError("https://huggingface.co/example", 404, "missing", {}, None)]
        for error in cases:
            if isinstance(error, fetcher.urllib.error.HTTPError):
                self.addCleanup(error.close)
            with self.subTest(error=type(error).__name__):
                opener = Mock()
                opener.open.side_effect = error
                with self.assertRaises(type(error)):
                    fetcher.open_with_retry(opener, object(), 1, time.monotonic() + 10)
                self.assertEqual(opener.open.call_count, 1)
                if isinstance(error, fetcher.urllib.error.HTTPError):
                    self.assertTrue(error.closed)
        opener = Mock()
        with self.assertRaises(TimeoutError):
            fetcher.open_with_retry(opener, object(), 1, time.monotonic() - 1)
        opener.open.assert_not_called()


if __name__ == "__main__":
    unittest.main()
