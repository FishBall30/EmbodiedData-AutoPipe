"""Network-free checks of source identity, byte ranges and tamper rejection."""
import hashlib
import importlib.util
import json
from pathlib import Path
import ssl
import tempfile
import time
import unittest
from unittest.mock import patch
import urllib.error

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/fetch_completion_assets.py"
SPEC = importlib.util.spec_from_file_location("completion_fetch", SCRIPT)
fetch = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fetch)


class NoNetwork:
    def open(self, *args, **kwargs):
        raise AssertionError("network should not be used")


class CompletionAssetsTests(unittest.TestCase):
    def test_official_hosts_reject_lookalikes_credentials_and_http(self):
        for value in ("https://huggingface.co/a", "https://us.aws.cdn.hf.co/a"):
            self.assertTrue(fetch.official(value))
        for value in ("http://huggingface.co/a", "https://huggingface.co.attacker.test/a",
                      "https://user:secret@huggingface.co/a", "https://evil-hf.co/a",
                      "https://huggingface.co:444/a"):
            self.assertFalse(fetch.official(value))

    def test_range_must_match_all_numbers_and_partial_status(self):
        fetch.validate_range(206, "bytes 8-15/19", 8, 15, 19)
        for status, value in ((200, "bytes 8-15/19"), (206, "bytes 0-15/19"),
                              (206, "bytes 8-16/19"), (206, "bytes 8-15/*")):
            with self.assertRaises(ValueError): fetch.validate_range(status, value, 8, 15, 19)

    def test_certificate_failure_is_not_retried_but_connection_eof_is(self):
        self.assertFalse(fetch.retryable(urllib.error.URLError(ssl.SSLCertVerificationError())))
        self.assertTrue(fetch.retryable(urllib.error.URLError(ssl.SSLEOFError())))
        self.assertFalse(fetch.retryable(ValueError("range mismatch")))

    def test_fixed_manifest_and_path_escape(self):
        self.assertEqual(set(fetch.read_manifest()["resources"]), fetch.RESOURCES)
        with tempfile.TemporaryDirectory() as folder:
            for path in ("../outside", "D:/outside", ""):
                with self.assertRaises(ValueError): fetch.safe(Path(folder), path)

    def test_existing_file_verified_and_never_overwritten(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(fetch, "ROOT", Path(folder)):
            root = Path(folder)
            target = root / "checkpoints/test/file.json"
            target.parent.mkdir(parents=True)
            target.write_bytes(b"abc")
            entry = {"path": "file.json", "size_bytes": 3, "git_blob_sha1": hashlib.sha1(b"blob 3\0abc").hexdigest()}
            resource = {"directory": "checkpoints/test"}
            result = fetch.download("test", resource, entry, NoNetwork(), root, "test", time.monotonic() + 60)
            self.assertEqual(result["status"], "existing_verified")
            target.write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "DIGEST"):
                fetch.download("test", resource, entry, NoNetwork(), root, "test2", time.monotonic() + 60)
            self.assertEqual(target.read_bytes(), b"bad")

    def test_verified_resume_assembles_and_rejects_bad_chunk(self):
        for tampered in (False, True):
            with tempfile.TemporaryDirectory() as folder, patch.object(fetch, "ROOT", Path(folder)), patch.object(fetch, "CHUNK", 2):
                root = Path(folder)
                content = b"abc"
                expected = hashlib.sha256(content).hexdigest()
                resource = {"directory": "checkpoints/test", "kind": "model", "repo_id": "a/b", "revision": "a" * 40}
                entry = {"path": "file.json", "size_bytes": 3, "sha256": expected}
                chunks = root / "artifacts/downloads/completion/test" / expected
                chunks.mkdir(parents=True)
                for i, block in enumerate((b"ab", b"c")):
                    (chunks / f"{i:06d}.chunk").write_bytes(b"XX" if tampered and i == 0 else block)
                    fetch.write(chunks / f"{i:06d}.json", {"range": [i * 2, min(i * 2 + 2, 3) - 1, 3], "sha256": hashlib.sha256(block).hexdigest()})
                if tampered:
                    with self.assertRaisesRegex(ValueError, "RESUME_CHUNK"):
                        fetch.download("test", resource, entry, NoNetwork(), root, "test", time.monotonic() + 60)
                else:
                    result = fetch.download("test", resource, entry, NoNetwork(), root, "test", time.monotonic() + 60)
                    self.assertEqual(result["reused_chunks"], 2)
                    self.assertEqual((root / "checkpoints/test/file.json").read_bytes(), content)


if __name__ == "__main__": unittest.main()
