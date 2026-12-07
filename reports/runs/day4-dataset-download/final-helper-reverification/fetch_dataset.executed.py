"""Fetch only the ten pinned official files for three ALOHA simulation episodes."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from embodied_data.lerobot_adapter import verify_source_file as verify_file  # noqa: E402

DATASET = "lerobot/aloha_sim_insertion_human"
REVISION = "a7de9cf6a59d1ad641d4c8e17e4f586abfe70580"
ALLOWED_FILES = {"README.md", "meta/info.json", "meta/episodes.jsonl", "meta/tasks.jsonl"}
ALLOWED_FILES.update(f"data/chunk-000/episode_{i:06d}.parquet" for i in range(3))
ALLOWED_FILES.update(f"videos/chunk-000/observation.images.top/episode_{i:06d}.mp4" for i in range(3))


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _official_https(url: str) -> bool:
    parts = urllib.parse.urlsplit(url)
    host = parts.hostname or ""
    return (parts.scheme == "https" and parts.username is None and parts.password is None
            and parts.port in (None, 443)
            and (host == "huggingface.co" or host.endswith(".huggingface.co")
                 or host == "hf.co" or host.endswith(".hf.co")))


class OfficialRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, message, headers, newurl):
        if not _official_https(newurl):
            raise ValueError("refusing redirect outside official Hugging Face HTTPS hosts")
        return super().redirect_request(request, fp, code, message, headers, newurl)


def load_manifest(path: Path, max_file_bytes: int) -> dict:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("dataset_id") != DATASET or manifest.get("revision") != REVISION:
        raise ValueError("manifest is not the pinned official dataset revision")
    files = manifest.get("files", [])
    if len(files) != 10 or {entry.get("path") for entry in files} != ALLOWED_FILES:
        raise ValueError("manifest must contain exactly the ten allowed files")
    for entry in files:
        size = entry.get("expected_size_bytes")
        if type(size) is not int or not 0 < size <= max_file_bytes:
            raise ValueError("manifest file size is invalid or exceeds the configured limit")
        sha256 = entry.get("expected_sha256")
        git_sha = entry.get("git_blob_sha1")
        if bool(sha256) == bool(git_sha):
            raise ValueError("each file requires exactly one official expected hash")
        if sha256 and not re.fullmatch(r"[0-9a-f]{64}", sha256):
            raise ValueError("invalid SHA256")
        if git_sha and not re.fullmatch(r"[0-9a-f]{40}", git_sha):
            raise ValueError("invalid Git blob SHA1")
    if sum(entry["expected_size_bytes"] for entry in files) != manifest.get("total_expected_bytes"):
        raise ValueError("manifest total size disagrees with file sizes")
    return manifest


def fetch(manifest_path: Path, destination: Path, ca_bundle: str | None,
          timeout: float = 30, max_file_bytes: int = 8 * 1024 * 1024,
          max_seconds: float = 300) -> dict:
    if not 0 < timeout <= 120 or not 0 < max_seconds <= 3600 or not 0 < max_file_bytes <= 64 * 1024 * 1024:
        raise ValueError("timeout, duration or size limit is outside the supported bounds")
    raw_root = (ROOT / "data/raw").resolve()
    destination = destination.resolve()
    if destination == raw_root or not destination.is_relative_to(raw_root):
        raise ValueError("--output-dir must be a dataset subdirectory of this repository's ignored data/raw")
    if not raw_root.is_relative_to((ROOT / "data").absolute()):
        raise ValueError("data/raw must not redirect outside the repository data directory")
    manifest = load_manifest(manifest_path, max_file_bytes)
    context = ssl.create_default_context(cafile=ca_bundle)
    opener = urllib.request.build_opener(urllib.request.HTTPSHandler(context=context), OfficialRedirects())
    started = utc_now()
    deadline = time.monotonic() + max_seconds
    records = []
    destination.mkdir(parents=True, exist_ok=True)
    for entry in manifest["files"]:
        if time.monotonic() >= deadline:
            raise TimeoutError("overall fetch deadline exceeded")
        path = destination / entry["path"]
        if not path.resolve().is_relative_to(destination):
            raise ValueError("source destination escapes the dataset directory")
        file_started = utc_now()
        if path.exists():
            record = verify_file(path, entry)
            record["action"] = "reused_verified"
        else:
            url = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{entry['path']}"
            request = urllib.request.Request(url, headers={"User-Agent": "EmbodiedData-AutoPipe/Day2", "Accept-Encoding": "identity"})
            path.parent.mkdir(parents=True, exist_ok=True)
            with opener.open(request, timeout=min(timeout, max(0.1, deadline - time.monotonic()))) as response:
                if response.status != 200 or not _official_https(response.url):
                    raise ValueError("unexpected download response")
                if response.headers.get("Content-Length") and int(response.headers["Content-Length"]) > max_file_bytes:
                    raise ValueError("response exceeds size limit")
                count = 0
                # A failed partial file is deliberately retained; a retry verifies
                # and rejects it instead of silently replacing previous evidence.
                with path.open("xb") as stream:
                    while chunk := response.read(65536):
                        if time.monotonic() >= deadline:
                            raise TimeoutError("overall fetch deadline exceeded")
                        count += len(chunk)
                        if count > min(max_file_bytes, entry["expected_size_bytes"]):
                            raise ValueError("download exceeds pinned file size")
                        stream.write(chunk)
            record = verify_file(path, entry)
            record.update(action="downloaded", source_url=url)
        record.update(started_at=file_started, finished_at=utc_now())
        records.append(record)
    report = {"schema_version": 1, "dataset_id": DATASET, "revision": REVISION,
              "source_type": "simulation", "started_at": started, "finished_at": utc_now(),
              "status": "verified", "tls_certificate_verification": context.verify_mode == ssl.CERT_REQUIRED,
              "tls_hostname_verification": context.check_hostname,
              "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
              "license_declared_by_dataset_card": manifest["license_declared_by_dataset_card"],
              "files": records, "total_verified_bytes": sum(row["size_bytes"] for row in records)}
    record_path = destination / "download.json"
    if record_path.exists():
        old = json.loads(record_path.read_text(encoding="utf-8"))
        if old.get("dataset_id") != DATASET or old.get("revision") != REVISION:
            raise ValueError("existing download record belongs to another source; refusing overwrite")
        report["record_action"] = "preserved_existing_download_record"
    else:
        with record_path.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        report["record_action"] = "created_download_record"
    return report


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/raw/aloha-v21")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/manifests/aloha_source.json")
    parser.add_argument("--ca-bundle", help="Explicit existing trusted CA bundle; TLS checks remain enabled.")
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--max-file-bytes", type=int, default=8 * 1024 * 1024)
    parser.add_argument("--max-seconds", type=float, default=300)
    args = parser.parse_args()
    try:
        report = fetch(args.manifest, args.output_dir, args.ca_bundle,
                       args.timeout, args.max_file_bytes, args.max_seconds)
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    except (OSError, ValueError, TypeError, KeyError, urllib.error.URLError) as exc:
        # Do not print signed redirect URLs, response bodies or dataset vectors.
        print(json.dumps({"status": "failed", "error_type": type(exc).__name__,
                          "finished_at": utc_now(), "detail": "fetch failed; preserve partial files and inspect the cause locally"}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
