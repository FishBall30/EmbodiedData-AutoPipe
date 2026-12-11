"""Fetch and verify the fixed first ten ALOHA simulation episodes with receipts."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import ssl
import sys
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from embodied_data.day4_source import DATASET, REVISION, MANIFEST, DEFAULT_DIR, day4_manifest, verify_day4_dataset_files
from embodied_data.lerobot_adapter import verify_source_file as verify_file
from fetch_dataset import OfficialRedirects, _official_https


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def open_with_retry(opener, request, timeout, deadline, progress=None):
    """Retry at most three connection failures; never retry a partially written file."""
    for attempt in range(1, 4):
        if time.monotonic() >= deadline:
            raise TimeoutError("overall fetch deadline exceeded")
        event = {"event": "connection_attempt", "attempt": attempt, "started_at": utc_now()}
        try:
            response = opener.open(request, timeout=min(timeout, max(0.1, deadline - time.monotonic())))
        except (urllib.error.URLError, TimeoutError) as exc:
            event.update(status="failed", error_type=type(exc).__name__, finished_at=utc_now())
            if isinstance(exc, urllib.error.HTTPError):
                event["http_status"] = exc.code
                retryable = exc.code in (408, 429, 500, 502, 503, 504)
                # opener.open raised before its caller could enter a response
                # context manager. Keep the error identity, release its body.
                exc.close()
            else:
                reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
                event.update(reason_type=type(reason).__name__, reason_errno=getattr(reason, "errno", None))
                if isinstance(reason, ssl.SSLCertVerificationError):
                    event["safe_reason"] = "TLS certificate verification failed; fix the trust chain"
                    retryable = False
                elif isinstance(reason, (TimeoutError, ConnectionError)) or (type(reason) is OSError and reason.errno in (54, 104, 110, 10053, 10054, 10060)):
                    event["safe_reason"] = "temporary connection interruption or timeout"
                    retryable = True
                else:
                    event["safe_reason"] = "unclassified network failure; not automatically retried"
                    retryable = False
            event["retryable"] = retryable
            if progress:
                progress(event)
            if attempt == 3 or not retryable:
                raise
            time.sleep(min(0.2 * attempt, max(0, deadline - time.monotonic())))
        else:
            event.update(status="connected", finished_at=utc_now())
            if progress:
                progress(event)
            return response
    raise RuntimeError("connection attempt loop exhausted")


def fetch(manifest_path: Path, destination: Path, ca_bundle: str | None,
          timeout: float = 30, max_file_bytes: int = 8 * 1024 * 1024,
          max_seconds: float = 300, progress=None) -> dict:
    if not 0 < timeout <= 120 or not 0 < max_seconds <= 3600 or not 0 < max_file_bytes <= 64 * 1024 * 1024:
        raise ValueError("timeout, duration or size limit is outside the supported bounds")
    raw_root = (ROOT / "data/raw").resolve()
    destination = destination.resolve()
    if destination == raw_root or not destination.is_relative_to(raw_root):
        raise ValueError("--output-dir must be a dataset subdirectory of this repository's ignored data/raw")
    if not raw_root.is_relative_to((ROOT / "data").absolute()):
        raise ValueError("data/raw must not redirect outside the repository data directory")
    manifest = day4_manifest(manifest_path, max_file_bytes)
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
            request = urllib.request.Request(url, headers={"User-Agent": "EmbodiedData-AutoPipe/Day4", "Accept-Encoding": "identity"})
            path.parent.mkdir(parents=True, exist_ok=True)
            def file_progress(event):
                if progress:
                    progress({**event, "path": entry["path"]})
            with open_with_retry(opener, request, timeout, deadline, file_progress) as response:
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
        if progress:
            progress({"event": "file_verified", **record})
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


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--output", type=Path, help="New receipt directory, possibly outside the clone.")
    parser.add_argument("--ca-bundle", default=r"C:\Program Files\Git\mingw64\etc\ssl\certs\ca-bundle.crt")
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--max-file-bytes", type=int, default=8 * 1024 * 1024)
    parser.add_argument("--max-seconds", type=float, default=600)
    args = parser.parse_args(argv)
    folder = args.output.resolve() if args.output else ROOT / "reports/runs/day4-dataset-download" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    folder.mkdir(parents=True, exist_ok=False)
    snapshots = {"fetch_day4_dataset.executed.py": Path(__file__).read_bytes(),
        "fetch_dataset.executed.py": (ROOT / "scripts/fetch_dataset.py").read_bytes(),
        "day4_source.executed.py": (ROOT / "src/embodied_data/day4_source.py").read_bytes(),
        "lerobot_adapter.executed.py": (ROOT / "src/embodied_data/lerobot_adapter.py").read_bytes(),
        "aloha_day4_source.executed.json": MANIFEST.read_bytes()}
    for name, content in snapshots.items():
        (folder / name).write_bytes(content)
    record = {"schema_version": 1, "status": "running", "started_at": utc_now(),
              "python": sys.version, "dataset_id": DATASET, "revision": REVISION,
              "command": [sys.executable, *sys.argv],
              "execution_snapshot_sha256": {name: hashlib.sha256(data).hexdigest() for name,data in snapshots.items()}}
    def save():
        (folder / "run.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    save()
    with (folder / "stdout.txt").open("x", encoding="utf-8", newline="\n") as stdout, (folder / "stderr.txt").open("x", encoding="utf-8", newline="\n") as stderr:
        try:
            def progress(event):
                stdout.write(json.dumps(event, allow_nan=False) + "\n")
                stdout.flush()
            report = fetch(MANIFEST, args.output_dir, args.ca_bundle, args.timeout, args.max_file_bytes, args.max_seconds, progress)
            actual = verify_day4_dataset_files(args.output_dir)
            if actual != {item["path"]:item["sha256"] for item in report["files"]}:
                raise ValueError("download inputs changed during final integrity verification")
            stdout.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
            record.update(status="completed", exit_code=0, report=report,
                          ca_bundle_sha256=hashlib.sha256(Path(args.ca_bundle).read_bytes()).hexdigest())
        except Exception as exc:
            record.update(status="failed", exit_code=1, error_type=type(exc).__name__)
            stderr.write(json.dumps({"status":"failed", "error_type":type(exc).__name__, "detail":"download failed; preserve partial inputs and this receipt"}) + "\n")
        record["finished_at"] = utc_now()
        save()
    print(json.dumps({"status":record["status"], "exit_code":record["exit_code"], "record":str(folder / "run.json")}))
    return record["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
