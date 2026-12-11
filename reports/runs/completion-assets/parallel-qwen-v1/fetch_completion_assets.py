"""Fetch fixed research assets with one request at a time and verified resume.

Large files use bounded byte ranges; no credentials, pickle, implicit model
downloads, unsigned source mutation or TLS bypass. Partial attempts are retained.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data/manifests/completion_assets.json"
DEFAULT_CA = Path("C:/Program Files/Git/ucrt64/etc/ssl/certs/ca-bundle.crt")
CHUNK = 8 * 1024 * 1024
RESOURCES = {"coffee", "tudl", "grounding", "dinov2", "qwen_vl"}


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(1024 * 1024): result.update(block)
    return result.hexdigest()


def write(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def safe(base, relative):
    if type(relative) is not str or not relative or Path(relative).is_absolute():
        raise ValueError("invalid relative asset path")
    path = (Path(base) / relative).resolve()
    if not path.is_relative_to(Path(base).resolve()) or path == Path(base).resolve():
        raise ValueError("asset path escapes its root")
    return path


def official(url):
    parsed = urllib.parse.urlsplit(url)
    host = parsed.hostname or ""
    return parsed.scheme == "https" and not parsed.username and not parsed.password and parsed.port in (None, 443) and (
        host == "huggingface.co" or host.endswith(".huggingface.co") or host.endswith(".hf.co"))


class Redirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, message, headers, newurl):
        if not official(newurl): raise ValueError("REDIRECT_HOST_REJECTED")
        return super().redirect_request(request, fp, code, message, headers, newurl)


def validate_range(status, header, start, end, total):
    if status != 206 or header != f"bytes {start}-{end}/{total}":
        raise ValueError("HTTP_RANGE_CONTRACT_FAILED")


def verify(path, entry):
    if path.stat().st_size != entry["size_bytes"]: raise ValueError("ASSET_SIZE_MISMATCH")
    sha = hashlib.sha256()
    blob = hashlib.sha1(f"blob {entry['size_bytes']}\0".encode())
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024): sha.update(block); blob.update(block)
    if entry.get("sha256", sha.hexdigest()) != sha.hexdigest() or entry.get("git_blob_sha1", blob.hexdigest()) != blob.hexdigest():
        raise ValueError("ASSET_DIGEST_MISMATCH")
    return sha.hexdigest()


def read_manifest():
    value = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if value.get("schema_version") != 1 or set(value.get("resources", {})) != RESOURCES:
        raise ValueError("unexpected completion asset manifest")
    for name, resource in value["resources"].items():
        if resource["kind"] not in ("dataset", "model") or not re.fullmatch(r"[\w.-]+/[\w.-]+", resource["repo_id"]) or not re.fullmatch("[0-9a-f]{40}", resource["revision"]):
            raise ValueError("invalid pinned asset identity")
        directory = safe(ROOT, resource["directory"])
        expected = ROOT / ("data/raw" if resource["kind"] == "dataset" else "checkpoints")
        if not directory.is_relative_to(expected.resolve()): raise ValueError("asset target outside ignored namespace")
        paths = set()
        for entry in resource["files"]:
            safe(directory, entry["path"])
            if entry["path"] in paths or entry["path"].endswith((".bin", ".pt", ".pth", ".pkl")):
                raise ValueError("duplicate or pickle asset rejected")
            paths.add(entry["path"])
            if type(entry["size_bytes"]) is not int or not 0 < entry["size_bytes"] <= 8 * 1024**3:
                raise ValueError("invalid asset size")
            if bool(entry.get("sha256")) == bool(entry.get("git_blob_sha1")):
                raise ValueError("exactly one official content or blob hash is required")
            key, length = ("sha256", 64) if "sha256" in entry else ("git_blob_sha1", 40)
            if type(entry[key]) is not str or not re.fullmatch(f"[0-9a-f]{{{length}}}", entry[key]): raise ValueError("invalid pinned digest")
        if sum(e["size_bytes"] for e in resource["files"]) != resource["total_bytes"]:
            raise ValueError("asset byte total differs")
    return value


def error_details(error):
    result = {"type": type(error).__name__}
    if isinstance(error, urllib.error.HTTPError): result["http_status"] = error.code
    elif isinstance(error, urllib.error.URLError): result["reason_type"] = type(error.reason).__name__
    elif isinstance(error, ValueError): result["code"] = str(error)
    return result


def retryable(error):
    reason = error.reason if isinstance(error, urllib.error.URLError) else error
    if isinstance(reason, ssl.SSLCertVerificationError): return False
    if isinstance(reason, ssl.SSLEOFError): return True
    if isinstance(reason, ssl.SSLError): return False
    if isinstance(error, urllib.error.HTTPError): return error.code in (408, 429, 500, 502, 503, 504)
    return isinstance(reason, (OSError, TimeoutError)) and not isinstance(error, ValueError)


def download(resource_name, resource, entry, opener, run_dir, run_id, deadline):
    target = safe(safe(ROOT, resource["directory"]), entry["path"])
    if target.exists():
        return {"resource": resource_name, "path": entry["path"], "status": "existing_verified", "sha256": verify(target, entry)}
    target.parent.mkdir(parents=True, exist_ok=True)
    identity = entry.get("sha256", entry.get("git_blob_sha1"))
    chunks = ROOT / "artifacts/downloads/completion" / resource_name / identity
    chunks.mkdir(parents=True, exist_ok=True)
    prefix = "datasets/" if resource["kind"] == "dataset" else ""
    canonical = f"https://huggingface.co/{prefix}{resource['repo_id']}/resolve/{resource['revision']}/{entry['path']}"
    total = entry["size_bytes"]
    completed = []
    for number, start in enumerate(range(0, total, CHUNK)):
        end = min(start + CHUNK, total) - 1
        chunk = chunks / f"{number:06d}.chunk"
        receipt = chunks / f"{number:06d}.json"
        if chunk.exists() and receipt.exists():
            previous = json.loads(receipt.read_text(encoding="utf-8"))
            if (previous.get("range") != [start, end, total] or chunk.stat().st_size != end - start + 1
                    or digest(chunk) != previous.get("sha256")):
                raise ValueError("RESUME_CHUNK_DIGEST_MISMATCH")
            completed.append({"chunk": number, "status": "reused_verified", "sha256": previous["sha256"]})
            continue
        if chunk.exists() or receipt.exists(): raise ValueError("INCOMPLETE_CANONICAL_CHUNK_REQUIRES_REVIEW")
        for attempt in range(3):
            if time.monotonic() >= deadline: raise TimeoutError("download deadline exceeded")
            temporary = chunks / f"{number:06d}.{run_id}.attempt-{attempt}.partial"
            event = {"resource": resource_name, "path": entry["path"], "chunk": number, "range": [start, end, total],
                     "attempt": attempt + 1, "started_at": now()}
            try:
                large = total > CHUNK
                headers = {"User-Agent": "EmbodiedData-AutoPipe-pinned-research/1"}
                if large: headers["Range"] = f"bytes={start}-{end}"
                url = canonical + "?download=true&cachebust=" + run_id + f"-{number}-{attempt}"
                with opener.open(urllib.request.Request(url, headers=headers), timeout=90) as response, temporary.open("xb") as stream:
                    if large: validate_range(response.status, response.headers.get("Content-Range"), start, end, total)
                    elif response.status != 200: raise ValueError("SMALL_ASSET_HTTP_STATUS_FAILED")
                    expected, read = end - start + 1, 0
                    while read < expected:
                        if time.monotonic() >= deadline: raise TimeoutError("download deadline exceeded")
                        block = response.read(min(1024 * 1024, expected - read))
                        if not block: raise OSError("short asset response")
                        stream.write(block); stream.flush(); read += len(block)
                    if response.read(1): raise ValueError("ASSET_RESPONSE_TOO_LONG")
                    event.update(http_status=response.status, final_host=urllib.parse.urlsplit(response.geturl()).hostname)
                content_hash = digest(temporary)
                os.link(temporary, chunk)
                temporary.unlink()
                write(receipt, {"range": [start, end, total], "sha256": content_hash, "verified_at": now(), "run_id": run_id})
                event.update(status="downloaded", sha256=content_hash, finished_at=now())
                completed.append({"chunk": number, "status": "downloaded", "sha256": content_hash})
                with (run_dir / "attempts.jsonl").open("a", encoding="utf-8", newline="\n") as log:
                    log.write(json.dumps(event) + "\n")
                break
            except Exception as error:
                event.update(status="failed", error=error_details(error), finished_at=now())
                if isinstance(error, urllib.error.HTTPError): error.close()
                with (run_dir / "attempts.jsonl").open("a", encoding="utf-8", newline="\n") as log:
                    log.write(json.dumps(event) + "\n")
                if attempt == 2 or not retryable(error): raise
                time.sleep(min(2 ** attempt, 4))
    temporary = target.with_name(target.name + ".assembling-" + run_id)
    with temporary.open("xb") as output:
        for number in range(len(completed)):
            with (chunks / f"{number:06d}.chunk").open("rb") as source:
                while block := source.read(1024 * 1024): output.write(block)
    actual = verify(temporary, entry)
    os.link(temporary, target)  # Atomic create-if-absent; never overwrite a file.
    temporary.unlink()
    return {"resource": resource_name, "path": entry["path"], "status": "downloaded_verified", "sha256": actual,
            "size_bytes": total, "chunks": len(completed), "reused_chunks": sum(c["status"] == "reused_verified" for c in completed)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resources", nargs="+", choices=sorted(RESOURCES), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ca-bundle", type=Path, default=DEFAULT_CA)
    parser.add_argument("--deadline-seconds", type=int, default=10800)
    args = parser.parse_args()
    if not 60 <= args.deadline_seconds <= 43200: parser.error("deadline must be 60..43200 seconds")
    manifest = read_manifest()
    directory = args.output.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "fetch_completion_assets.executed.py").write_bytes(Path(__file__).read_bytes())
    (directory / "completion_assets.executed.json").write_bytes(MANIFEST.read_bytes())
    started = time.monotonic()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    record = {"status": "running", "started_at": now(), "command": [sys.executable, *sys.argv],
        "manifest_sha256": digest(MANIFEST), "script_sha256": digest(__file__), "tls_verification": True,
        "ca_bundle": str(args.ca_bundle.resolve()), "deadline_seconds": args.deadline_seconds,
        "max_concurrent_requests": 1, "files": []}
    write(directory / "run.json", record)
    try:
        opener = urllib.request.build_opener(Redirect(), urllib.request.HTTPSHandler(context=ssl.create_default_context(cafile=str(args.ca_bundle))))
        for name in args.resources:
            resource = manifest["resources"][name]
            for entry in resource["files"]:
                item = download(name, resource, entry, opener, directory, run_id, started + args.deadline_seconds)
                record["files"].append(item)
                write(directory / "run.json", record)
                print(json.dumps({k: item[k] for k in ("resource", "path", "status")}), flush=True)
        if digest(MANIFEST) != record["manifest_sha256"] or digest(__file__) != record["script_sha256"]:
            raise ValueError("DOWNLOADER_INPUT_CHANGED")
        record.update(status="completed", exit_code=0)
    except Exception as error:
        record.update(status="failed", exit_code=1, error=error_details(error))
    record.update(finished_at=now(), elapsed_seconds=time.monotonic() - started)
    write(directory / "run.json", record)
    print(json.dumps({"record": str(directory / "run.json"), "status": record["status"]}), flush=True)
    return record["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
