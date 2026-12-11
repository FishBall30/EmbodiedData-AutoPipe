"""Download four pinned official depth-model assets, preserving failed attempts."""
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
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from embodied_data.depth_backend import MODEL_ID, REVISION, MANIFEST_PATH, DEFAULT_MODEL_DIR, model_manifest, verify_model_file


def now():
    return datetime.now(timezone.utc).isoformat()


def official(url):
    try:
        value = urllib.parse.urlsplit(url)
        host = value.hostname or ""
        return (value.scheme == "https" and value.username is None and value.password is None
                and value.port in (None, 443) and (host == "huggingface.co" or host.endswith(".huggingface.co")
                                                or host == "hf.co" or host.endswith(".hf.co")))
    except ValueError:
        return False


class Redirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not official(newurl):
            raise ValueError("refusing depth-model redirect outside official HTTPS hosts")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--ca-bundle", type=Path, default=Path(r"C:\Program Files\Git\ucrt64\etc\ssl\certs\ca-bundle.crt"))
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--output", type=Path, help="A new log directory, possibly outside this checkout.")
    args = parser.parse_args()
    destination = args.model_dir.resolve()
    allowed = (ROOT / "checkpoints").resolve()
    if destination == allowed or not destination.is_relative_to(allowed) or not 1 <= args.timeout <= 3600:
        parser.error("model-dir must be a checkpoint subdirectory; timeout must be 1..3600")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    folder = args.output.resolve() if args.output is not None else ROOT / "reports/runs/day5-depth-model-download" / stamp
    folder.mkdir(parents=True, exist_ok=False)
    record = {"schema_version": 1, "started_at": now(), "status": "running", "model_id": MODEL_ID,
              "revision": REVISION, "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "manifest_sha256": hashlib.sha256(MANIFEST_PATH.read_bytes()).hexdigest(),
              "model_dir": str(destination), "timeout_seconds": args.timeout, "automatic_retry_count": 0, "files": []}
    def save():
        (folder / "run.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    stdout = (folder / "stdout.txt").open("x", encoding="utf-8", newline="\n")
    stderr = (folder / "stderr.txt").open("x", encoding="utf-8", newline="\n")
    try:
        save()
        context = ssl.create_default_context(cafile=str(args.ca_bundle))
        record.update(tls_certificate_verification=context.verify_mode == ssl.CERT_REQUIRED,
                      tls_hostname_verification=context.check_hostname,
                      ca_bundle_sha256=hashlib.sha256(args.ca_bundle.read_bytes()).hexdigest())
        opener = urllib.request.build_opener(urllib.request.HTTPSHandler(context=context), Redirects())
        deadline = time.monotonic() + args.timeout
        destination.mkdir(parents=True, exist_ok=True)
        for entry in model_manifest()["files"]:
            started = now()
            target = destination / entry["path"]
            url = f"https://huggingface.co/{MODEL_ID}/resolve/{REVISION}/{entry['path']}"
            if target.exists():
                item = verify_model_file(target, entry)
                action = "reused_verified"
            else:
                partial = target.with_name(target.name + ".partial-" + stamp)
                request = urllib.request.Request(url, headers={"User-Agent": "EmbodiedData-AutoPipe/Day5", "Accept-Encoding": "identity"})
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("overall depth download deadline")
                with opener.open(request, timeout=min(60, remaining)) as response, partial.open("xb") as stream:
                    if response.status != 200 or not official(response.url):
                        raise ValueError("unexpected depth model response")
                    count = 0
                    while chunk := response.read(1024 * 1024):
                        if time.monotonic() >= deadline:
                            raise TimeoutError("overall depth download deadline")
                        count += len(chunk)
                        if count > entry["size_bytes"]:
                            raise ValueError("depth download exceeds pinned file size")
                        stream.write(chunk)
                item = verify_model_file(partial, entry)
                partial.rename(target)
                action = "downloaded_verified"
            item.update(action=action, source_url=url, started_at=started, finished_at=now())
            record["files"].append(item)
            stdout.write(json.dumps(item) + "\n")
            stdout.flush()
            save()
        record.update(status="completed", exit_code=0)
    except Exception as exc:
        if isinstance(exc, urllib.error.HTTPError):
            # An HTTPError owns a response even when opener.open never returns.
            exc.close()
        # Never publish signed CDN URLs or server response bodies.
        record.update(status="failed", exit_code=1, error_type=type(exc).__name__)
        stderr.write(json.dumps({"error_type": type(exc).__name__, "message": "download failed; preserve logs and partial files"}) + "\n")
    finally:
        record["finished_at"] = now()
        save()
        stdout.close()
        stderr.close()
    print(json.dumps({"status": record["status"], "record": str(folder / "run.json"), "exit_code": record["exit_code"]}))
    return record["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
