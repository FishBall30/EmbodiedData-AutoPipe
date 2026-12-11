"""Record official metadata/cards only; no weights, training or GPU access."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request

BASE = Path(__file__).resolve().parent
CA = Path("C:/Program Files/Git/ucrt64/etc/ssl/certs/ca-bundle.crt")
SPECS = [("coffee", "datasets", "lerobot/aloha_static_coffee"),
         ("tudl", "datasets", "bop-benchmark/tudl"),
         ("grounding", "models", "IDEA-Research/grounding-dino-tiny"),
         ("dinov2", "models", "facebook/dinov2-small"),
         ("qwen_vl", "models", "Qwen/Qwen2.5-VL-3B-Instruct")]


def now():
    return datetime.now(timezone.utc).isoformat()


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


class OfficialRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, message, headers, newurl):
        parsed = urllib.parse.urlsplit(newurl)
        host = parsed.hostname or ""
        if parsed.scheme != "https" or not (host == "huggingface.co" or host.endswith(".huggingface.co") or host.endswith(".hf.co")):
            raise ValueError("non-official metadata redirect")
        return super().redirect_request(request, fp, code, message, headers, newurl)


def inspect(spec, destination):
    alias, kind, identity = spec
    folder = destination / alias
    folder.mkdir()
    opener = urllib.request.build_opener(OfficialRedirect(), urllib.request.HTTPSHandler(context=ssl.create_default_context(cafile=str(CA))))
    events = []
    def get(url, name):
        started = now()
        try:
            with opener.open(urllib.request.Request(url, headers={"User-Agent": "EmbodiedData-AutoPipe-source-audit/1"}), timeout=90) as response:
                content = response.read(8 * 1024 * 1024 + 1)
                if len(content) > 8 * 1024 * 1024:
                    raise ValueError("metadata response too large")
                status = response.status
                host = urllib.parse.urlsplit(response.geturl()).hostname
            (folder / name).write_bytes(content)
            events.append({"request_url": url, "file": name, "started_at": started, "finished_at": now(),
                           "http_status": status, "final_host": host, "bytes": len(content),
                           "sha256": hashlib.sha256(content).hexdigest()})
            return content
        except Exception as error:
            failure = {"request_url": url, "started_at": started, "finished_at": now(), "error_type": type(error).__name__}
            if isinstance(error, urllib.error.HTTPError):
                failure["http_status"] = error.code
                error.close()
            if isinstance(error, urllib.error.URLError):
                failure["reason_type"] = type(error.reason).__name__
            events.append(failure)
            raise
    record = {"id": identity, "kind": kind, "started_at": now(), "status": "running", "requests": events}
    try:
        current = json.loads(get(f"https://huggingface.co/api/{kind}/{identity}?blobs=true", "current.json"))
        revision = current["sha"]
        pinned = json.loads(get(f"https://huggingface.co/api/{kind}/{identity}/revision/{revision}?blobs=true", "pinned.json"))
        if pinned["sha"] != revision:
            raise ValueError("pinned revision changed")
        prefix = "datasets/" if kind == "datasets" else ""
        filenames = {entry["rfilename"] for entry in pinned["siblings"]}
        for name in ("README.md", "LICENSE", "LICENSE.txt", "meta/info.json"):
            if name in filenames:
                get(f"https://huggingface.co/{prefix}{identity}/resolve/{revision}/{name}", name.replace("/", "__"))
        record.update(status="completed", revision=revision, license=pinned.get("cardData", {}).get("license"),
                      files=len(pinned["siblings"]), total_repository_bytes=sum(entry.get("size", 0) for entry in pinned["siblings"]))
    except Exception as error:
        record.update(status="failed", error_type=type(error).__name__)
    record["finished_at"] = now()
    write(folder / "run.json", record)
    print(json.dumps({key: record.get(key) for key in ("id", "status", "revision", "license", "files", "total_repository_bytes", "error_type")}), flush=True)
    return record


def main():
    destination = BASE / datetime.now(timezone.utc).strftime("metadata-%Y%m%dT%H%M%S%fZ")
    destination.mkdir(parents=True)
    (destination / "inspect_official.executed.py").write_bytes(Path(__file__).read_bytes())
    started = time.monotonic()
    record = {"started_at": now(), "status": "running", "max_concurrent_requests": 2,
              "tls_verification": True, "ca_bundle": str(CA), "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    write(destination / "run.json", record)
    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(lambda spec: inspect(spec, destination), SPECS))
    record.update(status="completed" if all(r["status"] == "completed" for r in outcomes) else "failed",
                  finished_at=now(), elapsed_seconds=time.monotonic() - started,
                  resources=[{k: r.get(k) for k in ("id", "status", "revision", "license")} for r in outcomes])
    write(destination / "run.json", record)
    print(json.dumps({"record": str(destination / "run.json"), "status": record["status"]}), flush=True)
    return 0 if record["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
