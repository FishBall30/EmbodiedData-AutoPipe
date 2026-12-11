"""Install the pinned Windows CPython 3.14 CPU stack with hash-checked wheels."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
CA = r"C:\Program Files\Git\mingw64\etc\ssl\certs\ca-bundle.crt"
LOCK = ROOT / "requirements/day3.lock.txt"
TORCH = "https://download-r2.pytorch.org/whl/cpu/torch-2.14.1%2Bcpu-cp314-cp314-win_amd64.whl#sha256=a93db7947d53caab62c2436205a60ddf9c3150c2e09eb9b24610c1c3f4cbaf99"
VISION = "https://download-r2.pytorch.org/whl/cpu/torchvision-0.29.1%2Bcpu-cp314-cp314-win_amd64.whl#sha256=502a45b518f801e4b2689e63c4d2085995e257c54002bc5a0e602093db95405d"
SPEC = ["torch @ " + TORCH, "torchvision @ " + VISION, "transformers==4.57.6",
        "numpy==2.5.5", "Pillow==13.0.0", "tokenizers==0.22.2", "safetensors==0.8.0",
        "huggingface-hub==0.36.0", "pyarrow==26.0.1", "av==19.0.2"]

def now():
    return datetime.now(timezone.utc).isoformat()

def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")

def versions():
    return dict(sorted((d.metadata["Name"], d.version) for d in importlib.metadata.distributions()))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolve-lock", action="store_true", help="Create the initially absent lock from official wheel metadata.")
    parser.add_argument("--ca-bundle", default=CA)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--output", type=Path, help="New log directory, including a location outside this checkout.")
    args = parser.parse_args()
    if platform.system() != "Windows" or sys.version_info[:2] != (3, 14) or sys.maxsize <= 2**32:
        parser.error("this wheel lock targets Windows x64 CPython 3.14")
    if not 1 <= args.timeout <= 3600 or not Path(args.ca_bundle).is_file():
        parser.error("invalid timeout or CA bundle")
    folder = args.output.resolve() if args.output is not None else ROOT / "reports/runs/day3-environment" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    folder.mkdir(parents=True, exist_ok=False)
    record = {"schema_version": 1, "started_at": now(), "status": "running", "python": sys.version,
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "ca_bundle_sha256": hashlib.sha256(Path(args.ca_bundle).read_bytes()).hexdigest(),
              "tls_verification": True, "versions_before": versions(), "steps": []}
    def execute(name, command):
        step = {"name": name, "command": command, "started_at": now(),
                "stdout": name + ".stdout.txt", "stderr": name + ".stderr.txt"}
        with (folder / step["stdout"]).open("xb") as out, (folder / step["stderr"]).open("xb") as err:
            try:
                step["exit_code"] = subprocess.run(command, cwd=ROOT, stdout=out, stderr=err, timeout=args.timeout).returncode
            except subprocess.TimeoutExpired:
                step["exit_code"] = 124
                err.write(b"\nsetup_day3: step timeout.\n")
        step["finished_at"] = now()
        record["steps"].append(step)
        write(folder / "run.json", record)
        if step["exit_code"]:
            raise RuntimeError(name + " failed; inspect preserved stdout/stderr")
    try:
        pip = [sys.executable, "-m", "pip", "install", "--only-binary=:all:", "--index-url", "https://pypi.org/simple", "--cert", args.ca_bundle]
        if args.resolve_lock:
            if LOCK.exists():
                raise FileExistsError("lock already exists; refusing to replace evidence")
            report_path = folder / "resolver.json"
            execute("resolve", pip + ["--dry-run", "--ignore-installed", "--report", str(report_path), *SPEC])
            report = json.loads(report_path.read_text(encoding="utf-8"))
            pins = []
            for package in report["install"]:
                name, version = package["metadata"]["name"], package["metadata"]["version"]
                info = package["download_info"]
                url = info["url"]
                if urlsplit(url).hostname not in {"files.pythonhosted.org", "download.pytorch.org", "download-r2.pytorch.org"} or not urlsplit(url).path.endswith(".whl"):
                    raise ValueError("resolver selected a nonofficial wheel source")
                digest = info["archive_info"]["hashes"]["sha256"]
                if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                    raise ValueError("missing wheel SHA256")
                requirement = name + " @ " + url.split("#")[0] if name.lower() in {"torch", "torchvision"} else name + "==" + version
                pins.append((name.lower(), requirement + " --hash=sha256:" + digest))
            with LOCK.open("x", encoding="utf-8", newline="\n") as stream:
                stream.write("# Windows x64 CPython 3.14 CPU wheels; includes all resolved transitive dependencies.\n")
                stream.write("# Generated from the preserved official PyPI / PyTorch resolver report.\n")
                stream.write("\n".join(line for _, line in sorted(pins)) + "\n")
        record["lock_sha256"] = hashlib.sha256(LOCK.read_bytes()).hexdigest()
        execute("install", pip + ["--require-hashes", "-r", str(LOCK)])
        execute("pip_check", [sys.executable, "-m", "pip", "check"])
        code = "import json,torch,torchvision,transformers,numpy,PIL,av,pyarrow; from transformers import Sam2VideoModel,Sam2VideoProcessor; print(json.dumps({'torch':torch.__version__,'torchvision':torchvision.__version__,'transformers':transformers.__version__,'numpy':numpy.__version__,'pillow':PIL.__version__,'av':av.__version__,'pyarrow':pyarrow.__version__,'cuda_available':torch.cuda.is_available(),'sam2_video_import':True}))"
        execute("import_smoke", [sys.executable, "-B", "-c", code])
        record["status"], record["exit_code"] = "completed", 0
    except Exception as exc:
        record.update(status="failed", exit_code=1, error={"type": type(exc).__name__, "message": str(exc)})
    record.update(finished_at=now(), versions_after=versions())
    write(folder / "run.json", record)
    print(json.dumps({"status": record["status"], "record": str(folder / "run.json"), "exit_code": record["exit_code"]}))
    return record["exit_code"]

if __name__ == "__main__":
    raise SystemExit(main())
