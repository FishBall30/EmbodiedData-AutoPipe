"""Capture the actual authorized single-stream CPU asset download."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
directory = ROOT / "reports/runs/completion-assets" / ("download-" + stamp)
directory.mkdir(parents=True, exist_ok=False)
command = [str(ROOT / ".venv/Scripts/python.exe"), "-B", "scripts/fetch_completion_assets.py",
           "--resources", "coffee", "tudl", "grounding", "dinov2", "--output", str(directory / "fetch")]
record = {"status": "running", "started_at": datetime.now(timezone.utc).isoformat(), "cwd": str(ROOT), "command": command}
(directory / "wrapper.executed.py").write_bytes(Path(__file__).read_bytes())
(directory / "wrapper.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
started = time.monotonic()
with (directory / "stdout.txt").open("wb") as stdout, (directory / "stderr.txt").open("wb") as stderr:
    result = subprocess.run(command, cwd=ROOT, stdout=stdout, stderr=stderr, check=False)
record.update(status="completed" if result.returncode == 0 else "failed", exit_code=result.returncode,
              finished_at=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.monotonic() - started,
              streams={name: hashlib.sha256((directory / name).read_bytes()).hexdigest() for name in ("stdout.txt", "stderr.txt")})
(directory / "wrapper.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
print(json.dumps({"record": str(directory / "wrapper.json"), "status": record["status"]}), flush=True)
raise SystemExit(result.returncode)
