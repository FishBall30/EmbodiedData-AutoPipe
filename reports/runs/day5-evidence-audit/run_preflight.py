"""Capture actual preflight command streams, times, exit status and file hashes."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[2]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    output = BASE / datetime.now(timezone.utc).strftime("preflight-%Y%m%dT%H%M%S%fZ")
    output.mkdir(exist_ok=False)
    run = ROOT / "reports/runs/20261211T210118081773+0800-day5/run.json"
    command = [sys.executable, "-B", str(BASE / "preflight.py"), str(run)]
    started = time.monotonic()
    snapshots = {}
    for name in ("audit.py", "preflight.py", "run_preflight.py"):
        content = (BASE / name).read_bytes()
        (output / name).write_bytes(content)
        snapshots[name] = hashlib.sha256(content).hexdigest()
    record = {"status": "running", "started_at": datetime.now(timezone.utc).isoformat(),
              "command": command, "cwd": str(ROOT), "input_run_sha256": sha(run),
              "input_working_tree_clean": False, "scope": "arithmetic-only dirty development preflight; not formal evidence acceptance",
              "executed_script_snapshots": snapshots}
    (output / "run.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    with (output / "stdout.txt").open("xb") as stdout, (output / "stderr.txt").open("xb") as stderr:
        try:
            result = subprocess.run(command, cwd=ROOT, stdout=stdout, stderr=stderr, timeout=600)
            exit_code = result.returncode
        except subprocess.TimeoutExpired:
            exit_code = 124
            stderr.write(b"\nIndependent arithmetic preflight exceeded 600 seconds.\n")
    record.update(status="completed" if exit_code == 0 else "failed", exit_code=exit_code,
                  finished_at=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.monotonic() - started,
                  input_run_unchanged=sha(run) == record["input_run_sha256"],
                  stdout_sha256=sha(output / "stdout.txt"), stderr_sha256=sha(output / "stderr.txt"))
    (output / "run.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"record": str(output / "run.json"), "status": record["status"], "exit_code": exit_code}))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
