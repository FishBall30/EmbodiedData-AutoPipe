"""Capture a real independent formal audit with untouched raw process streams."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import time

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[2]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"formal-v[1-9][0-9]*", args.name):
        parser.error("name must be a new formal-vN attempt")
    run = args.run.resolve()
    if not run.is_relative_to(ROOT) or run.name != "run.json":
        parser.error("run must identify this repository's formal run.json")
    result_directory = BASE / args.name
    capture = BASE / (args.name + "-wrapper")
    if result_directory.exists() or capture.exists():
        parser.error("preserve previous evidence; choose a new attempt name")
    capture.mkdir(exist_ok=False)
    command = [sys.executable, "-B", str(BASE / "audit.py"), "--run", str(run),
               "--output", str(result_directory)]
    started = time.monotonic()
    snapshots = {}
    for name in ("audit.py", "run_formal.py"):
        content = (BASE / name).read_bytes()
        (capture / name).write_bytes(content)
        snapshots[name] = hashlib.sha256(content).hexdigest()
    source = json.loads(run.read_text(encoding="utf-8"))
    record = {"schema_version": 1, "status": "running",
        "started_at": datetime.now(timezone.utc).isoformat(), "command": command,
        "cwd": str(ROOT), "run_path": str(run), "input_run_sha256": sha(run),
        "input_code_commit": source["code_commit"], "input_working_tree_clean": source["working_tree_clean"],
        "scope": "Independent audit of formal evidence; no project code or model is executed.",
        "executed_script_snapshots": snapshots, "timeout_seconds": 900,
        "stdout_path": "stdout.txt", "stderr_path": "stderr.txt"}
    write(capture / "run.json", record)
    with (capture / "stdout.txt").open("xb") as stdout, (capture / "stderr.txt").open("xb") as stderr:
        try:
            result = subprocess.run(command, cwd=ROOT, stdout=stdout, stderr=stderr, timeout=900)
            exit_code = result.returncode
        except subprocess.TimeoutExpired:
            exit_code = 124
            stderr.write(b"\nIndependent formal audit exceeded 900 seconds.\n")
    audit_result = result_directory / "audit_result.json"
    input_unchanged = sha(run) == record["input_run_sha256"]
    scripts_unchanged = all(sha(BASE / name) == digest for name, digest in snapshots.items())
    audit_completed = audit_result.exists() and json.loads(audit_result.read_text(encoding="utf-8")).get("status") == "completed"
    completed = exit_code == 0 and input_unchanged and scripts_unchanged and audit_completed
    record.update(status="completed" if completed else "failed", exit_code=exit_code,
        finished_at=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.monotonic() - started,
        input_run_unchanged=input_unchanged, executed_scripts_unchanged=scripts_unchanged,
        stdout_sha256=sha(capture / "stdout.txt"), stderr_sha256=sha(capture / "stderr.txt"),
        audit_result_path=str(audit_result), audit_result_sha256=sha(audit_result) if audit_result.exists() else None)
    write(capture / "run.json", record)
    print(json.dumps({"record": str(capture / "run.json"), "status": record["status"], "audit_process_exit_code": exit_code}))
    return 0 if completed else 1


if __name__ == "__main__":
    raise SystemExit(main())
