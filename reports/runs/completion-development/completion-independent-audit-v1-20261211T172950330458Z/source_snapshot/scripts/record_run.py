"""Record real checks and preserve source identity, failure output and hashes."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
ZONE = timezone(timedelta(hours=8))


def now():
    return datetime.now(ZONE).isoformat()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True, encoding="utf-8").strip()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def sources():
    names = subprocess.check_output(["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"], cwd=ROOT).decode().split("\0")
    return {name: (ROOT / name).read_bytes() for name in sorted(set(names))
            if name and not name.startswith("reports/") and (ROOT / name).is_file()}


def artifacts(directory):
    return {path.relative_to(directory).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(directory.rglob("*")) if path.is_file()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("synthetic", "source", "both"), default="both")
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()
    if not 1 <= args.timeout <= 600:
        parser.error("timeout must be in [1, 600]")
    dirty = bool(git("status", "--porcelain=v1", "--untracked-files=all"))
    if dirty and not args.allow_dirty:
        print("Commit source first; --allow-dirty explicitly archives development inputs.", file=sys.stderr)
        return 2
    run_id = datetime.now(ZONE).strftime("%Y%m%dT%H%M%S%f+0800-day2")
    run_dir = ROOT / "reports/runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    inputs = sources()
    write_json(run_dir / "source_manifest.json", {name: hashlib.sha256(content).hexdigest() for name, content in inputs.items()})
    if dirty:
        for name, content in inputs.items():
            target = run_dir / "source_snapshot" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
    versions = {}
    for package in ("pyarrow", "av"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    modes = ["synthetic", "source"] if args.mode == "both" else [args.mode]
    record = {"schema_version": 1, "is_template": False, "run_id": run_id, "status": "running",
              "started_at": now(), "code_commit": git("rev-parse", "HEAD"), "working_tree_clean": not dirty,
              "source_snapshot_path": "source_snapshot" if dirty else None, "source_manifest_path": "source_manifest.json",
              "environment": {"python": platform.python_version(), "os": platform.platform(), "git": git("--version"),
                              "packages": versions}, "seed": 20261206, "random_draws": False,
              "model": None, "timeout_seconds_per_step": args.timeout, "modes": modes,
              "steps": [], "outputs": {}, "limitations": ["Original source episodes are simulation, not real robots.",
                   "Synthetic injection truth is distinct from unknown source anomaly truth.",
                   "No SAM, VLM, depth inference, metric geometry, control or model training."]}
    write_json(run_dir / "run.json", record)

    def execute(name, command):
        step = {"name": name, "command": command, "started_at": now(),
                "stdout_path": name + ".stdout.txt", "stderr_path": name + ".stderr.txt"}
        with (run_dir / step["stdout_path"]).open("xb") as out, (run_dir / step["stderr_path"]).open("xb") as err:
            try:
                result = subprocess.run(command, cwd=ROOT, stdout=out, stderr=err, timeout=args.timeout)
                step["exit_code"] = result.returncode
            except subprocess.TimeoutExpired:
                step["exit_code"] = 124
                step["timed_out"] = True
                err.write(b"\nrecord_run: subprocess exceeded configured timeout.\n")
        step.update(finished_at=now(), passed=step["exit_code"] == 0)
        if name == "tests":
            match = re.search(r"Ran (\d+) tests? in", (run_dir / step["stderr_path"]).read_text(encoding="utf-8", errors="replace"))
            step["tests_run"] = int(match.group(1)) if match else 0
            step["passed"] &= step["tests_run"] > 0
        record["steps"].append(step)
        write_json(run_dir / "run.json", record)
        return step["passed"]

    passed = True
    try:
        passed &= execute("tests", [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", "test_*.py", "-v"])
        for mode in modes:
            output = run_dir / "synthetic" if mode == "synthetic" else ROOT / "data/processed" / run_id / "source"
            rebuild = ROOT / "data/processed" / run_id / (mode + "-rebuild")
            ok = execute(mode, [sys.executable, "scripts/run_pipeline.py", "--mode", mode, "--output", str(output)])
            rebuilt = execute(mode + "_rebuild", [sys.executable, "scripts/run_pipeline.py", "--mode", mode, "--output", str(rebuild)])
            passed &= ok and rebuilt
            if ok and rebuilt:
                hashes = artifacts(output)
                identical = hashes == artifacts(rebuild)
                passed &= identical
                report = json.loads((output / "summary.json").read_text(encoding="utf-8"))
                write_json(run_dir / f"{mode}.summary.json", report)
                # The HTML contains counts and protocol notes only, never raw observations.
                (run_dir / f"{mode}.report.html").write_bytes((output / "report.html").read_bytes())
                record["outputs"][mode] = {"path": output.relative_to(ROOT).as_posix(), "artifacts_sha256": hashes,
                                            "independent_rebuild_identical": identical,
                                            "public_frame_level_data": mode == "synthetic",
                                            "summary_path": mode + ".summary.json", "report_path": mode + ".report.html"}
                write_json(run_dir / "run.json", record)
        passed &= execute("scaffold", [sys.executable, "scripts/check_scaffold.py"])
        unchanged = inputs == sources()
        record["source_unchanged_during_run"] = unchanged
        passed &= unchanged
    except Exception as exc:
        passed = False
        record["runner_error"] = {"type": type(exc).__name__, "message": str(exc)}
    record.update(status="completed" if passed else "failed", exit_code=0 if passed else 1, finished_at=now())
    write_json(run_dir / "run.json", record)
    print(json.dumps({"run_id": run_id, "status": record["status"], "code_commit": record["code_commit"],
                      "working_tree_clean": not dirty, "steps": record["steps"],
                      "rebuilds_match": {mode: value["independent_rebuild_identical"] for mode, value in record["outputs"].items()},
                      "record": (run_dir / "run.json").relative_to(ROOT).as_posix()}, ensure_ascii=False, indent=2))
    return record["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
