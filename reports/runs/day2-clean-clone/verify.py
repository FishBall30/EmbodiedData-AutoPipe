"""Download a fresh public checkout and source, then compare all pipeline bytes."""
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--commit", required=True)
parser.add_argument("--reference", required=True, type=Path)
parser.add_argument("--ca-bundle", type=Path)
args = parser.parse_args()
here = Path(__file__).resolve().parent
root = here.parents[2]
if not re.fullmatch(r"[0-9a-f]{40}", args.commit):
    parser.error("commit must be a full SHA-1 Git object ID")
reference = args.reference.resolve()
formal = json.loads((reference / "run.json").read_text(encoding="utf-8"))
if formal["code_commit"] != args.commit or not formal["working_tree_clean"] or formal["status"] != "completed":
    parser.error("reference must be a completed clean run of the requested commit")
if (here / "verification.json").exists():
    raise SystemExit("Refusing to overwrite existing clone-verification evidence.")
checkout = Path(tempfile.mkdtemp(prefix="embodied-day2-")) / "EmbodiedData-AutoPipe"
now = lambda: datetime.now(timezone(timedelta(hours=8))).isoformat()
record = {"schema_version": 1, "is_template": False, "status": "running", "started_at": now(),
          "expected_commit": args.commit, "reference_run_id": formal["run_id"],
          "verifier_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
          "clone_path": str(checkout), "steps": [], "comparisons": {}}


def save():
    (here / "verification.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def execute(name, command, cwd, timeout=180):
    step = {"name": name, "command": command, "started_at": now(),
            "stdout_path": name + ".stdout.txt", "stderr_path": name + ".stderr.txt"}
    with (here / step["stdout_path"]).open("xb") as out, (here / step["stderr_path"]).open("xb") as err:
        try:
            result = subprocess.run(command, cwd=cwd, stdout=out, stderr=err, timeout=timeout)
            step["exit_code"] = result.returncode
        except subprocess.TimeoutExpired:
            step["exit_code"] = 124
            err.write(b"\nVerifier: step timed out.\n")
    step["finished_at"] = now()
    record["steps"].append(step)
    save()
    if step["exit_code"]:
        raise RuntimeError(f"{name} failed with exit code {step['exit_code']}")


save()
try:
    execute("clone", ["git", "clone", "--quiet", "https://github.com/FishBall30/EmbodiedData-AutoPipe.git", str(checkout)], root)
    execute("checkout", ["git", "checkout", "--quiet", "--detach", args.commit], checkout)
    record["actual_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip()
    if record["actual_commit"] != args.commit:
        raise RuntimeError("unexpected checkout commit")
    execute("venv", [sys.executable, "-m", "venv", ".venv"], checkout)
    python = str(checkout / ".venv/Scripts/python.exe")
    install = [python, "-m", "pip", "install", "--index-url", "https://pypi.org/simple", "--only-binary=:all:",
               "--require-hashes", "-r", "requirements/day2.lock.txt"]
    if args.ca_bundle:
        install.extend(["--cert", str(args.ca_bundle.resolve())])
    execute("install", install, checkout)
    execute("packages", [python, "-m", "pip", "list", "--format=json"], checkout)
    execute("tests", [python, "-m", "unittest", "discover", "-s", "tests", "-p", "test_*.py", "-v"], checkout)
    test_log = (here / "tests.stderr.txt").read_text(encoding="utf-8")
    match = re.search(r"Ran (\d+) tests? in", test_log)
    record["tests_run"] = int(match.group(1)) if match else 0
    if not record["tests_run"]:
        raise RuntimeError("no tests executed")
    fetch = [python, "scripts/fetch_dataset.py"]
    if args.ca_bundle:
        fetch.extend(["--ca-bundle", str(args.ca_bundle.resolve())])
    execute("fetch", fetch, checkout, timeout=330)
    for mode in ("synthetic", "source"):
        output = checkout / "data/processed" / f"clean-{mode}"
        execute(mode, [python, "scripts/run_pipeline.py", "--mode", mode, "--output", str(output)], checkout)
        actual = {p.relative_to(output).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in sorted(output.rglob("*")) if p.is_file()}
        expected = formal["outputs"][mode]["artifacts_sha256"]
        matched = actual == expected
        record["comparisons"][mode] = {"all_artifact_hashes_match": matched, "artifacts_compared": len(actual),
                                       "actual_artifacts_sha256": actual}
        save()
        if not matched:
            raise RuntimeError(f"{mode} output differs from reference")
    execute("scaffold", [python, "scripts/check_scaffold.py"], checkout)
    record["working_tree_clean_after_checks"] = not subprocess.check_output(["git", "status", "--porcelain"], cwd=checkout).strip()
    if not record["working_tree_clean_after_checks"]:
        raise RuntimeError("verification changed tracked or unignored files")
    record["status"] = "completed"
except Exception as exc:
    record["status"] = "failed"
    record["error"] = {"type": type(exc).__name__, "message": str(exc)}
finally:
    record["finished_at"] = now()
    record["exit_code"] = 0 if record["status"] == "completed" else 1
    save()
    print(json.dumps({key: value for key, value in record.items() if key != "comparisons"}, ensure_ascii=False, indent=2))
raise SystemExit(record["exit_code"])
