"""Read-only completion of the named + direct-wheel dependency lock audit."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time
import traceback
from urllib.parse import unquote, urlparse

SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parents[3]
OUT = SCRIPT.parent
FORMAL = ROOT / "reports/runs/20261207T172216669256+0800-day4/run.json"
WRAPPER = ROOT / "reports/runs/day4-clean-clone-resumed/run.json"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def require(value, reason):
    if not value:
        raise ValueError(reason)


def main():
    result_path = OUT / "dependency_addendum.result.json"
    stdout_path = OUT / "dependency_addendum.stdout.txt"
    stderr_path = OUT / "dependency_addendum.stderr.txt"
    require(not any(path.exists() for path in (result_path, stdout_path, stderr_path)), "addendum outputs already exist")
    begin = time.perf_counter()
    result = {"started_at": datetime.now(timezone.utc).isoformat(), "script_sha256": digest(SCRIPT),
              "primary_audit_result_sha256": digest(OUT / "audit_result.json"),
              "scope": "All 27 exact-version and 2 direct-wheel requirements; verify locked install receipt and recorded installed versions, not re-download wheels."}
    error = ""
    try:
        formal, wrapper = read(FORMAL), read(WRAPPER)
        clone = Path(wrapper["clone_path"])
        environment_path = WRAPPER.parent / "environment/run.json"
        environment = read(environment_path)
        lock = subprocess.check_output(["git", "cat-file", "blob", formal["code_commit"] + ":requirements/day3.lock.txt"], cwd=ROOT)
        require(hashlib.sha256(lock).hexdigest() == environment["lock_sha256"] == digest(clone / "requirements/day3.lock.txt"), "lock identity mismatch")
        normalize = lambda name: re.sub(r"[-_.]+", "-", name).lower()
        expected, wheel_urls = {}, {}
        lines = [line.strip() for line in lock.decode().splitlines() if line.strip() and not line.startswith("#")]
        for line in lines:
            requirement, separator, content_hash = line.partition(" --hash=sha256:")
            require(separator and re.fullmatch(r"[0-9a-f]{64}", content_hash), "requirement is missing an exact wheel hash")
            if "==" in requirement:
                name, version = requirement.split("==", 1)
            else:
                name, separator, url = requirement.partition(" @ ")
                require(separator and urlparse(url).scheme == "https", "unsupported dependency form")
                filename = unquote(urlparse(url).path.rsplit("/", 1)[-1])
                wheel = re.fullmatch(r"([^-]+)-([^-]+)-[^-]+-[^-]+-[^-]+\.whl", filename)
                require(wheel and normalize(wheel[1]) == normalize(name), "direct wheel name/version cannot be verified")
                version = wheel[2]
                wheel_urls[normalize(name)] = {"version": version, "sha256": content_hash}
            require(normalize(name) not in expected, "duplicate requirement")
            expected[normalize(name)] = version
        require(len(expected) == len(lines) == 29 and set(wheel_urls) == {"torch", "torchvision"}, "dependency inventory differs")
        for actual in (environment["versions_after"], formal["environment"]["packages"]):
            normalized = {normalize(name): version for name, version in actual.items()}
            require(all(normalized.get(name) == version for name, version in expected.items()), "installed dependency version differs")
        install = next(step for step in environment["steps"] if step["name"] == "install")
        require(install["exit_code"] == 0 and "--require-hashes" in install["command"], "bootstrap did not enforce hashes")
        result.update(status="completed", exit_code=0, requirements_checked=29,
                      exact_version_requirements=27, direct_wheel_requirements=2,
                      direct_wheels=wheel_urls, environment_receipt_sha256=digest(environment_path),
                      clone_and_formal_package_versions_match=True, bootstrap_require_hashes=True)
    except Exception as exc:
        result.update(status="failed", exit_code=1, error={"type": type(exc).__name__, "message": str(exc)})
        error = traceback.format_exc()
    result.update(finished_at=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.perf_counter() - begin,
                  source_unchanged=digest(SCRIPT) == result["script_sha256"])
    summary = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    with stdout_path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(summary)
    with stderr_path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(error)
    result.update(raw_stdout_sha256=digest(stdout_path), raw_stderr_sha256=digest(stderr_path))
    with result_path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps({"status": result["status"], "exit_code": result["exit_code"], "result": str(result_path)}))
    return result["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
