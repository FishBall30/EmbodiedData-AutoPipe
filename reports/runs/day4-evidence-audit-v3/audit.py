"""Independent Day 4 evidence arithmetic and provenance audit.

Does not import review.py, mask quality, the model backend, or any evaluator.
PyAV/Pillow only decode existing source data. Aggregate output is not independent
human ground truth, formal IV&V, segmentation accuracy, or a model rerun.
Run only after formal clean-clone execution and its wrapper have completed.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import time
import traceback

SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parents[3]
SPLITS = ("development", "validation", "test")
INDICES = (0, 120, 240, 360, 480)
DAY2 = "reports/runs/20261206T121040690143+0800-day2/run.json"
DAY3 = "reports/runs/20261207T112525845844+0800-day3/run.json"


class AuditFailure(Exception):
    pass


def require(condition, message):
    if not condition:
        raise AuditFailure(message)


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def pairs(values):
    result = {}
    for key, value in values:
        require(key not in result, "duplicate JSON key")
        result[key] = value
    return result


def parse(raw):
    return json.loads(raw, object_pairs_hook=pairs,
                      parse_constant=lambda _: (_ for _ in ()).throw(AuditFailure("nonfinite JSON")))


def read(path):
    return parse(Path(path).read_text(encoding="utf-8"))


def read_lines(path):
    return [parse(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def local(path, base=ROOT):
    value = Path(path)
    value = value if value.is_absolute() else base / value
    resolved = value.resolve()
    require(resolved.is_relative_to(ROOT.resolve()), "evidence path escapes repository")
    return resolved


def git(*args, cwd=ROOT):
    process = subprocess.run(["git", *args], cwd=cwd, capture_output=True, timeout=60)
    require(process.returncode == 0, "read-only Git command failed")
    return process.stdout


def blob(commit, name):
    return git("cat-file", "blob", f"{commit}:{name}")


def artifacts(path):
    path = local(path)
    require(path.is_dir(), "artifact directory is absent")
    return {file.relative_to(path).as_posix(): file_sha(file)
            for file in sorted(path.rglob("*")) if file.is_file()}


def number(actual, expected, label):
    if expected is None:
        require(actual is None, label + ": expected null")
    else:
        require(type(actual) in (float, int) and math.isfinite(actual)
                and math.isclose(actual, float(expected), rel_tol=0, abs_tol=1e-12), label + ": numeric mismatch")


def ratio(actual, numerator, denominator, label):
    number(actual["numerator"], numerator, label + " numerator")
    require(actual["denominator"] == denominator, label + ": denominator mismatch")
    number(actual["value"], Fraction(numerator, denominator) if type(numerator) is int and denominator
           else float(numerator) / denominator if denominator else None, label)
    require((actual["undefined_reason"] is None) == bool(denominator), label + ": undefined reason mismatch")


def mask_pixels(mask):
    """Independently expand foreground linear indices, rather than Boolean rows."""
    require(type(mask) is dict and set(mask) == {"size", "counts"}, "invalid RLE fields")
    size, runs = mask["size"], mask["counts"]
    require(type(size) is list and len(size) == 2 and all(type(n) is int and 1 <= n <= 2048 for n in size), "invalid RLE dimensions")
    total = math.prod(size)
    require(type(runs) is list and 1 <= len(runs) <= total + 1
            and all(type(n) is int and 0 <= n <= total for n in runs)
            and sum(runs) == total, "invalid RLE runs")
    occupied, position = set(), 0
    for index, count in enumerate(runs):
        if index % 2:
            occupied.update(range(position, position + count))
        position += count
    return occupied


def group_split(group):
    bucket = int(hashlib.sha256(f"20261206:{group}".encode()).hexdigest(), 16) % 10
    return "development" if bucket < 6 else "validation" if bucket < 8 else "test"


def binding(record):
    require(sha(canonical(record["candidate_mask"])) == record["candidate_mask_sha256"], "candidate RLE hash mismatch")
    payload = {key: value for key, value in record.items() if key not in ("candidate_mask", "binding_sha256")}
    require(sha(canonical(payload)) == record["binding_sha256"], "frame/object/image binding hash mismatch")
    require(record["candidate_mask"]["size"] == [record["height"], record["width"]], "bound mask size mismatch")


def index_rows(rows):
    indexed = {row["record_id"]: row for row in rows}
    require(len(indexed) == len(rows), "duplicate record identities")
    return indexed


def overlap(predicted, truth, pixels):
    intersection = len(predicted & truth)
    union = len(predicted | truth)
    return {"tp": intersection, "fp": len(predicted - truth), "fn": len(truth - predicted),
            "tn": pixels - union}, (Fraction(intersection, union) if union else None), (
                Fraction(2 * intersection, len(predicted) + len(truth)) if predicted or truth else None)


def check_aggregate(actual, rows):
    scored = [row for row in rows if row["counts"] is not None]
    totals = {name: sum(row["counts"][name] for row in scored) for name in ("tp", "fp", "fn", "tn")}
    require(actual["scored_records"] == len(scored) and actual["excluded_records"] == len(rows) - len(scored), "scored/excluded denominator mismatch")
    require(actual["pixel_counts"] == totals, "pixel aggregate confusion mismatch")
    require(actual["exclusion_reasons"] == dict(Counter(row["reason"] for row in rows if row["reason"])), "exclusion reasons mismatch")
    presence = {key: sum(row["presence"] == key for row in scored) for key in ("tp", "fp", "fn", "tn")}
    require(actual["presence_counts"] == presence, "presence aggregate confusion mismatch")
    ratio(actual["micro_iou"], totals["tp"], totals["tp"] + totals["fp"] + totals["fn"], "micro IoU")
    ratio(actual["micro_dice"], 2 * totals["tp"], 2 * totals["tp"] + totals["fp"] + totals["fn"], "micro Dice")
    for name in ("iou", "dice"):
        values = [row[name] for row in scored if row[name] is not None]
        ratio(actual["macro_" + name], sum(values, Fraction()), len(values), "macro " + name)
    require(actual["macro_excluded_empty_union"] == sum(row["iou"] is None for row in scored), "empty/empty macro denominator mismatch")
    ratio(actual["presence_precision"], presence["tp"], presence["tp"] + presence["fp"], "presence precision")
    ratio(actual["presence_recall"], presence["tp"], presence["tp"] + presence["fn"], "presence recall")


class Audit:
    def __init__(self, formal_path, wrapper_path):
        self.formal_path, self.wrapper_path = local(formal_path), local(wrapper_path)
        self.formal, self.wrapper = read(self.formal_path), read(self.wrapper_path)
        self.commit = self.formal["code_commit"]
        self.clone = local(self.wrapper["clone_path"])
        self.dev_path = ROOT / "reports/runs" / self.wrapper["reference_run"] / "run.json"
        self.dev = read(self.dev_path)
        self.dirs = {name: local(info["path"]) for name, info in self.formal["outputs"].items()}
        self.source = read(self.dirs["source"] / "summary.json")

    def execution(self):
        run, wrapper = self.formal, self.wrapper
        for value in (run, wrapper, self.dev):
            require(value["status"] == "completed" and value["exit_code"] == 0, "run did not complete successfully")
            require(datetime.fromisoformat(value["finished_at"]) >= datetime.fromisoformat(value["started_at"]), "negative run duration")
            require(value["steps"] and all(step["exit_code"] == 0 for step in value["steps"]), "nonzero subprocess step")
        require(run["working_tree_clean"] is True and run["source_unchanged_during_run"] is True, "formal source was dirty or changed")
        require(wrapper["code_commit"] == self.commit and wrapper["formal_run"] == run["run_id"], "formal and clone identities differ")
        require(wrapper["clone_working_tree_clean_before_formal_run"] is True
                and wrapper["source_unchanged_after_formal_run"] is True, "clone clean/source-stability evidence missing")
        require(self.dev["source_unchanged_during_run"] is True, "development source changed during comparison run")
        tests = next(step for step in run["steps"] if step["name"] == "tests")
        log = (self.formal_path.parent / tests["stderr_path"]).read_text(encoding="utf-8", errors="replace")
        parsed = re.findall(r"Ran (\d+) tests? in", log)
        require(len(parsed) == 1 and int(parsed[0]) == tests["tests_run"] > 0, "test count absent or mismatched")
        require(re.search(r"^OK\s*$", log, re.MULTILINE) is not None, "unittest did not report OK")
        # unittest writes the test prefix before executing the method. A real
        # warning can therefore interrupt that line and leave `ok` on its own
        # line. Count headers and terminal statuses separately; keep diagnostics.
        test_headers = sum(line.startswith("test_") and " ... " in line for line in log.splitlines())
        successful_statuses = sum(bool(re.match(r"test_.* \.\.\. ok$", line)) or line == "ok"
                                  for line in log.splitlines())
        require(test_headers == successful_statuses == tests["tests_run"], "individual test header/status count mismatch")
        require(wrapper["tests_run"] == tests["tests_run"], "wrapper test count mismatch")
        logs = {}
        for step in run["steps"]:
            require(step["passed"] is True, "formal step not passed")
            require(datetime.fromisoformat(step["finished_at"]) >= datetime.fromisoformat(step["started_at"]), "step duration negative")
            for field in ("stdout_path", "stderr_path"):
                path = self.formal_path.parent / step[field]
                logs[path.name] = file_sha(path)
        return {"formal_steps": len(run["steps"]), "clone_steps": len(wrapper["steps"]),
                "tests": tests["tests_run"], "individual_test_headers": test_headers,
                "successful_test_statuses": successful_statuses,
                "resource_warning_lines": sum("ResourceWarning:" in line for line in log.splitlines()),
                "raw_log_sha256": logs, "source_unchanged": True}

    def source_identity(self):
        require(re.fullmatch(r"[0-9a-f]{40}", self.commit) is not None, "not a full Git commit")
        manifest = read(self.formal_path.parent / "source_manifest.json")
        git_files = {name.decode() for name in git("ls-tree", "-r", "--name-only", "-z", self.commit).split(b"\0") if name}
        require(set(manifest) == {name for name in git_files if not name.startswith("reports/")}, "source manifest does not cover Git A sources exactly")
        eol_only, mismatches = [], []
        for name, expected in manifest.items():
            committed, cloned = blob(self.commit, name), (self.clone / name).read_bytes()
            if sha(committed) != expected or sha(cloned) != expected:
                if committed.replace(b"\r\n", b"\n") == cloned.replace(b"\r\n", b"\n"):
                    eol_only.append(name)
                else:
                    mismatches.append(name)
        require(not eol_only and not mismatches,
                f"Git A/source byte mismatch; EOL-only={len(eol_only)} other={len(mismatches)}; not byte-identical")
        require(git("rev-parse", "HEAD", cwd=self.clone).decode().strip() == self.commit, "clone checkout identity changed")
        require(not git("diff", "--name-only", "HEAD", cwd=self.clone).strip(), "clone tracked sources changed")
        untracked = git("ls-files", "--others", "--exclude-standard", cwd=self.clone).decode().splitlines()
        require(all(name.startswith("reports/") for name in untracked), "clone untracked source changes")
        return {"code_commit": self.commit, "git_blob_and_clone_files": len(manifest),
                "eol_only_mismatches": 0, "current_main_document_bytes_not_used_as_code_A": True}

    def resumed_bootstrap_provenance(self):
        """A continued fresh clone is one clone, with an explicitly failed attempt."""
        wrapper = self.wrapper
        if "resumed_from" not in wrapper:
            return {"resumed": False, "bootstrap_identity": "single uninterrupted wrapper"}
        previous_path = local(wrapper["resumed_from"])
        previous = read(previous_path)
        require(file_sha(previous_path) == wrapper["previous_wrapper_sha256"], "original failed wrapper changed")
        require(file_sha(self.wrapper_path.parent / "resume.py") == wrapper["orchestrator_sha256"],
                "resumption orchestrator changed after execution")
        require(previous["orchestrator_sha256"] == sha(blob(self.commit, "scripts/verify_day4_clone.py")),
                "original bootstrap orchestrator differs from Git A")
        require(previous["status"] == "failed" and previous["exit_code"] != 0
                and previous["code_commit"] == self.commit
                and local(previous["clone_path"]) == self.clone, "resume is not bound to the original failed same-clone attempt")
        require(previous["fresh_environment"] is True and previous["fresh_data"] is True
                and previous["fresh_model"] is False, "original bootstrap state differs from model-only failure")
        failed = [step for step in previous["steps"] if step["exit_code"] != 0]
        require([step["name"] for step in failed] == ["model"]
                and wrapper["failed_attempts"] == failed, "failed attempts were hidden or altered")
        original_model_path = previous_path.parent / "model/run.json"
        original_model = read(original_model_path)
        require(file_sha(original_model_path) == wrapper["original_model_failure_sha256"],
                "original failed model receipt changed")
        require(original_model["status"] == "failed" and original_model["exit_code"] != 0
                and original_model["files"] == [] and original_model["error_type"] == "URLError",
                "first model attempt was not the recorded empty network failure")
        failure_logs = {}
        for suffix in ("stdout.txt", "stderr.txt"):
            path = previous_path.parent / ("model." + suffix)
            failure_logs[path.name] = file_sha(path)
        # fetch_model redirects its diagnostics into its own evidence folder;
        # the wrapper stderr may legitimately be empty. Verify both raw layers.
        for name in ("stdout.txt", "stderr.txt"):
            path = previous_path.parent / "model" / name
            failure_logs["model/" + name] = file_sha(path)
        inner_error = read(previous_path.parent / "model/stderr.txt")
        outer_status = read(previous_path.parent / "model.stdout.txt")
        require(inner_error["error_type"] == original_model["error_type"] == "URLError"
                and outer_status["status"] == "failed" and outer_status["exit_code"] != 0
                and local(outer_status["record"]) == original_model_path,
                "original model failure raw diagnostic layers disagree")
        inherited = [step for step in wrapper["steps"] if "inherited_from_failed_wrapper" in step]
        passed = [step for step in previous["steps"] if step["exit_code"] == 0]
        require([step["name"] for step in passed] == ["clone", "checkout", "venv", "environment", "data", "expanded_data"],
                "incomplete original successful bootstrap")
        require(len(inherited) == len(passed), "inherited bootstrap steps missing")
        copies = {}
        for original, copied in zip(passed, inherited):
            require(copied == {**original, "inherited_from_failed_wrapper": wrapper["resumed_from"]},
                    "inherited bootstrap execution metadata changed")
            for suffix in ("stdout.txt", "stderr.txt"):
                source = previous_path.parent / (original["name"] + "." + suffix)
                target = self.wrapper_path.parent / source.name
                require(source.read_bytes() == target.read_bytes(), "copied bootstrap raw log differs")
                copies[source.relative_to(ROOT).as_posix()] = file_sha(source)
        require(wrapper["bootstrap_log_copies"] == copies, "bootstrap log-copy hash inventory differs")
        bootstrap_receipt_files = {}
        for name in ("environment", "expanded-data"):
            original_hashes = artifacts(previous_path.parent / name)
            require(original_hashes == artifacts(self.wrapper_path.parent / name), "bootstrap nested receipt copy differs")
            bootstrap_receipt_files[name] = len(original_hashes)
        retry_dir = local(wrapper["model_retry_source"])
        require(file_sha(retry_dir / "run.json") == wrapper["model_retry_source_sha256"], "successful retry receipt changed")
        retry_hashes = artifacts(retry_dir)
        require(retry_hashes == artifacts(self.wrapper_path.parent / "model"), "successful retry raw evidence copy differs")
        retry = read(retry_dir / "run.json")
        require(retry["status"] == "completed" and retry["exit_code"] == 0 and len(retry["files"]) == 5
                and all(item["action"] == "downloaded_verified" for item in retry["files"]),
                "retry did not freshly download all five model files")
        invocation_path = retry_dir / "invocation.json"
        invocation = read(invocation_path)
        require(file_sha(invocation_path) == wrapper["model_retry_invocation_sha256"],
                "bound successful retry invocation receipt changed")
        require(invocation["status"] == "completed" and invocation["exit_code"] == 0
                and invocation["attempts"] == 1 and invocation["source_script_unchanged"] is True,
                "retry outer process did not succeed once with unchanged source")
        require(local(invocation["cwd"]) == self.clone
                and local(invocation["command"][0]) == self.clone / ".venv/Scripts/python.exe"
                and invocation["command"][1] == "scripts/fetch_model.py", "retry did not execute in the same new clone")
        command = invocation["command"]
        require("--output" in command and local(command[command.index("--output") + 1]) == retry_dir,
                "retry command does not target the copied evidence directory")
        if "--model-dir" in command:
            require(local(command[command.index("--model-dir") + 1]) == self.clone / "checkpoints/sam2-tiny",
                    "retry model destination differs from formal clone")
        require(invocation["script_sha256"] == sha(blob(self.commit, "scripts/fetch_model.py"))
                and invocation["manifest_sha256"] == sha(blob(self.commit, "data/manifests/sam2_model.json")),
                "retry source/manifest not bound to Git A")
        for kind in ("stdout", "stderr"):
            require(file_sha(retry_dir / ("invocation." + kind + ".txt")) == invocation[kind + "_sha256"],
                    "retry outer raw log hash mismatch")
        require(datetime.fromisoformat(invocation["started_at"]) >= datetime.fromisoformat(previous["finished_at"])
                and datetime.fromisoformat(invocation["finished_at"]) <= datetime.fromisoformat(self.formal["started_at"]),
                "retry/formal process time ordering differs")
        return {"resumed": True, "distinct_clones": 1, "preserved_failed_model_attempts": 1,
                "first_failed_model_files": 0, "first_failed_error_type": "URLError",
                "original_failed_wrapper_sha256": file_sha(previous_path),
                "original_failed_model_receipt_sha256": file_sha(original_model_path),
                "original_failure_outer_log_sha256": failure_logs,
                "inherited_bootstrap_steps": len(inherited), "bootstrap_raw_logs_copied": len(copies),
                "bootstrap_receipt_files": bootstrap_receipt_files,
                "retry_model_files_freshly_downloaded": 5, "retry_evidence_files_copied": len(retry_hashes),
                "retry_invocation_sha256": file_sha(invocation_path),
                "scope": "same freshly created clone/environment continued after a preserved model download failure; no second clone claimed"}

    def assets_and_fresh_environment(self):
        source_manifest = parse(blob(self.commit, "data/manifests/aloha_day4_source.json"))
        model_manifest = parse(blob(self.commit, "data/manifests/sam2_model.json"))
        raw_relative = Path("data/raw/aloha-v21-day4")
        for entry in source_manifest["files"]:
            main = ROOT / raw_relative / entry["path"]
            actual = file_sha(main)
            require(main.stat().st_size == entry["expected_size_bytes"], "source asset size mismatch")
            require(actual == self.source["input_sha256"][entry["path"]], "source recorded hash mismatch")
            require(actual == file_sha(self.clone / raw_relative / entry["path"]), "fresh clone source bytes differ")
            if entry.get("expected_sha256"):
                require(actual == entry["expected_sha256"], "official source SHA256 mismatch")
            if entry.get("git_blob_sha1"):
                require(hashlib.sha1(f"blob {main.stat().st_size}\0".encode() + main.read_bytes()).hexdigest() == entry["git_blob_sha1"], "official source Git blob mismatch")
        require(len(self.source["input_sha256"]) == len(source_manifest["files"]), "source asset inventory mismatch")
        recorded_model = {item["path"]: item for item in self.source["model"]["files"]}
        for entry in model_manifest["files"]:
            main = ROOT / "checkpoints/sam2-tiny" / entry["path"]
            require(file_sha(main) == entry["sha256"] == recorded_model[entry["path"]]["sha256"], "model content hash mismatch")
            require(file_sha(self.clone / "checkpoints/sam2-tiny" / entry["path"]) == entry["sha256"], "fresh model bytes mismatch")
        model = self.source["model"]
        require(model["model_id"] == model_manifest["model_id"] and model["revision"] == model_manifest["revision"], "model identity mismatch")
        require(model["device"] == "cpu" and model["dtype"] == "float32" and model["attention"] == ["eager"]
                and model["threads"] == 1 and model["interop_threads"] == 1, "unexpected model execution settings")
        require(all(value == 0 for value in model["pretrained_loading_info"].values()), "partial pretrained checkpoint load")
        require(all(self.wrapper[key] is True for key in ("fresh_environment", "fresh_data", "fresh_model")), "fresh bootstrap not complete")
        environment = read(self.wrapper_path.parent / "environment/run.json")
        require(environment["status"] == "completed" and environment["exit_code"] == 0, "fresh environment setup failed")
        require(set(environment["versions_before"]) <= {"pip"}, "environment was not newly created")
        lock = blob(self.commit, "requirements/day3.lock.txt")
        require(environment["lock_sha256"] == sha(lock), "dependency lock mismatch")
        normalized = lambda name: re.sub(r"[-_.]+", "-", name).lower()
        versions = {normalized(name): version for name, version in environment["versions_after"].items()}
        required = re.findall(r"^([A-Za-z0-9_.-]+)==(\S+) --hash=sha256:[0-9a-f]{64}$", lock.decode(), re.MULTILINE)
        require(required and all(versions.get(normalized(name)) == version for name, version in required), "installed dependency versions differ from hash lock")
        expanded = read(self.wrapper_path.parent / "expanded-data/run.json")
        require(expanded["status"] == "completed" and expanded["exit_code"] == 0, "fresh expanded data acquisition failed")
        downloaded = read(self.wrapper_path.parent / "model/run.json")
        require(downloaded["status"] == "completed" and downloaded["exit_code"] == 0
                and all(item["action"] == "downloaded_verified" for item in downloaded["files"]), "fresh model download evidence missing")
        return {"source_assets": len(source_manifest["files"]), "model_assets": len(model_manifest["files"]),
                "locked_dependencies": len(required), "fresh_environment_data_model": True,
                "model_loading_complete": True, "no_model_inference_performed_by_audit": True}

    def artifact_reproducibility(self):
        require(file_sha(self.dev_path) == self.wrapper["reference_run_sha256"], "development comparison record changed")
        comparisons = {}
        for mode, info in self.formal["outputs"].items():
            actual = artifacts(self.dirs[mode])
            require(actual == info["artifacts_sha256"] == self.dev["outputs"][mode]["artifacts_sha256"], "formal/development artifact mismatch")
            require(actual == artifacts(self.clone / info["path"]), "clone/local output copy mismatch")
            match = self.wrapper["matches"][mode]
            require(match["all_bytes_identical"] is True and match["artifacts_sha256"] == actual
                    and match["artifacts_compared"] == len(actual) and match["mismatches"] == [], "clone match claim differs from actual artifacts")
            require((self.dirs[mode] / "summary.json").read_bytes() == (self.formal_path.parent / info["summary_path"]).read_bytes(), "public summary differs from actual output")
            comparisons[mode] = len(actual)
        cloned_report = self.clone / "reports/runs" / self.formal["run_id"]
        actual_reports = artifacts(self.formal_path.parent)
        require(actual_reports == artifacts(cloned_report), "formal report copy mismatch")
        require(self.wrapper["formal_report_copy"]["all_bytes_identical"] is True
                and self.wrapper["formal_report_copy"]["files"] == len(actual_reports), "formal report copy count mismatch")
        return {"artifact_counts": comparisons, "formal_report_copy_files": len(actual_reports),
                "development_formal_clone_bytes_identical": True}

    def synthetic_arithmetic(self):
        directory = self.dirs["synthetic"]
        bundle, evaluated = read(directory / "review_bundle.json"), read(directory / "evaluation.json")
        records, annotations, results = index_rows(bundle["records"]), index_rows(bundle["annotations"]), index_rows(evaluated["records"])
        require(len(records) == 33 and set(records) == set(annotations) == set(results), "synthetic identity coverage mismatch")
        cases = {"perfect", "partial_overlap", "disjoint", "missed", "absent_fp", "absent_empty",
                 "occluded", "unknown", "pending", "candidate_copy", "ai_label"}
        computed, split_cases = [], {split: set() for split in SPLITS}
        for key, record in records.items():
            binding(record)
            case, split = key.rsplit(":", 1)[-1], record["split"]
            require(case in cases and case not in split_cases[split], "synthetic case duplication")
            split_cases[split].add(case)
            require(record["source_type"] == "synthetic" and record["candidate_origin"] == "synthetic"
                    and record["original_episode_id"] == record["group_id"] and group_split(record["group_id"]) == split, "synthetic source/split identity mismatch")
            require(record["height"] == record["width"] == 4, "synthetic dimensions differ")
            predicted = mask_pixels(record["candidate_mask"])
            expected_predicted = {1, 2} if case == "partial_overlap" else {2, 3} if case == "disjoint" else set() if case in ("missed", "absent_empty") else {0, 1}
            require(predicted == expected_predicted, "synthetic candidate differs from fixed arithmetic")
            annotation, result = annotations[key], results[key]
            require(annotation["binding_sha256"] == record["binding_sha256"], "synthetic form binding differs")
            reason = "annotation_pending" if case == "pending" else "annotation_not_independent" if case in ("candidate_copy", "ai_label") else f"visibility_{case}" if case in ("occluded", "unknown") else None
            row = {"split": split, "counts": None, "iou": None, "dice": None, "presence": None, "reason": reason}
            if reason is None:
                truth = mask_pixels(annotation["mask"])
                require(truth == (set() if case.startswith("absent_") else {0, 1}), "synthetic ground truth differs from fixed geometry")
                require(annotation["provenance"]["annotator_kind"] == "synthetic"
                        and annotation["provenance"]["method"] == "synthetic_geometry"
                        and annotation["provenance"]["saw_candidate"] is False, "synthetic geometry provenance changed")
                row["counts"], row["iou"], row["dice"] = overlap(predicted, truth, 16)
                row["presence"] = { (True, True): "tp", (True, False): "fp", (False, True): "fn", (False, False): "tn" }[(bool(predicted), bool(truth))]
            require(result["excluded_reason"] == reason and result["pixel_counts"] == row["counts"]
                    and result["presence"] == row["presence"], "synthetic per-case result mismatch")
            number(result["iou"], row["iou"], "per-case IoU")
            number(result["dice"], row["dice"], "per-case Dice")
            computed.append(row)
        require(all(value == cases for value in split_cases.values()), "synthetic split case coverage differs")
        check_aggregate(evaluated["summary"]["evaluation"], computed)
        for split in SPLITS:
            check_aggregate(evaluated["summary"]["by_split"][split], [row for row in computed if row["split"] == split])
        require(read(directory / "summary.json")["evaluation"] == evaluated["summary"], "synthetic summary differs from detailed evaluation")
        return {"cases": 33, "scored": 18, "excluded": 15, "macro_denominator": 15,
                "per_split_pixel_counts": {"tp": 3, "fp": 5, "fn": 5, "tn": 83},
                "micro_iou": 3 / 13, "micro_dice": 3 / 8, "macro_iou": 4 / 15, "macro_dice": 0.3,
                "scope": "synthetic arithmetic only; not SAM2 accuracy"}

    def source_pending_and_bindings(self):
        directory = self.dirs["source"]
        bundle, evaluated = read(directory / "review_bundle.json"), read(directory / "evaluation.json")
        records = index_rows(bundle["records"])
        annotations, reviews, results = index_rows(bundle["annotations"]), index_rows(bundle["reviews"]), index_rows(evaluated["records"])
        require(len(records) == 100 and set(records) == set(annotations) == set(reviews) == set(results), "source mask/form coverage mismatch")
        areas, group_splits, decoded_masks = [], {}, 0
        masks = {}
        for episode in range(10):
            rows = read_lines(directory / f"episode-{episode:06d}/masks.jsonl")
            require([row["frame_index"] for row in rows] == list(INDICES), "source per-episode sampling mismatch")
            for frame in rows:
                require([obj["object_id"] for obj in frame["objects"]] == [1, 2], "source object set differs")
                for obj in frame["objects"]:
                    masks[(f"aloha-{episode:06d}", frame["frame_index"], obj["object_id"])] = obj["mask"]
        for key, record in records.items():
            binding(record)
            require(record["source_type"] == "simulation" and record["candidate_origin"] == "sam2"
                    and record["width"] == 640 and record["height"] == 480, "source candidate coordinates differ")
            identity = (record["episode_id"], record["frame_index"], record["object_id"])
            require(masks[identity] == record["candidate_mask"], "bundle candidate differs from raw model mask")
            require(record["group_id"] == record["original_episode_id"] == record["episode_id"]
                    and group_split(record["group_id"]) == record["split"], "source original-group split mismatch")
            group_splits.setdefault(record["group_id"], set()).add(record["split"])
            areas.append(len(mask_pixels(record["candidate_mask"])))
            decoded_masks += 1
            annotation, review, result = annotations[key], reviews[key], results[key]
            require(annotation["binding_sha256"] == review["binding_sha256"] == record["binding_sha256"], "pending source form binding mismatch")
            require(annotation["status"] == review["status"] == "pending", "source review or annotation fabricated")
            require(all(annotation[name] is None for name in ("mask", "visibility", "annotated_at"))
                    and all(value is None for value in annotation["provenance"].values()), "pending source annotation contains ground truth")
            require(all(review[name] is None for name in ("reviewer_id", "reviewer_kind", "reviewed_at", "verdict")), "pending source review contains human action")
            require(result["excluded_reason"] == "annotation_pending"
                    and all(result[name] is None for name in ("pixel_counts", "iou", "dice", "presence")), "unannotated source generated accuracy")
        require(len(group_splits) == 10 and all(len(splits) == 1 for splits in group_splits.values()), "source split leakage")
        empty_results = [{"counts": None, "iou": None, "dice": None, "presence": None,
                          "reason": "annotation_pending"} for _ in records]
        check_aggregate(evaluated["summary"]["evaluation"], empty_results)
        require(evaluated["summary"]["human_review_status"] == "pending"
                and evaluated["summary"]["review_counts"]["pending"] == 100
                and evaluated["summary"]["annotation_counts"]["pending"] == 100, "source pending aggregate mismatch")
        require(self.source["evaluation"] == evaluated["summary"] and self.source["human_review_status"] == "pending"
                and self.source["source_mask_accuracy"] is None and self.source["source_anomaly_recall"] is None, "source summary overstates unknown accuracy")
        require(self.source["source_episode_count"] == 10 and self.source["sampled_frame_count"] == 50
                and self.source["object_mask_count"] == 100 and self.source["source_frame_count"] == 5000, "source coverage aggregate mismatch")
        return {"episodes": 10, "sampled_frames": 50, "decoded_masks": decoded_masks,
                "pending_reviews": 100, "pending_annotations": 100, "source_accuracy": None,
                "mask_area_range_pixels": [min(areas), max(areas)],
                "independence_limit": "JSON attestation cannot establish human independence; no human truth supplied"}

    def video_rgb_pts(self):
        import av
        from PIL import Image
        directory = self.dirs["source"]
        provenance = read(directory / "bundle_provenance.json")
        require(provenance["bundle_sha256"] == file_sha(directory / "review_bundle.json"), "bundle file hash differs from provenance")
        assets = provenance["images"]
        require(len(assets) == 50 and assets == read(directory / "frame_assets.json"), "source frame asset inventory differs")
        lookup = {(asset["episode_id"], asset["frame_index"]): asset for asset in assets}
        require(len(lookup) == 50, "duplicate source frame asset")
        record_map = index_rows(read(directory / "review_bundle.json")["records"])
        prompt_manifest = parse(blob(self.commit, "configs/day4_source_prompts.json"))
        total, selected, covered, expected_group_counts = 0, 0, set(), Counter()
        blind = (directory / "blind-annotation.html").read_text(encoding="utf-8")
        require("candidate_mask" not in blind and "&quot;counts&quot;" not in blind, "blind page exposes candidate mask")
        for episode in range(10):
            episode_id = f"aloha-{episode:06d}"
            expected_group_counts[group_split(episode_id)] += 1
            video = ROOT / "data/raw/aloha-v21-day4/videos/chunk-000/observation.images.top" / f"episode_{episode:06d}.mp4"
            count = 0
            with av.open(str(video)) as container:
                require(len(container.streams.video) == 1, "source stream ambiguity")
                for index, frame in enumerate(container.decode(video=0)):
                    count += 1
                    require(frame.width == 640 and frame.height == 480, "decoded source dimensions differ")
                    if index not in INDICES:
                        continue
                    asset = lookup[(episode_id, index)]
                    base = frame.time_base or container.streams.video[0].time_base
                    require(frame.pts is not None and base is not None, "selected source PTS is absent")
                    require(frame.pts == asset["pts"] and Fraction(str(base)) == Fraction(asset["time_base"]), "recorded PTS/time base differ")
                    number(asset["timestamp"], float(frame.pts * base), "decoded timestamp")
                    array = frame.to_ndarray(format="rgb24")
                    raw = array.tobytes(order="C")
                    require(sha(raw) == asset["rgb_sha256"], "selected source RGB bytes differ")
                    if index == 0:
                        require(prompt_manifest["episodes"][episode]["rgb_sha256"] == sha(raw), "initial prompt frame hash mismatch")
                    for kind in ("original_png", "overlay_png"):
                        path = local(directory / asset[kind])
                        require(path.is_relative_to(directory) and file_sha(path) == asset[kind + "_sha256"], "image file hash mismatch")
                    with Image.open(directory / asset["original_png"]) as image:
                        require(image.mode == "RGB" and image.size == (640, 480)
                                and image.tobytes() == raw, "PNG differs from decoded original RGB")
                    require(len(asset["record_ids"]) == 2, "source image does not bind two objects")
                    for key in asset["record_ids"]:
                        require(key not in covered and key in record_map, "duplicate source image-record join")
                        row = record_map[key]
                        require(row["episode_id"] == episode_id and row["frame_index"] == index
                                and row["image_sha256"] == sha(raw), "source record not attached to original image")
                        number(row["timestamp"], float(frame.pts * base), "bound record timestamp")
                        covered.add(key)
                    selected += 1
            require(count == 500, "source episode did not decode 500 frames")
            total += count
        require(total == 5000 and selected == 50 and covered == set(record_map), "source decoded coverage mismatch")
        require(self.source["group_split_counts"] == dict(expected_group_counts), "source split count mismatch")
        return {"independently_decoded_original_frames": total, "selected_frames": selected,
                "RGB_PNG_PTS_and_record_bindings_verified": len(covered),
                "source_group_split_counts": dict(expected_group_counts), "geometry_and_human_truth_not_inferred": True}

    def reevaluation(self):
        info = self.formal["source_reevaluation"]
        directory = local(info["path"])
        actual = artifacts(directory)
        require(len(actual) == 6 and actual == info["artifacts_sha256"]
                == self.dev["source_reevaluation"]["artifacts_sha256"]
                == artifacts(self.clone / info["path"]), "six reevaluation artifacts are not reproducible")
        require((directory / "evaluation.json").read_bytes() == (self.dirs["source"] / "evaluation.json").read_bytes(), "pending reevaluation changed metrics")
        bundle = read(self.dirs["source"] / "review_bundle.json")
        require(read(directory / "reviews.used.json") == bundle["reviews"]
                and read(directory / "annotations.used.json") == bundle["annotations"], "reevaluation did not use original pending defaults")
        hashes = read(directory / "input_hashes.json")
        require(hashes["bundle_sha256"] == file_sha(self.dirs["source"] / "review_bundle.json")
                and hashes["provenance_sha256"] == file_sha(self.dirs["source"] / "bundle_provenance.json")
                and hashes["verified_image_files"] == 100, "reevaluation bound input inventory mismatch")
        require(hashes["reviews_sha256"] is None and hashes["annotations_sha256"] is None
                and hashes["used_default_reviews"] is True and hashes["used_default_annotations"] is True,
                "unrecorded human submissions in reevaluation")
        summary = read(directory / "summary.json")
        require(summary["model_inference_performed"] is False and summary["evaluation"]["human_review_status"] == "pending", "reevaluation scope overstatement")
        return {"artifacts": 6, "pending_evaluation_bytes_identical": True,
                "verified_image_files": 100, "human_inputs_submitted": False, "model_rerun": False}

    def legacy_regression(self):
        day2, day3 = read(ROOT / DAY2), read(ROOT / DAY3)
        counts = {}
        for mode in ("synthetic", "source"):
            directory = ROOT / "data/processed" / self.formal["run_id"] / ("day2-" + mode)
            expected = day2["outputs"][mode]["artifacts_sha256"]
            require(artifacts(directory) == expected and artifacts(self.clone / directory.relative_to(ROOT)) == expected, "Day2 legacy artifact regression")
            claim = self.formal["legacy_regression"][mode]
            require(claim["all_bytes_identical"] is True and claim["artifacts_compared"] == len(expected), "Day2 regression count differs")
            counts[mode] = len(expected)
        old_masks = self.clone / "data/processed" / self.formal["run_id"] / "day3-synthetic"
        expected = day3["outputs"]["synthetic"]["artifacts_sha256"]
        require(artifacts(old_masks) == expected, "Day3 synthetic regression")
        for path, expected_hash in self.formal["reference_files_sha256"].items():
            require(file_sha(ROOT / path) == expected_hash, "historical reference hash changed")
        require(sum(counts.values()) == 88 and len(expected) == 4, "historical regression scope changed")
        return {"Day2_artifacts": 88, "Day3_synthetic_artifacts": 4,
                "Day3_source_SAM2_not_rerun": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-run", type=Path, required=True)
    parser.add_argument("--clone-run", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=SCRIPT.parent)
    args = parser.parse_args()
    destination = local(args.output_dir)
    require(destination.is_relative_to(ROOT / "reports/runs"), "audit output must stay in reports/runs")
    destination.mkdir(parents=True, exist_ok=True)
    paths = [destination / name for name in ("audit_result.json", "stdout.txt", "stderr.txt")]
    require(not any(path.exists() for path in paths), "audit outputs exist; preserve failure evidence and choose a new output directory")
    started, begin, script_hash = now(), time.perf_counter(), file_sha(SCRIPT)
    result = {"schema_version": 1, "started_at": started, "audit_script_sha256": script_hash,
              "reference_run_sha256": file_sha(local(args.reference_run)),
              "clone_run_sha256": file_sha(local(args.clone_run)), "checks": [],
              "scope": "independent implementation and aggregate evidence review; not human pixel truth or formal IV&V",
              "production_evaluators_imported": False, "model_inference_performed": False}
    result["prior_audit_attempts"] = []
    for name in ("day4-evidence-audit", "day4-evidence-audit-v2"):
        previous_path = ROOT / "reports/runs" / name / "audit_result.json"
        if previous_path.exists():
            previous = read(previous_path)
            result["prior_audit_attempts"].append({"path": previous_path.relative_to(ROOT).as_posix(),
                "sha256": file_sha(previous_path), "status": previous["status"],
                "exit_code": previous["exit_code"], "error": previous.get("error"),
                "preserved_raw_stdout_sha256": previous["raw_stdout_sha256"],
                "preserved_raw_stderr_sha256": previous["raw_stderr_sha256"]})
    exit_code = 0
    with paths[1].open("x", encoding="utf-8", newline="\n") as out, paths[2].open("x", encoding="utf-8", newline="\n") as err:
        with redirect_stdout(out), redirect_stderr(err):
            try:
                audit = Audit(args.reference_run, args.clone_run)
                checks = (("execution_and_real_tests", audit.execution),
                          ("Git_A_and_source_bytes", audit.source_identity),
                          ("resumed_bootstrap_and_preserved_failure", audit.resumed_bootstrap_provenance),
                          ("actual_assets_and_fresh_environment", audit.assets_and_fresh_environment),
                          ("all_artifact_reproducibility", audit.artifact_reproducibility),
                          ("independent_synthetic_pixel_arithmetic", audit.synthetic_arithmetic),
                          ("source_masks_bindings_and_pending_truth", audit.source_pending_and_bindings),
                          ("independent_video_RGB_PTS_redecode", audit.video_rgb_pts),
                          ("pending_source_reevaluation", audit.reevaluation),
                          ("historical_regressions", audit.legacy_regression))
                for name, function in checks:
                    tick = time.perf_counter()
                    try:
                        details = function()
                        result["checks"].append({"name": name, "passed": True,
                            "elapsed_seconds": time.perf_counter() - tick, "details": details})
                        print(json.dumps({"check": name, "passed": True, "details": details}, ensure_ascii=False, allow_nan=False), flush=True)
                    except Exception:
                        result["checks"].append({"name": name, "passed": False,
                            "elapsed_seconds": time.perf_counter() - tick})
                        raise
                require(file_sha(SCRIPT) == script_hash, "audit source changed during execution")
                require(file_sha(local(args.reference_run)) == result["reference_run_sha256"]
                        and file_sha(local(args.clone_run)) == result["clone_run_sha256"], "audit evidence records changed during execution")
            except Exception as error:
                exit_code = 1
                result["error"] = {"type": type(error).__name__, "message": str(error)}
                traceback.print_exc()
            result.update(status="completed" if exit_code == 0 else "failed", exit_code=exit_code,
                          finished_at=now(), elapsed_seconds=time.perf_counter() - begin,
                          passed_checks=sum(check["passed"] for check in result["checks"]),
                          total_checks=10, audit_source_unchanged=file_sha(SCRIPT) == script_hash)
            print(json.dumps({"status": result["status"], "exit_code": exit_code,
                              "passed_checks": result["passed_checks"], "total_checks": 10}), flush=True)
    result["raw_stdout_sha256"], result["raw_stderr_sha256"] = file_sha(paths[1]), file_sha(paths[2])
    with paths[0].open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"status": result["status"], "exit_code": exit_code,
                      "passed_checks": result["passed_checks"], "total_checks": 10,
                      "result": str(paths[0])}, ensure_ascii=False))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
