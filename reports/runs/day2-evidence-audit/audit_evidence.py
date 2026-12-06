"""Read-only audit of one saved run; writes evidence only beside this script.

No detector, benchmark generator, dataset adapter or test suite is imported.
Git is used only for version, ls-tree and show of the pinned code commit.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUN_ID = "20261206T121040690143+0800-day2"
COMMIT = "240556a4d8bd648ddb24a8ed90ea3219d8df7cd8"
RUN = ROOT / "reports/runs" / RUN_ID


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def tree_hashes(directory):
    return {path.relative_to(directory).as_posix(): digest(path.read_bytes())
            for path in sorted(directory.rglob("*")) if path.is_file()}


def confusion(truth, prediction):
    pairs = list(zip(truth, prediction, strict=True))
    tp = sum(a and b for a, b in pairs)
    fp = sum(not a and b for a, b in pairs)
    fn = sum(a and not b for a, b in pairs)
    tn = sum(not a and not b for a, b in pairs)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "samples": len(pairs),
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
            "precision_undefined_reason": None if tp + fp else "no_predicted_positives",
            "recall_undefined_reason": None if tp + fn else "no_ground_truth_positives"}


def main():
    result_path = HERE / "audit_result.json"
    stdout_path = HERE / "audit.stdout.txt"
    if result_path.exists() or stdout_path.exists():
        raise FileExistsError("Audit output already exists; preserve previous evidence.")
    result = {"schema_version": 1, "started_at_utc": datetime.now(timezone.utc).isoformat(),
              "audit_script_sha256": digest(Path(__file__).read_bytes()),
              "tool_versions": {"python": platform.python_version(), "os": platform.platform(),
                                "git": git("--version").decode().strip()},
              "command": [sys.executable, "-B", "reports/runs/day2-evidence-audit/audit_evidence.py"],
              "run_id": RUN_ID, "code_commit": COMMIT, "checks": [],
              "method": "Read saved files, hash bytes, read Git blobs, and independently count saved labels/predictions.",
              "limitations": ["No test suite, detector or full pipeline was rerun.",
                              "Clean-at-start and unchanged-during-run are recorded historical flags; present files and commit bytes are separately checked.",
                              "The audit does not establish real-anomaly truth or robot task success."]}

    def check(name, passed, **details):
        result["checks"].append({"name": name, "passed": bool(passed), **details})

    try:
        record = read_json(RUN / "run.json")
        source_manifest = read_json(RUN / "source_manifest.json")
        result["evidence_input_sha256"] = {name: digest((RUN / name).read_bytes()) for name in
            ("run.json", "source_manifest.json", "synthetic.summary.json", "source.summary.json",
             "synthetic/injection_manifest.jsonl", "synthetic/predictions.jsonl", "tests.stderr.txt")}
        check("run_completion_and_historical_flags", record["code_commit"] == COMMIT
              and record["working_tree_clean"] is True and record["source_snapshot_path"] is None
              and record["source_unchanged_during_run"] is True and record["status"] == "completed"
              and record["exit_code"] == 0, working_tree_clean=record["working_tree_clean"],
              source_unchanged_during_run=record["source_unchanged_during_run"])

        tree_names = set(git("ls-tree", "-r", "--name-only", "-z", COMMIT).decode("utf-8").split("\0")) - {""}
        code_names = {name for name in tree_names if not name.startswith("reports/")}
        git_mismatches = []
        live_mismatches = []
        for name, expected in source_manifest.items():
            if digest(git("show", f"{COMMIT}:{name}")) != expected:
                git_mismatches.append(name)
            if not (ROOT / name).is_file() or digest((ROOT / name).read_bytes()) != expected:
                live_mismatches.append(name)
        check("source_manifest_matches_commit_blobs", not git_mismatches and code_names == set(source_manifest),
              files_checked=len(source_manifest), mismatches=git_mismatches,
              missing_manifest_paths=sorted(code_names - set(source_manifest)),
              extra_manifest_paths=sorted(set(source_manifest) - code_names))
        check("manifest_files_still_match_at_audit", not live_mismatches,
              files_checked=len(source_manifest), mismatches=live_mismatches)

        summaries = {}
        for mode in ("synthetic", "source"):
            out = record["outputs"][mode]
            directory = (ROOT / out["path"]).resolve()
            if not directory.is_relative_to(ROOT):
                raise ValueError("recorded output escapes repository")
            actual = tree_hashes(directory)
            rebuild = tree_hashes(ROOT / "data/processed" / RUN_ID / (mode + "-rebuild"))
            expected = out["artifacts_sha256"]
            mismatches = sorted(name for name in set(actual) | set(expected) if actual.get(name) != expected.get(name))
            check(mode + "_artifact_hashes_and_rebuild", not mismatches and actual == rebuild
                  and out["independent_rebuild_identical"] is True,
                  files_checked=len(expected), mismatches=mismatches, rebuild_identical=actual == rebuild)
            summary = read_json(directory / "summary.json")
            summaries[mode] = summary
            check(mode + "_public_summary_and_stdout", summary == read_json(RUN / (mode + ".summary.json"))
                  and summary == read_json(RUN / (mode + ".stdout.txt"))
                  and summary == read_json(RUN / (mode + "_rebuild.stdout.txt"))
                  and (directory / "report.html").read_bytes() == (RUN / (mode + ".report.html")).read_bytes()
                  and summary["input_unchanged_during_run"] is True)
            if mode == "source":
                hashes = {name: digest((ROOT / "data/raw/aloha-v21" / name).read_bytes())
                          for name in summary["input_sha256"]}
            else:
                hashes = {name: digest((ROOT / name).read_bytes()) for name in summary["input_sha256"]}
            check(mode + "_input_hashes", hashes == summary["input_sha256"], files_checked=len(hashes))

        expected_steps = ["tests", "synthetic", "synthetic_rebuild", "source", "source_rebuild", "scaffold"]
        steps = record["steps"]
        check("six_steps_successful", [step["name"] for step in steps] == expected_steps
              and all(step["exit_code"] == 0 and step["passed"] is True for step in steps),
              steps=[{"name": s["name"], "exit_code": s["exit_code"]} for s in steps])
        tests_text = (RUN / "tests.stderr.txt").read_text(encoding="utf-8")
        matches = re.findall(r"Ran (\d+) tests? in", tests_text)
        ok_lines = re.findall(r"^test_.* \.\.\. ok$", tests_text, flags=re.MULTILINE)
        check("test_log_69_ok", matches == ["69"] and len(ok_lines) == 69
              and tests_text.rstrip().endswith("OK") and steps[0]["tests_run"] == 69,
              logged_test_count=int(matches[0]) if matches else None, individual_ok_lines=len(ok_lines))
        scaffold = read_json(RUN / "scaffold.stdout.txt")
        check("scaffold_stdout_success", scaffold["status"] == "passed" and scaffold["errors"] == [])

        labels = [json.loads(line) for line in (RUN / "synthetic/injection_manifest.jsonl").read_text(encoding="utf-8").splitlines()]
        predictions = [json.loads(line) for line in (RUN / "synthetic/predictions.jsonl").read_text(encoding="utf-8").splitlines()]
        label_ids = [row["case_id"] for row in labels]
        prediction_ids = [row["episode_id"] for row in predictions]
        check("case_identity_and_group_isolation", len(set(label_ids)) == len(label_ids) == 78
              and len(set(prediction_ids)) == len(prediction_ids) == 78 and set(label_ids) == set(prediction_ids)
              and all(len({row["split"] for row in labels if row["original_episode_id"] == parent}) == 1
                      for parent in {row["original_episode_id"] for row in labels}),
              cases=len(labels), original_parents=len({row["original_episode_id"] for row in labels}),
              case_kinds=len({row["kind"] for row in labels}))
        predicted_codes = {row["episode_id"]: {a["code"] for a in row["alerts"]} for row in predictions}
        codes = ("TIMESTAMP_INVALID", "TIMESTAMP_DUPLICATE", "TIMESTAMP_REVERSED", "TIME_GAP",
                 "FRAME_INDEX_INVALID", "FRAME_INDEX_ORDER", "FRAME_GAP", "STATE_SHAPE", "STATE_INVALID",
                 "ACTION_SHAPE", "ACTION_INVALID", "RGB_MISSING", "RGB_TIME_MISMATCH")
        check("all_saved_codes_in_audited_vocabulary",
              all(set(row["expected_codes"]).issubset(codes) for row in labels)
              and all(values.issubset(codes) for values in predicted_codes.values()))
        calculated = {}
        for split in ("all", "development", "validation", "test"):
            selected = [row for row in labels if split == "all" or row["split"] == split]
            calculated[split] = {"cases": len(selected),
                "by_type": {code: confusion([code in row["expected_codes"] for row in selected],
                                            [code in predicted_codes[row["case_id"]] for row in selected]) for code in codes},
                "any_flag": confusion([bool(row["expected_codes"]) for row in selected],
                                      [bool(predicted_codes[row["case_id"]]) for row in selected])}
        check("independent_saved_label_prediction_confusion", calculated == summaries["synthetic"]["benchmark"]["splits"])
        result["independently_recomputed_confusion"] = calculated
        source = summaries["source"]
        check("source_validation_explicit_zero", source["coverage"]["split_case_counts"]
              == {"development": 2, "validation": 0, "test": 1},
              split_case_counts=source["coverage"]["split_case_counts"])
        check("source_counts_and_scope", source["episode_count"] == 3 and source["frame_count"] == 1500
              and source["source_type"] == "simulation" and source["ground_truth_for_original_source"] is None
              and source["benchmark"] is None and source["status_counts"] == {"pass": 3}
              and source["check_status_counts"]["metric_geometry/not_evaluable"] == 3
              and source["check_status_counts"]["mask_tracking/not_evaluable"] == 3)
    except Exception as exc:
        result["audit_error"] = {"type": type(exc).__name__, "message": str(exc)}
    result["passed"] = bool(result["checks"]) and all(c["passed"] for c in result["checks"]) and "audit_error" not in result
    result["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    result["exit_code"] = 0 if result["passed"] else 1
    with result_path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    output = json.dumps({"run_id": RUN_ID, "code_commit": COMMIT, "passed": result["passed"],
                         "checks": len(result["checks"]),
                         "failed_checks": [c["name"] for c in result["checks"] if not c["passed"]],
                         "audit_error": result.get("audit_error"), "result": result_path.relative_to(ROOT).as_posix(),
                         "result_sha256": digest(result_path.read_bytes())}, ensure_ascii=False, indent=2) + "\n"
    with stdout_path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(output)
    print(output, end="")
    return result["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
