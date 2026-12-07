"""Independent, aggregate-only Day 3 evidence audit; never runs SAM or QC code.

Run only after both the clean reference and clean-clone verification finish:
  python audit.py --reference-run <clean/run.json> --clone-run <clone/run.json>

All arithmetic, RLE decoding, identity joins and confusion counts below are
independent of embodied_data. PyAV is used only to decode the original pinned
videos again. Existing audit outputs are never overwritten.
"""

from __future__ import annotations

import argparse
from collections import Counter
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


SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parents[3]
DESTINATION = SCRIPT.parent
DAY2_RUN = "reports/runs/20261206T121040690143+0800-day2/run.json"
EXPECTED_INDICES = list(range(0, 481, 40))
CODES = ("empty_mask", "small_mask", "area_change", "low_adjacent_iou",
         "high_centroid_speed", "object_overlap")
SPLITS = ("development", "validation", "test")
LABELS = {
    "stationary": [], "gentle_motion": [], "valid_recovery": [],
    "empty_middle": ["empty_mask"], "single_pixel": ["small_mask", "area_change"],
    "large_area_burst": ["area_change"],
    "displaced_mask": ["low_adjacent_iou", "high_centroid_speed"],
    "subthreshold_area_burst": ["area_change"],
    "identity_overlap": ["low_adjacent_iou", "high_centroid_speed", "object_overlap"],
    "unknown_time": None,
}


class AuditFailure(Exception):
    def __init__(self, code, details=None):
        super().__init__(code)
        self.code, self.details = code, details or {}


def require(condition, code, details=None):
    if not condition:
        raise AuditFailure(code, details)


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "duplicate_json_key")
        result[key] = value
    return result


def parse_json(data):
    return json.loads(data, object_pairs_hook=unique_object,
                      parse_constant=lambda _: (_ for _ in ()).throw(AuditFailure("nonfinite_json_constant")))


def read_json(path):
    return parse_json(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path):
    return [parse_json(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def digest_file(path, git_blob=False):
    path = Path(path)
    digest = hashlib.sha256()
    blob = hashlib.sha1(f"blob {path.stat().st_size}\0".encode("ascii")) if git_blob else None
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
            if blob is not None:
                blob.update(chunk)
    return (digest.hexdigest(), blob.hexdigest()) if blob is not None else digest.hexdigest()


def local_path(path, boundary=ROOT):
    value = Path(path)
    if not value.is_absolute():
        value = ROOT / value
    value = value.resolve()
    require(value.is_relative_to(Path(boundary).resolve()), "evidence_path_outside_expected_boundary")
    return value


def relative(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def git_bytes(*args, repository=ROOT):
    result = subprocess.run(["git", *args], cwd=repository, capture_output=True, timeout=60)
    require(result.returncode == 0, "git_read_failed")
    return result.stdout


def blob(commit, path):
    return git_bytes("cat-file", "blob", f"{commit}:{path}")


def tree_files(commit):
    result = {}
    for item in git_bytes("ls-tree", "-r", "-z", commit).split(b"\0"):
        if item:
            header, name = item.split(b"\t", 1)
            mode, kind, object_id = header.split()
            require(kind == b"blob", "unsupported_nonblob_source_entry")
            result[name.decode("utf-8")] = object_id.decode("ascii")
    return result


def artifact_hashes(directory):
    directory = Path(directory)
    require(directory.is_dir(), "artifact_directory_missing")
    return {path.relative_to(directory).as_posix(): digest_file(path)
            for path in sorted(directory.rglob("*")) if path.is_file()}


def option(command, name, default=None):
    if name not in command:
        return default
    index = command.index(name)
    require(index + 1 < len(command), "command_option_missing_value")
    return command[index + 1]


def number(value):
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def same_number(actual, expected, code):
    if expected is None:
        require(actual is None, code)
    else:
        require(number(actual) and math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-10), code)


def same_vector(actual, expected, code):
    if expected is None:
        require(actual is None, code)
    else:
        require(type(actual) is list and len(actual) == len(expected), code)
        for a, b in zip(actual, expected):
            same_number(a, b, code)


def time_value(value):
    result = datetime.fromisoformat(value)
    require(result.tzinfo is not None, "run_time_missing_timezone")
    return result


def verified_tests(path, expected):
    text = Path(path).read_text(encoding="utf-8", errors="strict")
    matches = re.findall(r"^Ran (\d+) tests? in [0-9.]+s\s*$", text, flags=re.MULTILINE)
    require(len(matches) == 1 and int(matches[0]) > 0, "missing_actual_nonzero_unittest_count")
    count = int(matches[0])
    require(count == expected, "unittest_count_disagrees_with_record")
    require(re.search(r"^OK\s*$", text, flags=re.MULTILINE) is not None, "unittest_not_unqualified_success")
    successes = len(re.findall(r"^test_.* \.\.\. ok\s*$", text, flags=re.MULTILINE))
    require(successes == count, "unittest_verbose_success_count_disagrees")
    return count


def check_step_times(record, directory, expected_names, clone=False):
    start, end = time_value(record["started_at"]), time_value(record["finished_at"])
    require(start <= end, "run_time_order_invalid")
    steps = record["steps"]
    require([s["name"] for s in steps] == expected_names, "unexpected_or_missing_execution_steps")
    previous = start
    logs = {}
    for step in steps:
        began, finished = time_value(step["started_at"]), time_value(step["finished_at"])
        require(start <= previous <= began <= finished <= end, "step_time_order_invalid")
        require(type(step["exit_code"]) is int and step["exit_code"] == 0, "step_failed")
        if not clone:
            require(step["passed"] is True, "step_not_marked_passed")
        for channel in ("stdout", "stderr"):
            filename = step["name"] + "." + channel + ".txt" if clone else step[channel + "_path"]
            path = local_path(directory / filename, directory)
            require(path.is_file(), "step_raw_output_missing")
            logs[step["name"] + "/" + channel] = digest_file(path)
        previous = finished
    return logs


def verify_files_from_manifest(base, entries, size_key, sha_key):
    hashes, total = {}, 0
    require(len({entry["path"] for entry in entries}) == len(entries), "manifest_duplicate_file")
    for entry in entries:
        path = local_path(Path(base) / entry["path"], base)
        size = entry[size_key]
        require(type(size) is int and size > 0 and path.stat().st_size == size, "input_file_size_mismatch")
        digest, git_sha = digest_file(path, git_blob=True)
        require(sha_key in entry or "git_blob_sha1" in entry, "input_missing_expected_hash")
        if sha_key in entry:
            require(digest == entry[sha_key], "input_sha256_mismatch")
        if "git_blob_sha1" in entry:
            require(git_sha == entry["git_blob_sha1"], "input_git_blob_sha1_mismatch")
        hashes[entry["path"]] = digest
        total += size
    return hashes, total


def binary_mask(rle, width, height):
    """Independent flat-byte decoding, deliberately unlike interval QC code."""
    require(type(rle) is dict and set(rle) == {"size", "counts"}, "invalid_mask_rle_fields")
    require(rle["size"] == [height, width] and all(type(v) is int for v in rle["size"]), "invalid_mask_rle_size")
    require(type(width) is int and type(height) is int and 0 < width <= 2048 and 0 < height <= 2048,
            "invalid_mask_dimensions")
    pixels = width * height
    counts = rle["counts"]
    require(type(counts) is list and 1 <= len(counts) <= pixels + 1, "invalid_mask_run_count")
    require(all(type(run) is int and 0 <= run <= pixels for run in counts) and sum(counts) == pixels,
            "invalid_mask_run_lengths")
    flat = bytearray()
    for index, length in enumerate(counts):
        flat.extend(bytes([index % 2]) * length)
    area = sum(flat)
    if not area:
        return flat, {"area": 0, "centroid": None, "bbox": None}
    x_sum = y_sum = 0
    left, top, right, bottom = width, height, -1, -1
    for index, occupied in enumerate(flat):
        if occupied:
            y, x = divmod(index, width)
            x_sum += x
            y_sum += y
            left, top, right, bottom = min(left, x), min(top, y), max(right, x), max(bottom, y)
    return flat, {"area": area, "centroid": [x_sum / area + 0.5, y_sum / area + 0.5],
                  "bbox": [left, top, right + 1, bottom + 1]}


def flat_iou(left, right):
    intersection = sum(a & b for a, b in zip(left, right))
    union = sum(a | b for a, b in zip(left, right))
    return intersection / union if union else None


def verify_track_statistics(frames, report, config):
    """Recompute saved geometry, candidate flags and denominator accounting."""
    stored = {(r["frame_index"], r["object_id"]): r for r in report["records"]}
    require(len(stored) == len(report["records"]), "duplicate_saved_mask_record")
    counts = Counter({code: 0 for code in CODES})
    checks = {key: {"evaluated": 0, "not_evaluable": 0}
              for key in ("area", "adjacent_iou", "area_ratio", "centroid_speed", "overlap")}
    previous = None
    record_count = review_count = 0
    for frame in frames:
        width, height, frame_index, timestamp = frame["width"], frame["height"], frame["frame_index"], frame["timestamp"]
        require(type(frame_index) is int and (previous is None or frame_index > previous["index"]), "invalid_original_frame_order")
        masks = {obj["object_id"]: binary_mask(obj["mask"], width, height) for obj in frame["objects"]}
        require(len(masks) == len(frame["objects"]) and set(masks) == {1, 2}, "saved_mask_identity_set_invalid")
        valid_time = number(timestamp) and 0 <= timestamp <= 1e12
        flags = {identity: set() for identity in masks}
        overlaps = {identity: {} for identity in masks}
        for identity, (flat, stats) in masks.items():
            key = (frame_index, identity)
            require(key in stored, "saved_mask_record_missing")
            row = stored[key]
            require(row["width"] == width and row["height"] == height and row["area"] == stats["area"], "saved_mask_area_or_shape_mismatch")
            same_vector(row["centroid_xy"], stats["centroid"], "saved_centroid_mismatch")
            require(row["bbox_xyxy"] == stats["bbox"], "saved_bbox_mismatch")
            same_number(row["timestamp"], timestamp if valid_time else None, "saved_timestamp_mismatch")
            require(row["previous_frame_index"] == (previous["index"] if previous else None), "saved_previous_frame_mismatch")
            checks["area"]["evaluated"] += 1
            if stats["area"] == 0:
                flags[identity].add("empty_mask")
            elif stats["area"] < config["min_area_pixels"]:
                flags[identity].add("small_mask")
            if previous is None:
                reason = "first_frame"
            elif not valid_time or not previous["valid_time"]:
                reason = "missing_or_invalid_timestamp"
            elif timestamp <= previous["time"]:
                reason = "non_increasing_timestamp"
            elif not stats["area"] or not previous["masks"][identity][1]["area"]:
                reason = "empty_current_or_previous_mask"
            else:
                reason = None
            for name in ("adjacent_iou", "area_ratio", "centroid_speed"):
                checks[name]["not_evaluable" if reason else "evaluated"] += 1
            iou = ratio = speed = normalized = None
            if reason is None:
                old_flat, old_stats = previous["masks"][identity]
                iou = flat_iou(old_flat, flat)
                ratio = max(old_stats["area"], stats["area"]) / min(old_stats["area"], stats["area"])
                speed = math.hypot(*(a - b for a, b in zip(stats["centroid"], old_stats["centroid"]))) / (timestamp - previous["time"])
                normalized = speed / math.hypot(width, height)
                require(number(speed) and number(normalized), "nonfinite_speed_in_frozen_experiment")
                if iou < config["min_adjacent_iou"]:
                    flags[identity].add("low_adjacent_iou")
                if ratio > config["max_area_ratio"]:
                    flags[identity].add("area_change")
                if normalized > config["max_centroid_speed_diagonals_s"]:
                    flags[identity].add("high_centroid_speed")
            same_number(row["previous_iou"], iou, "saved_adjacent_iou_mismatch")
            same_number(row["area_ratio"], ratio, "saved_area_ratio_mismatch")
            same_number(row["centroid_speed_px_s"], speed, "saved_pixel_speed_mismatch")
            same_number(row["centroid_speed_diagonals_s"], normalized, "saved_diagonal_speed_mismatch")
            require(row["temporal_reason"] == reason and row["temporal_status"] == ("not_evaluable" if reason else "evaluated"),
                    "saved_temporal_status_mismatch")
        first, second = masks[1], masks[2]
        if first[1]["area"] and second[1]["area"]:
            iou = flat_iou(first[0], second[0])
            checks["overlap"]["evaluated"] += 1
            overlaps[1][2] = overlaps[2][1] = iou
            if iou > config["max_overlap_iou"]:
                flags[1].add("object_overlap")
                flags[2].add("object_overlap")
        else:
            checks["overlap"]["not_evaluable"] += 1
        for identity in masks:
            row = stored[(frame_index, identity)]
            saved_overlaps = {value["object_id"]: value["iou"] for value in row["overlaps"]}
            require(len(saved_overlaps) == len(row["overlaps"]) and set(saved_overlaps) == set(overlaps[identity]),
                    "saved_overlap_identity_mismatch")
            for other, value in overlaps[identity].items():
                same_number(saved_overlaps[other], value, "saved_overlap_iou_mismatch")
            require(row["flags"] == sorted(flags[identity]), "saved_review_flags_mismatch")
            counts.update(flags[identity])
            review_count += bool(flags[identity])
            record_count += 1
        previous = {"masks": masks, "time": timestamp, "valid_time": valid_time, "index": frame_index}
    require(record_count == len(stored), "unexpected_saved_mask_records")
    summary = report["summary"]
    require(summary["frame_count"] == len(frames) and summary["object_count"] == (2 if frames else 0)
            and summary["record_count"] == record_count and summary["review_candidate_records"] == review_count,
            "mask_summary_counts_mismatch")
    require(summary["flags_count"] == dict(counts) and summary["checks"] == checks, "mask_summary_denominators_mismatch")
    require(summary["ground_truth"] == "unknown" and summary["segmentation_accuracy"] is None
            and summary["robot_task_success"] is None, "mask_summary_overstates_truth")
    return {"frames": len(frames), "mask_records": record_count, "flags_count": dict(counts), "checks": checks,
            "review_candidate_records": review_count}


class Auditor:
    def __init__(self, reference_path, clone_path, stdout, stderr):
        self.reference_path = local_path(reference_path, ROOT / "reports")
        self.clone_record_path = local_path(clone_path, ROOT / "reports")
        self.reference = read_json(self.reference_path)
        self.clone = read_json(self.clone_record_path)
        self.clone_repository = local_path(self.clone["clone_path"], ROOT / "artifacts")
        self.formal_in_clone = self.clone.get("formal_run") == self.reference["run_id"]
        self.execution_root = self.clone_repository if self.formal_in_clone else ROOT
        self.directory = self.reference_path.parent
        self.commit = self.reference["code_commit"]
        self.stdout, self.stderr = stdout, stderr
        self.result = {"schema_version": 1, "is_template": False, "status": "running", "started_at": now(),
                       "audit_script_sha256": digest_file(SCRIPT), "code_commit": self.commit,
                       "reference_run": relative(self.reference_path), "reference_run_sha256": digest_file(self.reference_path),
                       "clone_run": relative(self.clone_record_path), "clone_run_sha256": digest_file(self.clone_record_path),
                       "checks": [], "scope": "Independent file/hash/arithmetic audit; no model inference or project QC import.",
                       "publication_scope": "Aggregate counts and evidence hashes only; no source images, RLE, prompts or per-frame coordinates."}
        self.started_clock = time.perf_counter()
        self.outputs = {mode: local_path(info["path"]) for mode, info in self.reference.get("outputs", {}).items()}
        self.summaries = {mode: read_json(path / "summary.json") for mode, path in self.outputs.items()}
        self.config = parse_json(blob(self.commit, "configs/day3.json"))
        self.model_manifest = parse_json(blob(self.commit, "data/manifests/sam2_model.json"))
        self.data_manifest = parse_json(blob(self.commit, "data/manifests/aloha_source.json"))
        self.prompts = parse_json(blob(self.commit, "configs/day3_source_prompts.json"))
        source_command = next(s["command"] for s in self.reference["steps"] if s["name"] == "mask_source")
        self.raw_dir = local_path(option(source_command, "--data-dir", self.execution_root / "data/raw/aloha-v21"), self.execution_root / "data/raw")
        self.model_dir = local_path(option(source_command, "--model-dir", self.execution_root / "checkpoints/sam2-tiny"), self.execution_root / "checkpoints")

    def section(self, name, function):
        begin = now()
        try:
            details = function()
            entry = {"name": name, "passed": True, "started_at": begin, "finished_at": now(), "details": details}
        except Exception as exc:
            entry = {"name": name, "passed": False, "started_at": begin, "finished_at": now(),
                     "error_type": type(exc).__name__, "error_code": exc.code if isinstance(exc, AuditFailure) else "unexpected_audit_error",
                     "details": exc.details if isinstance(exc, AuditFailure) else {}}
            print(json.dumps({"check": name, "error_type": entry["error_type"], "error_code": entry["error_code"]}), file=self.stderr, flush=True)
        self.result["checks"].append(entry)
        line = json.dumps({"check": name, "passed": entry["passed"]})
        print(line, file=self.stdout, flush=True)
        print(line, flush=True)

    def reference_execution(self):
        run = self.reference
        require(run.get("status") == "completed" and run.get("exit_code") == 0 and run.get("is_template") is False,
                "reference_not_successful_actual_run")
        require(run.get("working_tree_clean") is True and run.get("source_unchanged_during_run") is True
                and run.get("source_snapshot_path") is None, "reference_source_not_clean_and_unchanged")
        require(set(run["outputs"]) == {"synthetic", "source"}, "reference_modes_incomplete")
        require(all(Path(step["command"][0]).resolve().parent.parent.parent == self.execution_root
                    for step in run["steps"]), "formal_steps_not_run_by_declared_checkout_environment")
        logs = check_step_times(run, self.directory,
                                ["tests", "legacy_synthetic", "mask_synthetic", "legacy_source", "mask_source", "scaffold"])
        tests = run["steps"][0]["tests_run"]
        require(type(tests) is int and tests == 123, "frozen_experiment_test_count_changed")
        verified_tests(self.directory / run["steps"][0]["stderr_path"], tests)
        require(self.config["frame_indices"] == EXPECTED_INDICES, "frozen_sampling_protocol_changed")
        require(self.config["mask_quality"] == {"min_area_pixels": 4, "max_area_ratio": 4.0,
                "min_adjacent_iou": 0.05, "max_centroid_speed_diagonals_s": 0.5, "max_overlap_iou": 0.2},
                "frozen_quality_protocol_changed")
        return {"steps": len(run["steps"]), "actual_tests_passed": tests, "raw_log_sha256": logs,
                "source_unchanged_recorded": True, "formal_execution_inside_fresh_clone": self.formal_in_clone}

    def source_git_bytes(self):
        manifest = read_json(self.directory / "source_manifest.json")
        files = {name for name in tree_files(self.commit) if not name.startswith("reports/")}
        require(set(manifest) == files, "source_manifest_file_set_differs_from_A")
        equal, eol_only, mismatches = 0, [], []
        for name in sorted(manifest):
            content = blob(self.commit, name)
            if sha(content) == manifest[name]:
                equal += 1
            elif manifest[name] in {sha(content.replace(b"\r\n", b"\n")),
                                   sha(content.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))}:
                eol_only.append(name)
            else:
                mismatches.append(name)
        details = {"files": len(files), "byte_equal_files": equal, "eol_only_difference_paths": eol_only,
                   "other_difference_paths": mismatches, "all_bytes_identical": equal == len(files),
                   "comparison_target": "Git A blob bytes, not current working-tree documentation"}
        require(equal == len(files), "source_manifest_not_byte_equal_to_A", details)
        return details

    def original_inputs(self):
        data_hashes, data_bytes = verify_files_from_manifest(self.raw_dir, self.data_manifest["files"],
                                                           "expected_size_bytes", "expected_sha256")
        model_hashes, model_bytes = verify_files_from_manifest(self.model_dir, self.model_manifest["files"],
                                                             "size_bytes", "sha256")
        require(len(data_hashes) == 10 and len(model_hashes) == 5, "unexpected_original_input_count")
        source = self.summaries["source"]
        require(data_hashes == source["input_sha256"], "recorded_source_input_hashes_disagree")
        metadata = source["model"]
        require({item["path"]: item["sha256"] for item in metadata["files"]} == model_hashes,
                "recorded_model_hashes_disagree")
        require(metadata["model_id"] == self.model_manifest["model_id"] and metadata["revision"] == self.model_manifest["revision"],
                "model_identity_disagrees")
        require(metadata["device"] == "cpu" and metadata["dtype"] == "float32"
                and metadata["deterministic_algorithms"] is True and metadata["attention"] == ["eager"],
                "model_execution_protocol_disagrees")
        require(all(type(value) is int and value == 0 for value in metadata["pretrained_loading_info"].values())
                and set(metadata["pretrained_loading_info"]) == {"missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"},
                "pretrained_load_was_not_complete")
        require(source["source_revision"] == self.data_manifest["revision"] and source["source_type"] == "simulation",
                "source_type_or_revision_disagrees")
        for mode, summary in self.summaries.items():
            require(summary["config_sha256"] == sha(blob(self.commit, "configs/day3.json")), "config_hash_not_from_A")
            require(summary["input_unchanged_during_run"] is True and summary["is_model_training"] is False,
                    "input_stability_or_training_scope_disagrees")
        require(source["prompt_config_sha256"] == sha(blob(self.commit, "configs/day3_source_prompts.json")), "prompt_hash_not_from_A")
        return {"source_files": len(data_hashes), "source_bytes": data_bytes, "model_files": len(model_hashes),
                "model_bytes": model_bytes, "all_input_sha256_and_available_official_blob_ids_match": True}

    def saved_artifacts(self):
        counts = {}
        for mode, info in self.reference["outputs"].items():
            actual = artifact_hashes(self.outputs[mode])
            require(actual == info["artifacts_sha256"], "reference_artifact_hash_mismatch", {"mode": mode})
            require(info["public_frame_level_data"] is (mode == "synthetic"), "public_frame_level_boundary_wrong")
            for name, key in (("summary.json", "summary_path"), ("report.html", "report_path")):
                require((self.directory / info[key]).read_bytes() == (self.outputs[mode] / name).read_bytes(),
                        "public_summary_copy_differs_from_local_output")
            counts[mode] = len(actual)
        require(self.outputs["source"].is_relative_to(ROOT / "data/processed"), "source_output_not_ignored")
        require(counts == {"synthetic": 4, "source": 55}, "frozen_artifact_count_changed")
        forbidden = {".png", ".jpg", ".jpeg", ".mp4", ".parquet", ".safetensors", ".pth", ".pt"}
        require(not any(path.suffix.lower() in forbidden for path in self.directory.rglob("*") if path.is_file()),
                "source_media_or_weights_present_in_public_run")
        html = (self.directory / self.reference["outputs"]["source"]["report_path"]).read_text(encoding="utf-8").lower()
        require("<img" not in html and "data:image" not in html, "public_report_embeds_source_image")
        return {"artifact_counts": counts, "total_files": sum(counts.values()), "all_sha256_match": True,
                "source_media_and_masks_remain_in_ignored_storage": True}

    def synthetic_math(self):
        cases = read_jsonl(self.outputs["synthetic"] / "cases.jsonl")
        predictions = read_jsonl(self.outputs["synthetic"] / "predictions.jsonl")
        parents = parse_json(blob(self.commit, "data/samples/episodes.json"))
        by_parent = {row["episode_id"]: row for row in parents}
        by_case = {row["case_id"]: row for row in cases}
        by_prediction = {row["case_id"]: row for row in predictions}
        require(len(cases) == len(by_case) == len(predictions) == len(by_prediction) == 60
                and set(by_case) == set(by_prediction) and len(by_parent) == 6, "synthetic_identity_count_mismatch")
        require(self.summaries["synthetic"]["input_sha256"] == {"data/samples/episodes.json": sha(blob(self.commit, "data/samples/episodes.json"))},
                "synthetic_parent_hash_not_from_A")
        matrices = {split: {code: dict(tp=0, fp=0, fn=0, tn=0) for code in ("any_flag", *CODES)} for split in SPLITS}
        selected_counts, excluded_counts, parent_counts = Counter(), Counter(), Counter()
        for row in cases:
            identity, kind = row["case_id"], row["kind"]
            require(kind in LABELS and row["expected_flags"] == LABELS[kind], "synthetic_truth_differs_from_predeclared_edits")
            parent = by_parent[row["parent_id"]]
            require(parent["source_type"] == "synthetic" and row["split"] == parent["split"]
                    and row["group_id"] == parent["group_id"] and identity == row["parent_id"] + "/" + kind,
                    "synthetic_parent_or_split_changed")
            split = row["split"]
            require(split in SPLITS, "synthetic_unknown_split")
            parent_counts[row["parent_id"]] += 1
            selected_counts[split] += 1
            prediction = by_prediction[identity]
            verify_track_statistics(row["frames"], prediction, self.config["mask_quality"])
            # Independently inspect edited foreground positions, not a detector label.
            middle = row["frames"][1]
            first_mask, _ = binary_mask(middle["objects"][0]["mask"], 32, 24)
            occupied = {(i % 32, i // 32) for i, value in enumerate(first_mask) if value}
            rectangles = {"stationary": (4, 5, 4, 4), "gentle_motion": (5, 5, 4, 4),
                          "valid_recovery": (5, 5, 4, 4), "empty_middle": (0, 0, 0, 0),
                          "single_pixel": (6, 7, 1, 1), "large_area_burst": (0, 1, 12, 12),
                          "displaced_mask": (14, 5, 4, 4), "subthreshold_area_burst": (2, 3, 8, 8),
                          "identity_overlap": (22, 5, 4, 4), "unknown_time": (4, 5, 4, 4)}
            x, y, width, height = rectangles[kind]
            require(occupied == {(a, b) for a in range(x, x + width) for b in range(y, y + height)}, "synthetic_edit_not_present_in_actual_mask")
            if kind == "unknown_time":
                require(middle["timestamp"] is None, "unknown_time_edit_missing")
            actual = {flag for record in prediction["records"] for flag in record["flags"]}
            require(actual <= set(CODES), "synthetic_unregistered_prediction")
            if row["expected_flags"] is None:
                excluded_counts[split] += 1
                continue
            expected = set(row["expected_flags"])
            for code, values in matrices[split].items():
                truth = bool(expected) if code == "any_flag" else code in expected
                detected = bool(actual) if code == "any_flag" else code in actual
                values[("tp" if detected else "fn") if truth else ("fp" if detected else "tn")] += 1
        require(all(value == 10 for value in parent_counts.values()), "synthetic_parent_case_count_mismatch")
        for split in SPLITS:
            recorded = self.summaries["synthetic"]["benchmark"][split]
            require(selected_counts[split] == recorded["cases"] == 20
                    and excluded_counts[split] == recorded["excluded_unknown_truth"] == 2, "synthetic_unknown_denominator_mismatch")
            for code, values in matrices[split].items():
                saved = recorded["metrics"][code]
                require(all(saved[key] == values[key] for key in ("tp", "fp", "fn", "tn")), "synthetic_confusion_count_mismatch")
                predicted_positive, truth_positive = values["tp"] + values["fp"], values["tp"] + values["fn"]
                same_number(saved["precision"], values["tp"] / predicted_positive if predicted_positive else None, "synthetic_precision_mismatch")
                same_number(saved["recall"], values["tp"] / truth_positive if truth_positive else None, "synthetic_recall_mismatch")
            require(tuple(matrices[split]["any_flag"][key] for key in ("tp", "fp", "fn", "tn")) == (10, 0, 2, 6), "hand_calculated_any_flag_counts_disagree")
            require(tuple(matrices[split]["area_change"][key] for key in ("tp", "fp", "fn", "tn")) == (4, 0, 2, 12), "intentional_area_false_negatives_lost")
        return {"parents": 6, "cases": 60, "independently_checked_mask_records": 360,
                "excluded_unknown_truth": dict(excluded_counts), "confusion_counts": matrices,
                "truth_verified_against_actual_mask_edits": True,
                "scope": "Repeated analytic cases, not independent SAM2 accuracy or visual-generalization samples."}

    def source_geometry_and_pts(self):
        import av
        source = self.summaries["source"]
        require(source["model_inference_performed"] is True and source["sampled_frame_count"] == 39
                and source["object_mask_count"] == 78 and source["source_episode_count"] == 3, "source_counts_or_inference_claim_disagree")
        require(source["human_review_status"] == "pending" and source["source_mask_accuracy"] is None
                and source["source_anomaly_recall"] is None, "source_claims_unavailable_truth")
        reports = {row["episode_index"]: row for row in source["episodes"]}
        require(set(reports) == {0, 1, 2} and len(source["episodes"]) == 3, "source_episode_identity_mismatch")
        total_frames = total_masks = decoded_frames = prompt_count = prompt_respected = 0
        all_flags = Counter({code: 0 for code in CODES})
        for index in range(3):
            folder = self.outputs["source"] / f"episode-{index:06d}"
            frames = read_jsonl(folder / "masks.jsonl")
            maps = read_json(folder / "frame_map.json")
            report = read_json(folder / "quality.json")
            prompt_record = read_json(folder / "prompts.json")
            require([row["frame_index"] for row in frames] == EXPECTED_INDICES
                    and [row["frame_index"] for row in maps] == EXPECTED_INDICES, "source_sample_indices_disagree")
            require([row["sample_index"] for row in maps] == list(range(13)), "source_sample_sequence_disagrees")
            require(all(frame["width"] == 640 and frame["height"] == 480 for frame in frames), "source_dimensions_disagree")
            actual_maps = {}
            video = self.raw_dir / f"videos/chunk-000/observation.images.top/episode_{index:06d}.mp4"
            with av.open(str(video)) as container:
                require(len(container.streams.video) == 1, "source_video_stream_count_changed")
                count = 0
                for frame_index, rgb in enumerate(container.decode(video=0)):
                    count += 1
                    if frame_index in EXPECTED_INDICES:
                        base = rgb.time_base or container.streams.video[0].time_base
                        require(rgb.pts is not None and base is not None and (rgb.width, rgb.height) == (640, 480), "source_pts_or_dimensions_missing")
                        actual_maps[frame_index] = {"pts": rgb.pts, "time_base": Fraction(base),
                                                   "timestamp": float(rgb.pts * base),
                                                   "rgb_sha256": sha(rgb.to_ndarray(format="rgb24").tobytes())}
                require(count == 500, "source_original_video_frame_count_changed")
                decoded_frames += count
            require(set(actual_maps) == set(EXPECTED_INDICES), "source_selected_video_frames_missing")
            for saved, frame in zip(maps, frames):
                actual = actual_maps[saved["frame_index"]]
                require(saved["pts"] == actual["pts"] and Fraction(saved["time_base"]) == actual["time_base"]
                        and saved["rgb_sha256"] == actual["rgb_sha256"], "actual_video_pts_or_rgb_hash_mismatch")
                same_number(saved["timestamp"], actual["timestamp"], "frame_map_timestamp_mismatch")
                same_number(frame["timestamp"], actual["timestamp"], "mask_timestamp_not_actual_pts")
            require(all(right["timestamp"] > left["timestamp"] for left, right in zip(frames, frames[1:])), "source_pts_not_strictly_increasing")
            computed = verify_track_statistics(frames, report, self.config["mask_quality"])
            published = reports[index]
            require(all(published[key] == value for key, value in report["summary"].items()), "published_episode_summary_mismatch")
            group = f"aloha-{index:06d}"
            bucket = int(hashlib.sha256(f"20261206:{group}".encode()).hexdigest(), 16) % 10
            split = "development" if bucket < 6 else "validation" if bucket < 8 else "test"
            require(published["group_id"] == group and published["split"] == split, "source_original_group_split_changed")
            expected_prompt = self.prompts["episodes"][index]
            require(prompt_record["human_review_status"] == "pending"
                    and prompt_record["provenance"] == self.prompts["prompt_source"]
                    and all(prompt_record[key] == value for key, value in expected_prompt.items()), "saved_prompt_provenance_mismatch")
            first = {obj["object_id"]: binary_mask(obj["mask"], 640, 480)[0] for obj in frames[0]["objects"]}
            checks = []
            for prompt in expected_prompt["prompts"]:
                for point, label in zip(prompt["points"], prompt["labels"]):
                    checks.append(bool(first[prompt["object_id"]][int(point[1]) * 640 + int(point[0])]) == bool(label))
            require(published["initial_prompt_points"] == len(checks)
                    and published["initial_prompt_points_respected"] == sum(checks), "initial_prompt_consistency_count_mismatch")
            prompt_count += len(checks)
            prompt_respected += sum(checks)
            total_frames += computed["frames"]
            total_masks += computed["mask_records"]
            all_flags.update(computed["flags_count"])
        require(total_frames == 39 and total_masks == 78 and dict(all_flags) == source["mask_qc_flags"], "aggregate_source_mask_statistics_mismatch")
        review = read_json(self.outputs["source"] / "review.template.json")
        require(review["status"] == "pending" and len(review["entries"]) == 9
                and all(row["decision"] is None and row["reviewer"] is None and row["notes"] is None for row in review["entries"]),
                "pending_review_misrepresented_as_completed")
        return {"original_video_frames_decoded_again": decoded_frames, "selected_pts_and_rgb_hashes_verified": total_frames,
                "independently_decoded_mask_records": total_masks, "flags_count": dict(all_flags),
                "initial_prompt_points": prompt_count, "initial_prompt_points_respected": prompt_respected,
                "human_review_status": "pending", "segmentation_accuracy": None, "source_anomaly_recall": None,
                "decoder": "PyAV " + av.__version__, "geometry": "Manual flat-byte RLE/pixel arithmetic; no project detector imported"}

    def day2_regression(self):
        baseline = parse_json(blob(self.commit, DAY2_RUN))
        counts = {}
        for mode in ("synthetic", "source"):
            step = next(row for row in self.reference["steps"] if row["name"] == "legacy_" + mode)
            output = local_path(option(step["command"], "--output"), self.execution_root / "data/processed")
            actual = artifact_hashes(output)
            require(actual == baseline["outputs"][mode]["artifacts_sha256"], "day2_regression_bytes_differ", {"mode": mode})
            recorded = self.reference["legacy_regression"][mode]
            require(recorded["all_bytes_identical"] is True and recorded["artifacts_compared"] == len(actual), "day2_regression_record_disagrees")
            if self.formal_in_clone:
                copied = ROOT / output.relative_to(self.execution_root)
                require(artifact_hashes(copied) == actual, "copied_day2_regression_artifacts_differ")
            counts[mode] = len(actual)
        require(counts == {"synthetic": 82, "source": 6}, "day2_regression_count_changed")
        return {"baseline_code_commit": baseline["code_commit"], "artifact_counts": counts,
                "total_files": sum(counts.values()), "all_bytes_identical": True}

    def clone_reproduction(self):
        record, directory = self.clone, self.clone_record_path.parent
        require(record.get("status") == "completed" and record.get("exit_code") == 0
                and record.get("code_commit") == self.commit,
                "clone_not_successful_same_reference")
        require(all(record.get(key) is True for key in ("fresh_environment", "fresh_data", "fresh_model")),
                "clone_freshness_or_cleanliness_not_recorded")
        if self.formal_in_clone:
            require(record.get("clone_working_tree_clean_before_formal_run") is True
                    and record.get("source_unchanged_after_formal_run") is True,
                    "formal_clone_source_cleanliness_not_recorded")
            expected_steps = ["clone", "checkout", "venv", "environment", "data", "model", "formal_run"]
            test_log = self.directory / "tests.stderr.txt"
        else:
            require(record.get("reference_run") == self.reference["run_id"] and record.get("clone_working_tree_clean") is True,
                    "legacy_clone_reference_or_cleanliness_disagrees")
            expected_steps = ["clone", "checkout", "venv", "environment", "data", "model", "tests", "synthetic", "source", "scaffold"]
            test_log = directory / "tests.stderr.txt"
        logs = check_step_times(record, directory,
                                expected_steps, clone=True)
        verified_tests(test_log, 123)
        if "tests_run" in record:
            require(record["tests_run"] == 123, "clone_test_record_disagrees")
        clone = self.clone_repository
        require(git_bytes("rev-parse", "HEAD", repository=clone).decode().strip() == self.commit, "clone_actual_head_differs")
        if self.formal_in_clone:
            require(not git_bytes("status", "--porcelain=v1", "--untracked-files=no", repository=clone).strip(), "clone_tracked_source_changed")
            untracked = [name.decode("utf-8") for name in git_bytes("ls-files", "--others", "--exclude-standard", "-z", repository=clone).split(b"\0") if name]
            require(all(name.startswith("reports/runs/" + self.reference["run_id"] + "/") for name in untracked),
                    "clone_untracked_files_are_not_only_formal_evidence")
            original_formal = clone / "reports/runs" / self.reference["run_id"]
            require(artifact_hashes(original_formal) == artifact_hashes(self.directory), "copied_formal_run_logs_or_artifacts_differ")
        else:
            require(not git_bytes("status", "--porcelain=v1", "--untracked-files=all", repository=clone).strip(), "clone_actual_worktree_not_clean")
        source_names = read_json(self.directory / "source_manifest.json")
        require(all(digest_file(clone / name) == expected for name, expected in source_names.items()), "clone_source_bytes_differ_from_reference")
        env = read_json(directory / "environment/run.json")
        require(env["status"] == "completed" and env["exit_code"] == 0 and env["tls_verification"] is True,
                "clone_environment_not_successful")
        require(env["lock_sha256"] == sha(blob(self.commit, "requirements/day3.lock.txt"))
                and env["script_sha256"] == sha(blob(self.commit, "scripts/setup_day3.py")), "clone_environment_identity_mismatch")
        require({name.lower().replace("_", "-") for name in env["versions_before"]} <= {"pip", "setuptools", "wheel"},
                "clone_environment_was_prepopulated")
        require([step["name"] for step in env["steps"]] == ["install", "pip_check", "import_smoke"]
                and all(step["exit_code"] == 0 for step in env["steps"]), "clone_install_steps_incomplete")
        require("--require-hashes" in env["steps"][0]["command"] and "--only-binary=:all:" in env["steps"][0]["command"],
                "clone_install_not_hash_checked_wheels")
        versions = {name.lower().replace("_", "-"): value for name, value in env["versions_after"].items()}
        expected_versions = {name.lower().replace("_", "-"): value for name, value in self.reference["environment"]["packages"].items()}
        require(all(versions.get(name) == version for name, version in expected_versions.items() if name not in {"pip", "setuptools", "wheel"}),
                "clone_installed_runtime_versions_disagree")
        for step in env["steps"]:
            require((directory / "environment" / step["stdout"]).is_file()
                    and (directory / "environment" / step["stderr"]).is_file(), "clone_install_raw_log_missing")
        downloads = read_json(directory / "data.stdout.txt")
        require(downloads["status"] == "verified" and downloads["revision"] == self.data_manifest["revision"]
                and downloads["tls_certificate_verification"] is True and downloads["tls_hostname_verification"] is True,
                "clone_source_download_not_verified")
        require(len(downloads["files"]) == 10 and all(row["action"] == "downloaded" for row in downloads["files"]),
                "clone_source_files_were_reused")
        clone_data, _ = verify_files_from_manifest(clone / "data/raw/aloha-v21", self.data_manifest["files"], "expected_size_bytes", "expected_sha256")
        require(clone_data == self.summaries["source"]["input_sha256"]
                and {row["path"]: row["sha256"] for row in downloads["files"]} == clone_data, "clone_actual_source_hash_mismatch")
        downloaded_model = read_json(directory / "model/run.json")
        require(downloaded_model["status"] == "completed" and downloaded_model["exit_code"] == 0
                and downloaded_model["revision"] == self.model_manifest["revision"]
                and downloaded_model["tls_certificate_verification"] is True and downloaded_model["tls_hostname_verification"] is True,
                "clone_model_download_not_verified")
        require(len(downloaded_model["files"]) == 5 and all(row["action"] == "downloaded_verified" for row in downloaded_model["files"]),
                "clone_model_files_were_reused")
        require(downloaded_model["script_sha256"] == sha(blob(self.commit, "scripts/fetch_model.py"))
                and downloaded_model["manifest_sha256"] == sha(blob(self.commit, "data/manifests/sam2_model.json")), "clone_model_download_provenance_mismatch")
        clone_model, _ = verify_files_from_manifest(clone / "checkpoints/sam2-tiny", self.model_manifest["files"], "size_bytes", "sha256")
        require({row["path"]: row["sha256"] for row in downloaded_model["files"]} == clone_model, "clone_actual_model_hash_mismatch")
        counts = {}
        development = None
        if self.formal_in_clone:
            development_path = local_path(ROOT / "reports/runs" / record["reference_run"] / "run.json", ROOT / "reports/runs")
            development = read_json(development_path)
            require(development["status"] == "completed" and development["exit_code"] == 0
                    and development["working_tree_clean"] is False and development["source_unchanged_during_run"] is True,
                    "comparison_run_is_not_completed_unchanged_development_evidence")
            development_manifest = read_json(development_path.parent / "source_manifest.json")
            fixed_inputs = {"configs/day2.json", "configs/day3.json", "configs/day3_source_prompts.json",
                            "data/samples/episodes.json", "data/manifests/aloha_source.json", "data/manifests/sam2_model.json",
                            "requirements/day2.lock.txt", "requirements/day3.lock.txt",
                            "scripts/run_segmentation.py", "scripts/run_pipeline.py", "scripts/record_day3.py",
                            "scripts/setup_day3.py", "scripts/fetch_dataset.py", "scripts/fetch_model.py"}
            substantive = [name for name in source_names
                           if (name.startswith(("src/", "tests/")) and name.endswith(".py")) or name in fixed_inputs]
            require(substantive and all(development_manifest.get(name) == source_names[name] for name in substantive),
                    "inference_quality_input_or_dependency_bytes_changed_between_development_and_formal")
            snapshot = local_path(development_path.parent / development["source_snapshot_path"], development_path.parent)
            require(all(digest_file(snapshot / name) == development_manifest[name] for name in substantive),
                    "development_snapshot_does_not_match_declared_substantive_source")
        for mode in ("synthetic", "source"):
            if self.formal_in_clone:
                output = local_path(clone / self.reference["outputs"][mode]["path"], clone)
            else:
                step = next(row for row in record["steps"] if row["name"] == mode)
                output = local_path(option(step["command"], "--output"), clone / "data/processed")
            actual = artifact_hashes(output)
            require(actual == self.reference["outputs"][mode]["artifacts_sha256"], "clone_rebuilt_artifact_hash_mismatch", {"mode": mode})
            require(actual == artifact_hashes(self.outputs[mode]), "copied_formal_mode_artifacts_differ")
            if development is not None:
                old_info = development["outputs"][mode]
                old_actual = artifact_hashes(local_path(old_info["path"]))
                require(old_actual == old_info["artifacts_sha256"] and old_actual == actual,
                        "clean_formal_and_dirty_development_outputs_differ", {"mode": mode})
            saved = record["matches"][mode]
            require(saved["all_bytes_identical"] is True and saved["mismatches"] == []
                    and saved["artifacts_sha256"] == actual and saved["artifacts_compared"] == len(actual), "clone_comparison_record_disagrees")
            counts[mode] = len(actual)
        require(sum(counts.values()) == 59, "clone_artifact_count_changed")
        return {"steps": len(record["steps"]), "actual_tests_passed": 123, "source_files_verified": len(source_names),
                "fresh_data_downloaded_files": 10, "fresh_model_downloaded_files": 5,
                "environment_started_with_bootstrap_packages_only": True, "hash_checked_wheel_install": True,
                "artifact_counts": counts, "all_59_artifacts_byte_identical": True,
                "formal_execution_inside_fresh_clone": self.formal_in_clone,
                "clone_actual_head_and_unchanged_source_verified": True,
                "clean_before_formal_run_with_only_new_evidence_afterwards": self.formal_in_clone,
                "comparison_to_dirty_development_is_artifact_reproducibility_only": development is not None,
                "raw_log_sha256": logs}

    def finish(self):
        passed = all(row["passed"] for row in self.result["checks"])
        self.result.update(status="completed" if passed else "failed", exit_code=0 if passed else 1,
                           finished_at=now(), elapsed_seconds=time.perf_counter() - self.started_clock)
        # The audit must not silently attest to reference records changed midway.
        stable = (digest_file(self.reference_path) == self.result["reference_run_sha256"]
                  and digest_file(self.clone_record_path) == self.result["clone_run_sha256"]
                  and digest_file(SCRIPT) == self.result["audit_script_sha256"])
        self.result["audit_inputs_unchanged_during_execution"] = stable
        if not stable:
            self.result.update(status="failed", exit_code=1)
        return self.result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-run", required=True, type=Path)
    parser.add_argument("--clone-run", required=True, type=Path)
    args = parser.parse_args()
    for name in ("audit_result.json", "stdout.txt", "stderr.txt"):
        if (DESTINATION / name).exists():
            parser.error("audit evidence already exists; preserve it before authorizing a new attempt")
    began, clock = now(), time.perf_counter()
    with (DESTINATION / "stdout.txt").open("x", encoding="utf-8", newline="\n") as stdout, \
            (DESTINATION / "stderr.txt").open("x", encoding="utf-8", newline="\n") as stderr:
        try:
            auditor = Auditor(args.reference_run, args.clone_run, stdout, stderr)
            auditor.result["started_at"] = began
            auditor.started_clock = clock
            for name, method in (("reference_execution", auditor.reference_execution),
                                 ("source_manifest_vs_git_A_bytes", auditor.source_git_bytes),
                                 ("original_source_and_model_files", auditor.original_inputs),
                                 ("saved_artifact_hashes_and_public_boundary", auditor.saved_artifacts),
                                 ("independent_synthetic_confusion_and_mask_math", auditor.synthetic_math),
                                 ("source_pts_masks_and_prompt_consistency", auditor.source_geometry_and_pts),
                                 ("day2_88_file_regression", auditor.day2_regression),
                                 ("fresh_clone_59_file_reproduction", auditor.clone_reproduction)):
                auditor.section(name, method)
            result = auditor.finish()
        except Exception as exc:
            result = {"schema_version": 1, "is_template": False, "status": "failed", "exit_code": 1,
                      "started_at": began, "finished_at": now(), "elapsed_seconds": time.perf_counter() - clock,
                      "audit_script_sha256": digest_file(SCRIPT), "error_type": type(exc).__name__,
                      "error_code": exc.code if isinstance(exc, AuditFailure) else "audit_initialization_failed"}
            print(json.dumps({"error_type": result["error_type"], "error_code": result["error_code"]}), file=stderr, flush=True)
        line = json.dumps({"status": result["status"], "exit_code": result["exit_code"],
                           "result": relative(DESTINATION / "audit_result.json")})
        print(line, file=stdout, flush=True)
        print(line, flush=True)
    result["stdout_sha256"] = digest_file(DESTINATION / "stdout.txt")
    result["stderr_sha256"] = digest_file(DESTINATION / "stderr.txt")
    with (DESTINATION / "audit_result.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    return result["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
