"""Independent read-only audit of a completed clean Day 5 run.

No project implementation, model inference, geometry generator, quality helper,
or tests are called. Only standard-library Git/file access, NumPy arithmetic,
PyAV decoding and Pillow reading are used. Original source RGB, arrays and masks
are read locally; the audit publishes only hashes, counts and aggregate checks.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import re
import subprocess
import sys
import time

import av
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
DATA_REVISION = "a7de9cf6a59d1ad641d4c8e17e4f586abfe70580"
DEPTH_REVISION = "5426e4f0f36572d16453bbda7a8389317b1bef99"
SAM_REVISION = "de431c4043854a71d8101e17995dfe596bf101a5"
FRAME_INDICES = [0, 120, 240, 360, 480]
RELATIVE_UNIT = "relative_model_output_not_meters"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def stamp():
    return datetime.now(timezone.utc).isoformat()


def strict_json(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, "duplicate JSON key")
            result[key] = value
        return result
    def bad(_):
        raise ValueError("nonfinite JSON literal")
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=bad)


def read_json(path):
    return strict_json(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                          encoding="utf-8", newline="\n")


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def safe_relative(base, name):
    require(type(name) is str and name and not Path(name).is_absolute(), "invalid relative evidence path")
    resolved = (Path(base) / name).resolve()
    require(resolved.is_relative_to(Path(base).resolve()) and resolved != Path(base).resolve(), "evidence path escapes its root")
    return resolved


def files(directory):
    root = Path(directory)
    require(root.is_dir(), "expected artifact directory is missing")
    result = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            require(path.resolve().is_relative_to(root.resolve()), "artifact symlink escapes root")
            result[path.relative_to(root).as_posix()] = sha(path)
    return result


def git_bytes(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, stderr=subprocess.PIPE)


def equal(actual, expected, label):
    """Strict structure; only finite scalar arithmetic receives 1e-12 tolerance."""
    if type(expected) is dict:
        require(type(actual) is dict and set(actual) == set(expected), label + ": fields differ")
        for key in expected:
            equal(actual[key], expected[key], label + ":" + key)
    elif type(expected) is list:
        require(type(actual) is list and len(actual) == len(expected), label + ": list shape differs")
        for a, e in zip(actual, expected):
            equal(a, e, label)
    elif type(expected) is float:
        require(type(actual) in (int, float) and math.isfinite(actual)
                and math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12), label + ": numeric value differs")
    else:
        require(type(actual) is type(expected) and actual == expected, label + ": value differs")


def hashes_against_manifest(directory, manifest):
    actual, byte_count = {}, 0
    for entry in manifest["files"]:
        path = safe_relative(directory, entry["path"])
        size = entry.get("size_bytes", entry.get("expected_size_bytes"))
        require(path.stat().st_size == size, "pinned input size differs: " + entry["path"])
        content_sha = hashlib.sha256()
        blob_sha = hashlib.sha1(f"blob {size}\0".encode("ascii"))
        with path.open("rb") as stream:
            while block := stream.read(1024 * 1024):
                content_sha.update(block)
                blob_sha.update(block)
        expected_sha = entry.get("sha256", entry.get("expected_sha256"))
        expected_blob = entry.get("git_blob_sha1")
        require(expected_sha or expected_blob, "pinned input lacks an official digest")
        if expected_sha:
            require(content_sha.hexdigest() == expected_sha, "pinned SHA256 differs: " + entry["path"])
        if expected_blob:
            require(blob_sha.hexdigest() == expected_blob, "pinned Git blob SHA1 differs: " + entry["path"])
        actual[entry["path"]] = content_sha.hexdigest()
        byte_count += size
    return actual, byte_count


def independent_statistics(values):
    """Quantiles from sorted ranks, without calling depth_quality or np.quantile."""
    flat = np.asarray(values, dtype=np.float64).reshape(-1)
    require(np.isfinite(flat).all(), "statistics input contains nonfinite values")
    ordered = np.sort(flat)
    count = len(ordered)
    def quantile(q):
        if not count:
            return None
        position = (count - 1) * q
        lower, upper = math.floor(position), math.ceil(position)
        fraction = position - lower
        return float((1 - fraction) * ordered[lower] + fraction * ordered[upper])
    return {"pixels": count, "negative_pixels": int(np.count_nonzero(flat < 0)),
            "zero_pixels": int(np.count_nonzero(flat == 0)),
            "min": float(ordered[0]) if count else None,
            "max": float(ordered[-1]) if count else None,
            "median": quantile(.5), "q25": quantile(.25), "q75": quantile(.75),
            "units": RELATIVE_UNIT}


def independent_edge_map(values, threshold):
    values = np.asarray(values, dtype=np.float64)
    # Padding each finite difference on its trailing edge encodes the specified
    # left/top anchor independently of the implementation's in-place OR updates.
    horizontal = np.pad(np.abs(np.diff(values, axis=1)), ((0, 0), (0, 1)))
    vertical = np.pad(np.abs(np.diff(values, axis=0)), ((0, 1), (0, 0)))
    return np.maximum(horizontal, vertical) >= threshold


def neighbour_hits(query, reference, radius):
    """Count query edges with any reference edge in a Chebyshev neighbourhood.

    Shifted overlapping slices, no np.pad dilation and no project helper.
    """
    height, width = query.shape
    hits = np.zeros(query.shape, dtype=np.bool_)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            y0, y1 = max(0, -dy), min(height, height - dy)
            x0, x1 = max(0, -dx), min(width, width - dx)
            hits[y0:y1, x0:x1] |= query[y0:y1, x0:x1] & reference[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
    return int(np.count_nonzero(hits))


def independent_edges(rgb, depth, parameters):
    raw = depth.astype(np.float64)
    # Source npy is float32, so this direct float64 range subtraction cannot
    # overflow. It is deliberately independent of production's scaled formula.
    low, high = float(raw.min()), float(raw.max())
    normalized = (raw - low) / (high - low) if high != low else np.zeros_like(raw)
    gray = rgb.astype(np.float64).sum(axis=2) / 765.
    redges = independent_edge_map(gray, parameters["rgb_edge_threshold"])
    dedges = independent_edge_map(normalized, parameters["depth_edge_threshold"])
    radius = parameters["edge_tolerance_pixels"]
    nr, nd = int(redges.sum()), int(dedges.sum())
    matched_d = neighbour_hits(dedges, redges, radius)
    matched_r = neighbour_hits(redges, dedges, radius)
    return {"rgb_edge_pixels": nr, "depth_edge_pixels": nd,
            "depth_edges_near_rgb": matched_d, "rgb_edges_near_depth": matched_r,
            "depth_to_rgb_fraction": matched_d / nd if nd else None,
            "rgb_to_depth_fraction": matched_r / nr if nr else None,
            "tolerance_pixels": radius}


def decode_rle(rle):
    require(set(rle) == {"size", "counts"} and rle["size"] == [480, 640], "source mask RLE dimensions differ")
    counts = rle["counts"]
    require(type(counts) is list and all(type(n) is int and n >= 0 for n in counts)
            and sum(counts) == 480 * 640 and len(counts) <= 480 * 640 + 1, "invalid bounded source RLE")
    # Alternating run labels expand directly to row-major booleans.
    labels = np.arange(len(counts), dtype=np.int64) % 2 == 1
    return np.repeat(labels, counts).reshape(480, 640)


def decoded_episode(video):
    selected, count = {}, 0
    with av.open(str(video)) as container:
        require(len(container.streams.video) == 1, "source video stream count differs")
        stream = container.streams.video[0]
        for index, frame in enumerate(container.decode(video=0)):
            count += 1
            if index not in FRAME_INDICES:
                continue
            require((frame.width, frame.height) == (640, 480), "source decoded dimensions differ")
            base = frame.time_base or stream.time_base
            require(frame.pts is not None and base is not None, "source frame has no actual PTS")
            rgb = frame.to_ndarray(format="rgb24")
            selected[index] = (rgb, {"sample_index": FRAME_INDICES.index(index), "frame_index": index,
                "timestamp": float(frame.pts * base), "pts": frame.pts, "time_base": str(base),
                "rgb_sha256": hashlib.sha256(rgb.tobytes(order="C")).hexdigest(), "width": 640, "height": 480})
    require(count == 500 and sorted(selected) == FRAME_INDICES, "source episode length/sampling differs")
    return selected, count


def synthetic_oracles(directory, summary):
    benchmark = read_json(directory / "geometry_benchmark.json")
    require(summary["geometry_benchmark"] == benchmark, "synthetic summary/benchmark differ")
    plane = [[float(x), float(y), 2.] for y in (-1, 0, 1) for x in (-1, 0, 1)]
    uv = [[float(x), float(y)] for y in range(3) for x in range(3)]
    camera = {"camera_model": "pinhole", "width": 3, "height": 3,
        "K": [[2, 0, 1], [0, 2, 1], [0, 0, 1]], "distortion_model": "none",
        "pixel_convention": "integer_center", "coordinate_frame": "optical_x_right_y_down_z_forward"}
    equal(benchmark["calibration"], camera, "synthetic camera")
    equal(benchmark["depth_input"], {"kind": "metric_depth", "unit": "m", "values": [[2.] * 3 for _ in range(3)]}, "analytic Z")
    equal(benchmark["point_cloud"]["points_xyz_m"], plane, "analytic plane")
    stats = benchmark["point_cloud"]["stats"]
    for key in ("total_pixels", "selected_pixels", "valid_depth_pixels", "point_count"):
        require(stats[key] == 9, "analytic plane pixel count differs")
    equal(stats["centroid_xyz_m"], [0., 0., 2.], "analytic centroid")
    metrics = {"count": 3, "mae_m": 4 / 3, "rmse_m": math.sqrt(2), "absrel": 7 / 12,
               "coverage_of_valid_ground_truth": .75}
    equal({key: benchmark["depth_metrics"][key] for key in metrics}, metrics, "hand depth errors")
    invalid = {"point_count": 2, "invalid_counts": {"zero": 4, "nan": 1, "positive_infinity": 1, "negative_infinity": 1}}
    expected_checks = {"known_z2_plane": plane, "projection_roundtrip": uv,
        "invalid_depth_excluded": invalid,
        "empty_cloud": {"point_count": 0, "centroid_xyz_m": None, "depth_mean_m": None},
        "no_ground_truth": [None, None, None], "independent_hand_error_oracle": metrics,
        "relative_depth_rejected": True, "millimetres_not_silently_converted": True,
        "missing_calibration_rejected": True}
    require(len(benchmark["checks"]) == 9 and {c["name"] for c in benchmark["checks"]} == set(expected_checks), "synthetic check names differ")
    for check in benchmark["checks"]:
        equal(check["expected"], expected_checks[check["name"]], "independent declared oracle")
        equal(check["observed"], expected_checks[check["name"]], "independent observed oracle")
        require(check["passed"] is True, "synthetic reported check failed")
    require(benchmark["all_passed"] is True and summary["all_synthetic_checks_passed"] is True
            and summary["model_inference_performed"] is False, "synthetic execution claims differ")
    lines = (directory / "synthetic-plane.ply").read_text(encoding="ascii").splitlines()
    start = lines.index("end_header") + 1
    equal([[float(v) for v in line.split()] for line in lines[start:]], plane, "PLY analytic plane")
    require("element vertex 9" in lines, "PLY vertex header differs")
    edges = read_json(directory / "edge_benchmark.json")
    require(len(edges) == 5, "edge benchmark count differs")
    expected = [("aligned", 3, 0, 1.), ("shifted", 4, 0, 0.),
                ("shifted_with_tolerance", 4, 1, 1.), ("disjoint", 6, 1, 0.)]
    for entry, (name, column, tolerance, ratio) in zip(edges[:4], expected):
        rgb = np.zeros((4, 8, 3), dtype=np.uint8)
        rgb[:, column:] = 255
        values = np.zeros((4, 8), dtype=np.float32)
        values[:, 3:] = 2
        computed = independent_edges(rgb, values, {"rgb_edge_threshold": .08, "depth_edge_threshold": .08,
                                                  "edge_tolerance_pixels": tolerance})
        require(computed["depth_to_rgb_fraction"] == ratio, "independent edge oracle itself failed")
        require(entry["case"] == name and entry["expected"] == ratio and entry["observed"] == ratio
                and entry["passed"] is True, "serialized edge benchmark differs")
        equal({k: entry["diagnostics"][k] for k in computed}, computed, "synthetic edge diagnostics")
    flat = edges[-1]
    require(flat["case"] == "flat_unknown" and flat["expected"] is None and flat["observed"] is None
            and flat["passed"] is True, "flat edge result is not null")
    return {"geometry_checks": 9, "edge_cases": 5, "plane_pixels": 9, "plane_points": 9,
            "hand_metric_valid_pixels": 3, "oracle_scope": "serialized analytic expectations; no target functions rerun"}


def audit(run_path, record, progress):
    run = read_json(run_path)
    run_dir = run_path.parent
    code = run["code_commit"]
    require(re.fullmatch("[0-9a-f]{40}", code) is not None, "formal code SHA is invalid")
    require(run.get("status") == "completed" and run.get("exit_code") == 0
            and run.get("working_tree_clean") is True and run.get("source_unchanged_during_run") is True,
            "a completed clean unchanged-source formal run is required")
    require(set(run["outputs"]) == {"synthetic", "source"}, "both formal modes are required")
    record.update(code_commit=code, formal_run_id=run["run_id"], formal_run_sha256=sha(run_path))
    manifest = read_json(run_dir / "source_manifest.json")
    tracked = git_bytes("ls-tree", "-r", "--name-only", "-z", code).decode("utf-8").split("\0")
    expected_paths = {name for name in tracked if name and not name.startswith("reports/")}
    require(set(manifest) == expected_paths, "formal source manifest does not cover all non-report Git A files")
    def blob(path):
        return git_bytes("show", code + ":" + path)
    for name, digest in manifest.items():
        require(hashlib.sha256(blob(name)).hexdigest() == digest, "Git A source bytes differ: " + name)
    references = run["reference_files_sha256"]
    for name, digest in references.items():
        require(hashlib.sha256(blob(name)).hexdigest() == digest and sha(ROOT / name) == digest,
                "historical reference differs from Git A or local bytes")
    progress("git_source_and_references", {"source_files": len(manifest), "historical_references": len(references)})

    expected_steps = ["tests", "legacy_synthetic", "legacy_source", "legacy_mask_synthetic",
                      "review_synthetic", "depth_synthetic", "review_source", "depth_source", "scaffold"]
    require([s["name"] for s in run["steps"]] == expected_steps, "formal step ordering differs")
    logs = {}
    for step in run["steps"]:
        require(step["exit_code"] == 0 and step["passed"] is True, "formal step did not actually pass")
        for field in ("stdout_path", "stderr_path"):
            path = safe_relative(run_dir, step[field])
            logs[step[field]] = {"sha256": sha(path), "size_bytes": path.stat().st_size}
    tests = run["steps"][0]
    test_stderr = safe_relative(run_dir, tests["stderr_path"]).read_text(encoding="utf-8")
    matches = re.findall(r"Ran (\d+) tests? in [0-9.]+s", test_stderr)
    require(len(matches) == 1 and int(matches[0]) == tests["tests_run"] and tests["tests_run"] > 0
            and re.search(r"^OK\s*$", test_stderr, re.MULTILINE) is not None,
            "unittest raw summary differs from declared count/success")
    named_tests = re.findall(r"^test_[^\r\n]* \.\.\.", test_stderr, re.MULTILINE)
    require(len(named_tests) == tests["tests_run"], "raw named test count differs")
    for regression in run["legacy_regression"].values():
        require(regression["all_bytes_identical"] is True, "a declared legacy regression failed")
    record["raw_logs"] = logs
    progress("raw_exit_and_tests", {"steps": len(run["steps"]), "tests": tests["tests_run"], "raw_log_files": len(logs)})

    outputs, summaries = {}, {}
    for mode, info in run["outputs"].items():
        directory = safe_relative(ROOT, info["path"])
        hashes = files(directory)
        require(hashes == info["artifacts_sha256"], "formal artifact byte hashes differ: " + mode)
        outputs[mode], summaries[mode] = directory, read_json(directory / "summary.json")
        require(read_json(run_dir / info["summary_path"]) == summaries[mode], "public summary differs")
        require(sha(run_dir / info["report_path"]) == hashes["report.html"], "public report bytes differ")
        require(info["public_frame_level_data"] is (mode == "synthetic"), "public boundary flag differs")
        step = next(s for s in run["steps"] if s["name"] == "depth_" + mode)
        require(read_json(run_dir / step["stdout_path"]) == summaries[mode], "raw depth stdout differs from output summary")
    progress("artifact_hashes_and_public_copies", {mode: len(run["outputs"][mode]["artifacts_sha256"]) for mode in outputs})

    config = strict_json(blob("configs/day5.json"))
    source_summary = summaries["source"]
    require(source_summary["config_sha256"] == hashlib.sha256(blob("configs/day5.json")).hexdigest(), "config identity differs")
    require(config["episode_indices"] == list(range(10)) and config["frame_indices"] == FRAME_INDICES, "sampling protocol differs")
    for file, revision, directory in (
            ("aloha_source.json", DATA_REVISION, "data/raw/aloha-v21"),
            ("aloha_day4_source.json", DATA_REVISION, "data/raw/aloha-v21-day4"),
            ("sam2_model.json", SAM_REVISION, "checkpoints/sam2-tiny"),
            ("depth_model.json", DEPTH_REVISION, "checkpoints/depth-anything-v2-small")):
        pin = strict_json(blob("data/manifests/" + file))
        require(pin["revision"] == revision, "approved pinned revision differs")
        actual, size = hashes_against_manifest(ROOT / directory, pin)
        if file == "aloha_day4_source.json":
            require(actual == source_summary["input_sha256"], "source summary hashes differ from actual dataset")
        if file == "depth_model.json":
            require(actual == {e["path"]: e["sha256"] for e in source_summary["model"]["files"]}, "depth metadata hashes differ")
        progress("pinned_" + file.replace(".json", ""), {"files": len(actual), "bytes": size, "revision": revision})

    review = ROOT / "data/processed" / run["run_id"] / "day4-source"
    review_hashes = files(review)
    historical = read_json(ROOT / "reports/runs/20261207T172216669256+0800-day4/run.json")
    require(review_hashes == historical["outputs"]["source"]["artifacts_sha256"]
            and review_hashes == source_summary["review_artifacts_sha256"], "reused Day4 candidates differ from fixed reference")
    require(source_summary["review_reference_sha256"] == sha(ROOT / "reports/runs/20261207T172216669256+0800-day4/run.json"), "review reference hash differs")
    review_summary = read_json(review / "summary.json")
    sam_pin = strict_json(blob("data/manifests/sam2_model.json"))
    require({e["path"]: e["sha256"] for e in review_summary["model"]["files"]}
            == {e["path"]: e["sha256"] for e in sam_pin["files"]}, "SAM metadata differs from Git A manifest")
    progress("frozen_sam_candidate_binding", {"day4_artifacts": len(review_hashes), "sampled_frames": 50, "objects": 100})

    frames = read_json(outputs["source"] / "frame_records.json")
    require(len(frames) == 50, "expected exactly 50 frame records")
    pairs = [(f["episode_id"], f["frame_index"]) for f in frames]
    expected_pairs = [(f"aloha-{e:06d}", f) for e in range(10) for f in FRAME_INDICES]
    require(pairs == expected_pairs, "frame record identities/order differ")
    pixel_totals, edge_totals, splits = Counter(), Counter(), Counter()
    total_decoded, object_count, files_checked = 0, 0, set()
    for episode in range(10):
        identity = f"aloha-{episode:06d}"
        split_number = int.from_bytes(hashlib.sha256(f"20261206:{identity}".encode()).digest(), "big") % 10
        split = "development" if split_number < 6 else "validation" if split_number < 8 else "test"
        splits[split] += 1
        decoded, count = decoded_episode(ROOT / "data/raw/aloha-v21-day4/videos/chunk-000/observation.images.top" / f"episode_{episode:06d}.mp4")
        total_decoded += count
        review_episode = review / f"episode-{episode:06d}"
        maps = read_json(review_episode / "frame_map.json")
        masks = [strict_json(line) for line in (review_episode / "masks.jsonl").read_text(encoding="utf-8").splitlines()]
        require(len(maps) == len(masks) == 5, "Day4 frame/mask list length differs")
        for offset, index in enumerate(FRAME_INDICES):
            item = frames[episode * 5 + offset]
            rgb, source = decoded[index]
            equal(maps[offset], source, "independent RGB/PTS frame map")
            equal({key: item[key] for key in source}, source, "Day5 source frame binding")
            require(item["group_id"] == identity and item["split"] == split and item["metric_geometry"] is None, "frame group/geometry contract differs")
            original = review_episode / "originals" / f"frame-{index:04d}.png"
            with Image.open(original) as picture:
                require(picture.mode == "RGB" and np.array_equal(np.asarray(picture), rgb), "original PNG differs from actual decoded RGB")
            npy = safe_relative(outputs["source"], item["depth_file"])
            require(sha(npy) == item["depth_sha256"], "frame depth file SHA differs")
            values = np.load(npy, allow_pickle=False)
            require(type(values) is np.ndarray and values.dtype == np.float32 and values.shape == (480, 640)
                    and np.isfinite(values).all(), "depth npy dtype/shape/finite contract differs")
            files_checked.add(item["depth_file"])
            computed = independent_statistics(values)
            equal(item["depth_statistics"], computed, "per-frame depth statistics")
            pixel_totals.update(predicted_pixels=values.size, negative_relative_pixels=int(np.count_nonzero(values < 0)),
                                zero_relative_pixels=int(np.count_nonzero(values == 0)))
            mask_frame = masks[offset]
            require(mask_frame["frame_index"] == index and [o["object_id"] for o in mask_frame["objects"]] == [1, 2]
                    and [o["object_id"] for o in item["objects"]] == [1, 2], "object identity/order differs")
            for observed, candidate in zip(item["objects"], mask_frame["objects"]):
                mask = decode_rle(candidate["mask"])
                selected = independent_statistics(values[mask])
                equal(observed, {"object_id": candidate["object_id"], **selected}, "per-object depth statistics")
                pixel_totals["empty_candidate_masks"] += int(not mask.any())
                object_count += 1
            diagnostics = independent_edges(rgb, values, config)
            equal({key: item["edge_diagnostics"][key] for key in diagnostics}, diagnostics, "independent directional edge counts")
            edge_totals.update({key: diagnostics[key] for key in ("rgb_edge_pixels", "depth_edge_pixels", "depth_edges_near_rgb", "rgb_edges_near_depth")})
        print(json.dumps({"progress": "independent_episode_audited", "episode_index": episode, "sampled_frames": 5}), flush=True)
    all_npy = {p.relative_to(outputs["source"]).as_posix() for p in outputs["source"].rglob("*.npy")}
    require(files_checked == all_npy and len(files_checked) == 50 and object_count == 100, "depth/object inventory differs")
    equal(dict(pixel_totals), source_summary["pixel_counts"], "pooled pixel counts")
    equal(dict(edge_totals), source_summary["edge_counts"], "pooled edge counts")
    equal(dict(splits), source_summary["group_split_counts"], "source group splits")
    for ratio, numerator, denominator in (
            ("pooled_depth_to_rgb_fraction", "depth_edges_near_rgb", "depth_edge_pixels"),
            ("pooled_rgb_to_depth_fraction", "rgb_edges_near_depth", "rgb_edge_pixels")):
        value = edge_totals[numerator] / edge_totals[denominator] if edge_totals[denominator] else None
        equal(source_summary[ratio], value, "independent pooled ratio")
    require(total_decoded == source_summary["source_frame_count"] == 5000
            and source_summary["sampled_frame_count"] == 50 and source_summary["source_episode_count"] == 10
            and source_summary["object_mask_count"] == 100 and pixel_totals["predicted_pixels"] == 15_360_000,
            "source totals differ")
    progress("independent_arrays_rgb_statistics_and_edges", {"decoded_source_frames": total_decoded,
        "depth_arrays": 50, "object_statistics": object_count, "pixel_counts": dict(pixel_totals),
        "edge_counts": dict(edge_totals), "group_split_counts": dict(splits)})

    for key in ("source_metric_depth_accuracy", "source_6d_pose_accuracy"):
        require(source_summary[key] is None, "source unmeasured accuracy must stay null")
    require(source_summary["source_type"] == "simulation" and source_summary["source_revision"] == DATA_REVISION
            and source_summary["source_metric_gt_pixels"] == 0 and source_summary["metric_point_clouds_produced"] == 0
            and source_summary["source_point_cloud_status"] == "unavailable_without_metric_depth_and_calibration"
            and source_summary["human_review_status"] == "pending" and source_summary["model_training_performed"] is False
            and source_summary["model_inference_performed"] is True and source_summary["input_unchanged_during_run"] is True,
            "source scope/status is overstated")
    require(source_summary["model"]["revision"] == DEPTH_REVISION
            and source_summary["model"]["output_kind"] == "relative_depth"
            and source_summary["model"]["metric_scale_available"] is False
            and source_summary["model"]["calibration_or_metric_accuracy_established"] is False,
            "source depth model metric boundary differs")
    require(not list(outputs["source"].rglob("*.ply")), "source unexpectedly contains a metric point cloud")
    progress("source_gt_and_geometry_boundary", {"metric_gt_pixels": 0, "metric_point_clouds": 0,
        "metric_accuracy": None, "human_review": "pending", "source_type": "simulation"})
    progress("independent_synthetic_oracles", synthetic_oracles(outputs["synthetic"], summaries["synthetic"]))
    require(sha(run_path) == record["formal_run_sha256"], "formal run record changed during audit")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", type=Path, help="New audit directory; defaults to a UTC-stamped child beside this script.")
    args = parser.parse_args()
    output = (args.output or Path(__file__).parent / datetime.now(timezone.utc).strftime("audit-%Y%m%dT%H%M%S%fZ")).resolve()
    require(output.is_relative_to((ROOT / "reports/runs/day5-evidence-audit").resolve()), "audit output must stay inside its reports scope")
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    script_sha = sha(__file__)
    record = {"schema_version": 1, "status": "running", "started_at": stamp(),
        "command": [sys.executable, *sys.argv], "cwd": str(Path.cwd()), "audit_script_sha256": script_sha,
        "run_path": str(args.run.resolve()), "environment": {"python": platform.python_version(),
            "platform": platform.platform(), "packages": {name: importlib.metadata.version(name) for name in ("numpy", "av", "Pillow")}},
        "checks": [], "scope": "Independent evidence arithmetic and bytes; no target project imports, test reruns, model inference or new GT."}
    write_json(output / "audit_result.json", record)
    def progress(name, details):
        entry = {"check": name, "status": "passed", "checked_at": stamp(), **details}
        record["checks"].append(entry)
        with (output / "events.jsonl").open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n")
        write_json(output / "audit_result.json", record)
        print(json.dumps({"check": name, "status": "passed"}), flush=True)
    try:
        run_path = args.run.resolve()
        require(run_path.is_relative_to(ROOT) and run_path.name == "run.json", "formal run path must identify this repo's run.json")
        audit(run_path, record, progress)
        require(sha(__file__) == script_sha, "audit script changed during execution")
        record.update(status="completed", exit_code=0)
    except Exception as error:
        record.update(status="failed", exit_code=1, error={"type": type(error).__name__, "message": str(error)})
    record.update(finished_at=stamp(), elapsed_seconds=time.monotonic() - started,
                  audit_script_unchanged=sha(__file__) == script_sha)
    write_json(output / "audit_result.json", record)
    print(json.dumps({"audit_record": str(output / "audit_result.json"), "status": record["status"],
                      "checks_passed": len(record["checks"]), "exit_code": record["exit_code"]}, ensure_ascii=False), flush=True)
    return record["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
