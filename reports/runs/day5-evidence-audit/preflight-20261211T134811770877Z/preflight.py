"""Preflight independent audit arithmetic on explicitly dirty development output.

This is not formal Git-source/clean-clone verification. It calls only the
independent audit's helpers; no project quality function or model is executed.
"""
from collections import Counter
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

location = Path(__file__).with_name("audit.py")
spec = importlib.util.spec_from_file_location("day5_independent_audit", location)
a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)


def main():
    if len(sys.argv) != 2:
        raise ValueError("usage: preflight.py <completed dirty development run.json>")
    run_path = Path(sys.argv[1]).resolve()
    run_hash_before = a.sha(run_path)
    run = a.read_json(run_path)
    a.require(run["status"] == "completed" and run["exit_code"] == 0
              and run["working_tree_clean"] is False and run["source_unchanged_during_run"] is True,
              "preflight requires the original completed dirty development record")
    source = a.safe_relative(a.ROOT, run["outputs"]["source"]["path"])
    synthetic = a.safe_relative(a.ROOT, run["outputs"]["synthetic"]["path"])
    for mode, directory in (("source", source), ("synthetic", synthetic)):
        a.require(a.files(directory) == run["outputs"][mode]["artifacts_sha256"], "development artifacts changed")
    synthetic_result = a.synthetic_oracles(synthetic, a.read_json(synthetic / "summary.json"))
    print(json.dumps({"stage": "synthetic_oracles", "passed": True, **synthetic_result}), flush=True)
    summary = a.read_json(source / "summary.json")
    frames = a.read_json(source / "frame_records.json")
    a.require(len(frames) == 50, "development frame count differs")
    review = a.ROOT / "data/processed" / run["run_id"] / "day4-source"
    a.require(a.files(review) == summary["review_artifacts_sha256"], "development candidate artifacts changed")
    pixels, edges = Counter(), Counter()
    objects = 0
    for episode in range(10):
        directory = review / f"episode-{episode:06d}"
        masks = [a.strict_json(line) for line in (directory / "masks.jsonl").read_text(encoding="utf-8").splitlines()]
        for offset, frame_index in enumerate(a.FRAME_INDICES):
            item = frames[episode * 5 + offset]
            path = a.safe_relative(source, item["depth_file"])
            a.require(a.sha(path) == item["depth_sha256"], "development array hash differs")
            values = np.load(path, allow_pickle=False)
            a.require(values.dtype == np.float32 and values.shape == (480, 640)
                      and np.isfinite(values).all(), "development array invalid")
            a.equal(a.independent_statistics(values), item["depth_statistics"], "preflight full-image statistics")
            pixels.update(predicted_pixels=values.size, negative_relative_pixels=int(np.count_nonzero(values < 0)),
                          zero_relative_pixels=int(np.count_nonzero(values == 0)))
            with Image.open(directory / "originals" / f"frame-{frame_index:04d}.png") as image:
                rgb = np.array(image)
            diagnostics = a.independent_edges(rgb, values, summary["edge_parameters"])
            a.equal(diagnostics, {key: item["edge_diagnostics"][key] for key in diagnostics}, "preflight independent edges")
            edges.update({key: diagnostics[key] for key in ("rgb_edge_pixels", "depth_edge_pixels", "depth_edges_near_rgb", "rgb_edges_near_depth")})
            for observed, candidate in zip(item["objects"], masks[offset]["objects"], strict=True):
                mask = a.decode_rle(candidate["mask"])
                a.equal({"object_id": candidate["object_id"], **a.independent_statistics(values[mask])}, observed,
                        "preflight object statistics")
                pixels["empty_candidate_masks"] += int(not mask.any())
                objects += 1
        print(json.dumps({"stage": "development_numeric_episode", "episode_index": episode, "passed": True}), flush=True)
    a.equal(dict(pixels), summary["pixel_counts"], "preflight pooled pixels")
    a.equal(dict(edges), summary["edge_counts"], "preflight pooled edges")
    a.require(objects == 100 and a.sha(run_path) == run_hash_before, "development record changed or object count differs")
    print(json.dumps({"status": "passed", "scope": "dirty development arithmetic preflight only, not formal audit",
                      "input_working_tree_clean": False, "source_frames_checked": 50, "object_statistics_checked": objects,
                      "pixel_counts": dict(pixels), "edge_counts": dict(edges)}, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
