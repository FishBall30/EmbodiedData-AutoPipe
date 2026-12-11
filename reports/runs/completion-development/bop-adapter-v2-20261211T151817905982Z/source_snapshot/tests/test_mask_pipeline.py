"""Independent mask-benchmark and CLI checks; no model or network is used."""

from collections import Counter
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import types
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from embodied_data.benchmark import make_synthetic_parents  # noqa: E402
from embodied_data.mask_benchmark import make_cases, run_mask_benchmark, score_cases  # noqa: E402
from embodied_data.mask_quality import MaskQCConfig, decode_mask  # noqa: E402

SPEC = importlib.util.spec_from_file_location("mask_pipeline_under_test", ROOT / "scripts/run_segmentation.py")
PIPELINE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PIPELINE)

EXPECTED = {
    "stationary": [], "gentle_motion": [], "valid_recovery": [],
    "empty_middle": ["empty_mask"],
    "single_pixel": ["small_mask", "area_change"],
    "large_area_burst": ["area_change"],
    "displaced_mask": ["low_adjacent_iou", "high_centroid_speed"],
    "subthreshold_area_burst": ["area_change"],
    "identity_overlap": ["low_adjacent_iou", "high_centroid_speed", "object_overlap"],
    "unknown_time": None,
}


def foreground(rle):
    return {(x, y) for y, row in enumerate(decode_mask(rle)) for x, value in enumerate(row) if value}


def case(identity, expected, split="test"):
    return {"case_id": identity, "split": split, "expected_flags": expected}


def prediction(identity, flags, repeat=1):
    return {"case_id": identity, "records": [{"flags": list(flags)} for _ in range(repeat)]}


class MaskBenchmarkTests(unittest.TestCase):
    def test_cases_preserve_parents_and_split_and_predeclared_truth(self):
        parents = make_synthetic_parents()
        before = deepcopy(parents)
        cases = make_cases(parents)
        self.assertEqual(parents, before)
        self.assertEqual(len(cases), 60)
        self.assertEqual(len({row["case_id"] for row in cases}), 60)
        self.assertEqual(Counter(row["split"] for row in cases),
                         {"development": 20, "validation": 20, "test": 20})
        by_parent = {row["episode_id"]: row for row in parents}
        for row in cases:
            parent = by_parent[row["parent_id"]]
            self.assertEqual(row["group_id"], parent["group_id"])
            self.assertEqual(row["split"], parent["split"])
            self.assertEqual(row["expected_flags"], EXPECTED[row["kind"]])
            self.assertIn("not_detector_output", row["truth_source"])
        self.assertEqual(Counter(row["kind"] for row in cases), {name: 6 for name in EXPECTED})
        cases[0]["frames"][0]["objects"][0]["mask"]["counts"][0] = 999
        self.assertEqual(parents, before)

    def test_positive_labels_correspond_to_actual_binary_mask_edits(self):
        cases = {row["kind"]: row for row in make_cases(make_synthetic_parents()[:1])}
        original = {(x, y) for x in range(4, 8) for y in range(5, 9)}
        second = {(x, y) for x in range(22, 26) for y in range(5, 9)}
        expected_middle = {
            "empty_middle": set(), "single_pixel": {(6, 7)},
            "large_area_burst": {(x, y) for x in range(12) for y in range(1, 13)},
            "displaced_mask": {(x, y) for x in range(14, 18) for y in range(5, 9)},
            "subthreshold_area_burst": {(x, y) for x in range(2, 10) for y in range(3, 11)},
            "identity_overlap": second,
        }
        for name, pixels in expected_middle.items():
            with self.subTest(kind=name):
                frames = cases[name]["frames"]
                self.assertEqual(foreground(frames[0]["objects"][0]["mask"]), original)
                self.assertEqual(foreground(frames[1]["objects"][0]["mask"]), pixels)
                self.assertEqual(foreground(frames[2]["objects"][0]["mask"]), original)
                self.assertTrue(all(foreground(frame["objects"][1]["mask"]) == second for frame in frames))
                self.assertEqual([frame["timestamp"] for frame in frames], [0, 0.1, 0.2])

    def test_normal_recovery_is_modified_but_has_no_damage_truth(self):
        row = next(row for row in make_cases(make_synthetic_parents()[:1]) if row["kind"] == "valid_recovery")
        pixels = [foreground(frame["objects"][0]["mask"]) for frame in row["frames"]]
        self.assertNotEqual(pixels[0], pixels[1])
        self.assertEqual(pixels[0], pixels[2])
        self.assertEqual(row["expected_flags"], [])

    def test_hand_calculated_default_confusion_counts_keep_weak_area_misses(self):
        cases, predictions, metrics = run_mask_benchmark(make_synthetic_parents(), MaskQCConfig())
        self.assertEqual([row["case_id"] for row in predictions], [row["case_id"] for row in cases])
        for split in ("development", "validation", "test"):
            with self.subTest(split=split):
                result = metrics[split]
                self.assertEqual(result["cases"], 20)
                self.assertEqual(result["excluded_unknown_truth"], 2)
                expected_counts = {"any_flag": (10, 0, 2, 6), "area_change": (4, 0, 2, 12),
                                   "empty_mask": (2, 0, 0, 16), "small_mask": (2, 0, 0, 16),
                                   "low_adjacent_iou": (4, 0, 0, 14),
                                   "high_centroid_speed": (4, 0, 0, 14),
                                   "object_overlap": (2, 0, 0, 16)}
                for code, expected in expected_counts.items():
                    actual = result["metrics"][code]
                    self.assertEqual(tuple(actual[key] for key in ("tp", "fp", "fn", "tn")), expected)
                    self.assertEqual(sum(actual[key] for key in ("tp", "fp", "fn", "tn")), 18)
                self.assertAlmostEqual(result["metrics"]["any_flag"]["recall"], 5 / 6)
                self.assertAlmostEqual(result["metrics"]["area_change"]["recall"], 2 / 3)

    def test_threshold_change_never_relabels_or_changes_original_cases(self):
        parents = make_synthetic_parents()
        low_cases, low_predictions, low_metrics = run_mask_benchmark(parents, MaskQCConfig(max_area_ratio=3))
        default_cases, default_predictions, default_metrics = run_mask_benchmark(parents, MaskQCConfig())
        self.assertEqual(low_cases, default_cases)
        default_by_id = {row["case_id"]: row for row in default_predictions}
        low_by_id = {row["case_id"]: row for row in low_predictions}
        for row in default_cases:
            if row["kind"] == "subthreshold_area_burst":
                self.assertEqual(row["expected_flags"], ["area_change"])
                original = default_by_id[row["case_id"]]["records"]
                sensitive = low_by_id[row["case_id"]]["records"]
                self.assertEqual({flag for record in original for flag in record["flags"]}, set())
                self.assertIn("area_change", {flag for record in sensitive for flag in record["flags"]})
                self.assertEqual([record["area_ratio"] for record in original if record["object_id"] == 1],
                                 [None, 4, 4])
        self.assertEqual(default_metrics["test"]["metrics"]["area_change"]["fn"], 2)
        self.assertEqual(low_metrics["test"]["metrics"]["area_change"]["fn"], 0)

    def test_unknown_time_is_not_scored_as_a_true_negative(self):
        cases, predictions, _ = run_mask_benchmark(make_synthetic_parents()[:1], MaskQCConfig())
        unknown = next(row for row in cases if row["kind"] == "unknown_time")
        report = next(row for row in predictions if row["case_id"] == unknown["case_id"])
        self.assertIsNone(unknown["expected_flags"])
        self.assertEqual(report["summary"]["checks"]["centroid_speed"], {"evaluated": 0, "not_evaluable": 6})
        metric = score_cases([unknown], [report])[unknown["split"]]
        self.assertEqual(metric["cases"], 1)
        self.assertEqual(metric["excluded_unknown_truth"], 1)
        for counts in metric["metrics"].values():
            self.assertEqual(tuple(counts[key] for key in ("tp", "fp", "fn", "tn")), (0, 0, 0, 0))
            self.assertIsNone(counts["precision"])
            self.assertIsNone(counts["recall"])

    def test_repeated_frame_object_alerts_collapse_to_one_case_type(self):
        cases = [case("hit", ["area_change"]), case("false-positive", []), case("unknown", None)]
        predictions = [prediction("hit", ["area_change"], 20), prediction("false-positive", ["area_change"], 9),
                       prediction("unknown", ["area_change"], 50)]
        result = score_cases(cases, predictions)["test"]
        self.assertEqual(result["excluded_unknown_truth"], 1)
        for code in ("any_flag", "area_change"):
            values = result["metrics"][code]
            self.assertEqual(tuple(values[key] for key in ("tp", "fp", "fn", "tn")), (1, 1, 0, 0))
            self.assertEqual(values["precision"], 0.5)
            self.assertEqual(values["recall"], 1)

    def test_case_identity_join_is_independent_of_prediction_order(self):
        cases = [case("positive", ["area_change"], "development"), case("negative", [], "test")]
        predictions = [prediction("positive", ["area_change"]), prediction("negative", [])]
        self.assertEqual(score_cases(cases, predictions), score_cases(cases, list(reversed(predictions))))

    def test_duplicate_missing_unknown_prediction_ids_are_rejected(self):
        cases = [case("one", [])]
        good = prediction("one", [])
        for rows in ([], [good, deepcopy(good)], [prediction("other", [])], [{"records": []}]):
            with self.subTest(predictions=rows), self.assertRaises(ValueError):
                score_cases(cases, rows)
        with self.assertRaises(ValueError):
            score_cases([cases[0], deepcopy(cases[0])], [good, deepcopy(good)])

    def test_unknown_truth_codes_predictions_and_splits_are_rejected(self):
        for cases, predictions in (([case("one", ["unregistered"])], [prediction("one", [])]),
                                   ([case("one", [])], [prediction("one", ["unregistered"])]),
                                   ([case("one", [], "unknown")], [prediction("one", [])])):
            with self.subTest(cases=cases, predictions=predictions), self.assertRaises(ValueError):
                score_cases(cases, predictions)

    def test_real_and_simulation_parents_cannot_be_relabeled_original_synthetic(self):
        for source in ("real", "simulation"):
            parent = deepcopy(make_synthetic_parents()[0])
            parent["source_type"] = source
            with self.subTest(source=source), self.assertRaises(ValueError):
                make_cases([parent])


class SegmentationInputTests(unittest.TestCase):
    def test_config_uses_original_unique_increasing_frame_indices(self):
        original = json.loads((ROOT / "configs/day3.json").read_text(encoding="utf-8"))
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "config.json"
            for indices in ([0], [1, 2], [0, 0], [0, 2, 1], [False, 1], [0, 1.0], [0, 500], list(range(33))):
                value = deepcopy(original)
                value["frame_indices"] = indices
                path.write_text(json.dumps(value), encoding="utf-8")
                with self.subTest(indices=indices), self.assertRaises(ValueError):
                    PIPELINE.load_settings(path)

    def test_prompts_reject_boolean_identifiers_and_invalid_provenance(self):
        original = json.loads((ROOT / "configs/day3_source_prompts.json").read_text(encoding="utf-8"))
        mutations = [lambda v: v.update(schema_version=True),
                     lambda v: v.update(prompt_source={"not": "a provenance string"}),
                     lambda v: v.update(coordinate_system="normalized 0..1 coordinates"),
                     lambda v: v.update(source_revision="unverified-revision"),
                     lambda v: v.update(human_review_status="approved"),
                     lambda v: v["episodes"][0].update(episode_index=False),
                     lambda v: v["episodes"][0].update(frame_index=False),
                     lambda v: v["episodes"][0]["prompts"][0].update(object_id=True),
                     lambda v: v["episodes"][0]["prompts"][0].update(labels=[True]),
                     lambda v: v["episodes"][0]["prompts"][0].update(points=[[640, 1]]),
                     lambda v: v["episodes"][0]["prompts"][0].update(points=[[1, 480]]),
                     lambda v: v["episodes"][0]["prompts"][0].update(points=[[True, 1]]),
                     lambda v: v["episodes"][0]["prompts"][0].update(labels=[0])]
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "prompts.json"
            for index, mutate in enumerate(mutations):
                value = deepcopy(original)
                mutate(value)
                path.write_text(json.dumps(value), encoding="utf-8")
                with self.subTest(mutation=index), self.assertRaises(ValueError):
                    PIPELINE.load_prompts(path)

    def test_bad_prompts_never_initialize_tracker_or_write_success_summary(self):
        with TemporaryDirectory() as temporary:
            prompt_path = Path(temporary) / "bad-prompts.json"
            prompt_path.write_text("{}", encoding="utf-8")
            # It is never created: validation must fail before model/output work.
            output = ROOT / "data/processed" / (Path(temporary).name + "-bad-prompt")
            fake_backend = types.ModuleType("embodied_data.sam2_backend")
            with patch.dict(sys.modules, {"embodied_data.sam2_backend": fake_backend}), \
                    patch.object(fake_backend, "Sam2Tracker", create=True) as tracker, \
                    patch.object(PIPELINE, "verify_dataset_files", return_value={}):
                with self.assertRaises(ValueError):
                    PIPELINE.run("source", output, ROOT / "configs/day3.json", prompt_path,
                                 Path(temporary) / "no-model", Path(temporary) / "no-data")
                tracker.assert_not_called()
            self.assertFalse(output.exists())

    def test_model_cannot_silently_drop_a_prompted_object(self):
        processed = ROOT / "data/processed"
        processed.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=processed, prefix="test-mask-identities-") as temporary:
            output = Path(temporary) / "source"
            fake_backend = types.ModuleType("embodied_data.sam2_backend")
            fake_pil = types.ModuleType("PIL")
            fake_pil.Image, fake_pil.ImageDraw = object(), object()
            source_map = [{"frame_index": i, "timestamp": i / 50} for i in range(2)]
            # The invalid object set must be rejected before mask materialization.
            missing_object_predictions = [{"sample_index": i, "objects": [{"object_id": 1, "mask": None}]}
                                          for i in range(2)]
            with patch.dict(sys.modules, {"embodied_data.sam2_backend": fake_backend, "PIL": fake_pil}), \
                    patch.object(fake_backend, "Sam2Tracker", create=True) as tracker, \
                    patch.object(PIPELINE, "verify_dataset_files", return_value={}), \
                    patch.object(PIPELINE, "extract_frames", return_value=([object(), object()], source_map)):
                tracker.return_value.track.return_value = missing_object_predictions
                with self.assertRaisesRegex(ValueError, "object.*IDs|object.*identit"):
                    PIPELINE.run("source", output, ROOT / "configs/day3.json", ROOT / "configs/day3_source_prompts.json",
                                 Path(temporary) / "no-model", Path(temporary) / "no-data")
            self.assertFalse((output / "summary.json").exists())


class SegmentationCLITests(unittest.TestCase):
    @staticmethod
    def invoke(*arguments, cwd=None):
        return subprocess.run([sys.executable, str(ROOT / "scripts/run_segmentation.py"), *map(str, arguments)],
                              cwd=cwd or ROOT, capture_output=True, timeout=30)

    def test_arbitrary_cwd_and_two_synthetic_outputs_are_byte_identical(self):
        with TemporaryDirectory() as temporary:
            first, second = Path(temporary) / "one", Path(temporary) / "two"
            for output in (first, second):
                result = self.invoke("--output", output, cwd=temporary)
                self.assertEqual(result.returncode, 0, result.stderr.decode(errors="replace"))
                summary = json.loads(result.stdout)
                self.assertFalse(summary["model_inference_performed"])
                self.assertFalse(summary["is_model_training"])
                self.assertEqual(summary["case_count"], 60)
                self.assertEqual(summary["benchmark"]["test"]["metrics"]["area_change"]["fn"], 2)
                self.assertEqual(len((output / "cases.jsonl").read_text().splitlines()), 60)
                self.assertEqual(len((output / "predictions.jsonl").read_text().splitlines()), 60)
                self.assertTrue((output / "report.html").is_file())
            contents = lambda root: {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}
            self.assertEqual(contents(first), contents(second))

    def test_existing_output_is_preserved(self):
        with TemporaryDirectory() as temporary:
            output = Path(temporary) / "output"
            output.mkdir()
            sentinel = output / "sentinel.txt"
            sentinel.write_bytes(b"old evidence\n")
            result = self.invoke("--output", output)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(sentinel.read_bytes(), b"old evidence\n")
            self.assertFalse((output / "summary.json").exists())

    def test_bad_config_does_not_write_success_summary(self):
        good = json.loads((ROOT / "configs/day3.json").read_text(encoding="utf-8"))
        boolean = deepcopy(good)
        boolean["mask_quality"]["min_area_pixels"] = True
        unknown = deepcopy(good)
        unknown["mask_quality"]["silent_override"] = 1
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "config.json"
            output = Path(temporary) / "output"
            for raw in ("{", "{}", json.dumps(boolean), json.dumps(unknown)):
                path.write_text(raw, encoding="utf-8")
                with self.subTest(raw=raw):
                    result = self.invoke("--config", path, "--output", output)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertFalse((output / "summary.json").exists())
                    self.assertFalse(output.exists())

    def test_source_bad_prompts_fail_before_data_or_model_loading(self):
        with TemporaryDirectory() as temporary:
            prompt_path = Path(temporary) / "bad-prompts.json"
            prompt_path.write_text("{}", encoding="utf-8")
            output = ROOT / "data/processed" / (Path(temporary).name + "-bad-prompt-cli")
            result = self.invoke("--mode", "source", "--output", output,
                                 "--prompts", prompt_path, "--data-dir", Path(temporary) / "no-data",
                                 "--model-dir", Path(temporary) / "no-model")
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("prompt provenance", result.stderr.decode(errors="replace"))
            self.assertFalse(output.exists())

    def test_source_output_cannot_escape_ignored_storage_without_loading_model(self):
        with TemporaryDirectory() as temporary:
            for output in (Path(temporary) / "outside", ROOT / "reports/forbidden-mask-source-test"):
                with self.subTest(output=output):
                    result = self.invoke("--mode", "source", "--output", output,
                                         "--data-dir", Path(temporary) / "missing",
                                         "--model-dir", Path(temporary) / "missing-model")
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("ignored data/processed", result.stderr.decode(errors="replace"))
                    self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
