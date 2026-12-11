"""Independent arithmetic and provenance checks, without model or network calls."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from embodied_data.quality import split_group
from embodied_data.review import (
    build_review_bundle, digest, evaluate_review_bundle,
    make_synthetic_review_benchmark,
)


def rle(bits):
    """Tiny independent fixture encoder; examples below state expected counts."""
    lengths, previous, length = [], "0", 0
    for char in bits:
        if char == previous:
            length += 1
        else:
            lengths.append(length)
            previous, length = char, 1
    lengths.append(length)
    return {"size": [2, 3], "counts": lengths}


def record(identity="r0", bits="110000", **changes):
    value = {"record_id": identity, "episode_id": identity, "original_episode_id": "original0",
             "group_id": "group0", "split": "development", "source_type": "simulation",
             "frame_index": 0, "timestamp": 0.0, "width": 3, "height": 2,
             "object_id": 1, "image_sha256": "a" * 64,
             "candidate_mask": rle(bits), "candidate_origin": "sam2"}
    value.update(changes)
    return value


def labelled(bundle, index=0, bits="011000", visibility="visible", **provenance):
    annotation = bundle["annotations"][index]
    annotation.update(status="completed", visibility=visibility,
                      mask=None if visibility in ("occluded", "unknown") else rle(bits),
                      annotated_at="2026-12-07T12:00:00+08:00",
                      provenance={"annotator_id": "test-human-declaration", "annotator_kind": "human",
                                  "method": "manual_pixels", "source_reference": "fixture:independent-grid",
                                  "saw_candidate": False, "independence_attested": True})
    annotation["provenance"].update(provenance)
    return annotation


def completed_review(bundle, kind="human", verdict="accepted"):
    bundle["reviews"][0].update(status="completed", reviewer_id="fixture-reviewer",
                                reviewer_kind=kind, verdict=verdict,
                                reviewed_at="2026-12-07T12:01:00+08:00")


class BindingTests(unittest.TestCase):
    def test_pending_source_has_no_ground_truth_or_metrics(self):
        bundle = build_review_bundle([record()])
        result = evaluate_review_bundle(bundle)
        self.assertEqual(result["summary"]["human_review_status"], "pending")
        self.assertEqual(result["summary"]["review_counts"]["pending"], 1)
        metrics = result["summary"]["evaluation"]
        self.assertEqual(metrics["scored_records"], 0)
        self.assertEqual(metrics["exclusion_reasons"], {"annotation_pending": 1})
        for name in ("micro_iou", "micro_dice", "macro_iou", "macro_dice"):
            self.assertIsNone(metrics[name]["value"])
            self.assertEqual(metrics[name]["denominator"], 0)
            self.assertEqual(metrics[name]["undefined_reason"], "no_eligible_annotations")

    def test_empty_bundle_is_not_evaluable(self):
        result = evaluate_review_bundle(build_review_bundle([]))
        self.assertEqual(result["summary"]["human_review_status"], "not_evaluable")
        self.assertIsNone(result["summary"]["evaluation"]["micro_iou"]["value"])

    def test_hash_is_canonical_and_includes_original_image_candidate_identity(self):
        source = record()
        bundle = build_review_bundle([source])
        expected_mask = hashlib.sha256(json.dumps(source["candidate_mask"], sort_keys=True,
                                                  separators=(",", ":")).encode()).hexdigest()
        self.assertEqual(bundle["records"][0]["candidate_mask_sha256"], expected_mask)
        binding = {key: value for key, value in source.items() if key != "candidate_mask"}
        binding["candidate_mask_sha256"] = expected_mask
        expected_binding = hashlib.sha256(json.dumps(binding, sort_keys=True,
                                                     separators=(",", ":")).encode()).hexdigest()
        self.assertEqual(bundle["records"][0]["binding_sha256"], expected_binding)
        for field, value in (("image_sha256", "b" * 64), ("object_id", 2), ("timestamp", 0.1),
                             ("frame_index", 1), ("candidate_mask", rle("001100"))):
            with self.subTest(field=field):
                other = deepcopy(bundle)
                other["records"][0][field] = value
                with self.assertRaises(ValueError):
                    evaluate_review_bundle(other)

    def test_stale_form_rejected_after_rebuilding_changed_candidate(self):
        first = build_review_bundle([record()])
        second = build_review_bundle([record(bits="001100")])
        with self.assertRaises(ValueError):
            evaluate_review_bundle(second, reviews=first["reviews"])
        with self.assertRaises(ValueError):
            evaluate_review_bundle(second, annotations=first["annotations"])

    def test_inputs_results_and_templates_do_not_share_mutable_data(self):
        inputs = [record()]
        snapshot = deepcopy(inputs)
        bundle = build_review_bundle(inputs)
        bundle["records"][0]["candidate_mask"]["counts"][0] = 123
        self.assertEqual(inputs, snapshot)
        bundle = build_review_bundle(inputs)
        labelled(bundle)
        before = deepcopy(bundle)
        result = evaluate_review_bundle(bundle)
        result["records"][0]["pixel_counts"]["tp"] = 999
        self.assertEqual(bundle, before)
        self.assertEqual(inputs, snapshot)

    def test_invalid_record_types_ranges_and_unknown_fields(self):
        changes = [("schema_version", 1), ("frame_index", True), ("object_id", False),
                   ("width", 2049), ("height", 0), ("timestamp", True),
                   ("timestamp", float("nan")), ("timestamp", float("inf")),
                   ("timestamp", -1), ("timestamp", 10**500), ("split", []),
                   ("source_type", "unknown"), ("image_sha256", "A" * 64),
                   ("record_id", "  "), ("record_id", "r\n"), ("candidate_origin", "synthetic")]
        for field, value in changes:
            with self.subTest(field=field, value=str(value)[:30]):
                with self.assertRaises(ValueError):
                    build_review_bundle([record(**{field: value})])
        self.assertIsNone(build_review_bundle([record(timestamp=None)])["records"][0]["timestamp"])

    def test_bad_rle_and_dimension_disagreement(self):
        for candidate in ({"size": [2, 3], "counts": [True, 5]},
                          {"size": [1, 6], "counts": [6]},
                          {"size": [2, 3], "counts": [7]},
                          {"size": [2, 3], "counts": [6], "extra": 0}):
            with self.subTest(candidate=candidate), self.assertRaises(ValueError):
                build_review_bundle([record(candidate_mask=candidate)])

    def test_resource_budget_is_checked_before_large_collection_processing(self):
        with patch("embodied_data.review.MAX_TOTAL_PIXELS", 5):
            with self.assertRaises(ValueError):
                build_review_bundle([record()])
        with patch("embodied_data.review.MAX_RECORDS", 1):
            with self.assertRaises(ValueError):
                build_review_bundle([record(), record("r1")])

    def test_duplicates_and_same_frame_disagreement_are_rejected(self):
        first = record()
        second = record("r1", episode_id="r0")
        with self.assertRaises(ValueError):
            build_review_bundle([first, first])
        with self.assertRaises(ValueError):
            build_review_bundle([first, second])
        for field, value in (("image_sha256", "b" * 64), ("timestamp", 0.2)):
            other = record("r1", episode_id="r0", object_id=2, **{field: value})
            with self.subTest(field=field), self.assertRaises(ValueError):
                build_review_bundle([first, other])
        self.assertEqual(len(build_review_bundle([first, record("r1", episode_id="r0", object_id=2)])["records"]), 2)

    def test_original_group_and_episode_split_leakage_rejected(self):
        for changes in ({"split": "test", "original_episode_id": "other"},
                        {"split": "test", "group_id": "other"},
                        {"episode_id": "r0", "frame_index": 1, "group_id": "other"}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                build_review_bundle([record(), record("r1", **changes)])

    def test_form_identity_exact_cover_and_schema_version(self):
        for key in ("reviews", "annotations"):
            bundle = build_review_bundle([record()])
            for change in (lambda b: b[key].clear(), lambda b: b[key].append(deepcopy(b[key][0])),
                           lambda b: b[key][0].update(record_id="not-present"),
                           lambda b: b[key][0].update(schema_version=True),
                           lambda b: b[key][0].update(extra="unknown")):
                bad = deepcopy(bundle)
                change(bad)
                with self.subTest(key=key, change=change), self.assertRaises(ValueError):
                    evaluate_review_bundle(bad)
        bad = build_review_bundle([record()])
        bad["schema_version"] = True
        with self.assertRaises(ValueError):
            evaluate_review_bundle(bad)

    def test_nonfinite_nested_and_nonstring_keys_rejected(self):
        with self.assertRaises(ValueError):
            digest({1: "silently-coerced-key"})
        with self.assertRaises(ValueError):
            digest({"x": [float("nan")]})
        with self.assertRaises(ValueError):
            digest({"x": (1, 2)})
        self.assertEqual(digest({"中文": 1, "a": 2}), digest({"a": 2, "中文": 1}))


class ReviewAndAnnotationTests(unittest.TestCase):
    def test_human_review_verdict_does_not_create_truth(self):
        bundle = build_review_bundle([record()])
        completed_review(bundle)
        result = evaluate_review_bundle(bundle)
        self.assertEqual(result["summary"]["human_review_status"], "completed")
        self.assertEqual(result["summary"]["review_counts"]["human_completed"], 1)
        self.assertEqual(result["summary"]["evaluation"]["scored_records"], 0)

    def test_ai_review_cannot_close_human_review(self):
        bundle = build_review_bundle([record()])
        completed_review(bundle, kind="ai")
        result = evaluate_review_bundle(bundle)
        self.assertEqual(result["summary"]["human_review_status"], "pending")
        self.assertEqual(result["summary"]["review_counts"]["ai_completed"], 1)

    def test_review_schema_dates_and_pending_fields(self):
        bundle = build_review_bundle([record()])
        bundle["reviews"][0]["verdict"] = "accepted"
        with self.assertRaises(ValueError):
            evaluate_review_bundle(bundle)
        for field, value in (("reviewed_at", "2026-12-07T12:00:00"), ("reviewer_id", ""),
                             ("reviewer_kind", "synthetic"), ("verdict", "approved"),
                             ("notes", "a" * 4001)):
            bundle = build_review_bundle([record()])
            completed_review(bundle)
            bundle["reviews"][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                evaluate_review_bundle(bundle)

    def test_manual_blind_annotation_counts_and_attestation_limit(self):
        bundle = build_review_bundle([record()])
        labelled(bundle)
        result = evaluate_review_bundle(bundle)
        row = result["records"][0]
        self.assertEqual(row["pixel_counts"], {"tp": 1, "fp": 1, "fn": 1, "tn": 3})
        self.assertAlmostEqual(row["iou"], 1 / 3)
        self.assertEqual(row["dice"], 0.5)
        self.assertEqual(row["presence"], "tp")
        self.assertIn("not automatic proof", result["summary"]["independence_limit"])
        completed_review(bundle, verdict="rejected")
        self.assertEqual(evaluate_review_bundle(bundle)["records"][0]["pixel_counts"], row["pixel_counts"])

    def test_seen_candidate_ai_copy_and_missing_attestation_cannot_be_truth(self):
        variants = ({"saw_candidate": True}, {"independence_attested": False},
                    {"annotator_kind": "ai", "method": "manual_pixels"},
                    {"method": "candidate_copy", "saw_candidate": False},
                    {"annotator_kind": "synthetic", "method": "synthetic_geometry"})
        for changes in variants:
            bundle = build_review_bundle([record()])
            labelled(bundle, **changes)
            with self.subTest(changes=changes):
                row = evaluate_review_bundle(bundle)["records"][0]
                self.assertEqual(row["excluded_reason"], "annotation_not_independent")
                self.assertIsNone(row["pixel_counts"])

    def test_independent_identical_mask_is_permitted_not_assumed_copy(self):
        bundle = build_review_bundle([record()])
        labelled(bundle, bits="110000")
        row = evaluate_review_bundle(bundle)["records"][0]
        self.assertEqual(row["iou"], 1)
        self.assertTrue(row["annotation_provenance_eligible"])

    def test_provenance_fields_types_and_completion_are_strict(self):
        for field, value in (("source_reference", ""), ("annotator_id", ""),
                             ("saw_candidate", 0), ("independence_attested", 1),
                             ("annotator_kind", []), ("extra", "value")):
            bundle = build_review_bundle([record()])
            labelled(bundle)
            bundle["annotations"][0]["provenance"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                evaluate_review_bundle(bundle)
        bundle = build_review_bundle([record()])
        bundle["annotations"][0]["provenance"]["saw_candidate"] = False
        with self.assertRaises(ValueError):
            evaluate_review_bundle(bundle)
        for source_type, origin in (("simulation", "sam2"), ("real", "sam2"), ("synthetic", "synthetic")):
            bundle = build_review_bundle([record(source_type=source_type, candidate_origin=origin)])
            labelled(bundle)["annotated_at"] = None
            with self.subTest(source_type=source_type), self.assertRaises(ValueError):
                evaluate_review_bundle(bundle)

    def test_partial_visible_pixels_are_scored_and_occluded_unknown_are_excluded(self):
        for visibility in ("visible", "partial", "occluded", "unknown"):
            bundle = build_review_bundle([record()])
            labelled(bundle, visibility=visibility)
            row = evaluate_review_bundle(bundle)["records"][0]
            if visibility in ("visible", "partial"):
                self.assertEqual(row["evaluation_status"], "scored")
            else:
                self.assertEqual(row["excluded_reason"], f"visibility_{visibility}")
                self.assertIsNone(row["presence"])
                bundle["annotations"][0]["mask"] = rle("000000")
                with self.assertRaises(ValueError):
                    evaluate_review_bundle(bundle)

    def test_visible_empty_and_absent_nonempty_rejected(self):
        for visibility, bits in (("visible", "000000"), ("partial", "000000"), ("absent", "100000")):
            bundle = build_review_bundle([record()])
            labelled(bundle, visibility=visibility, bits=bits)
            with self.subTest(visibility=visibility), self.assertRaises(ValueError):
                evaluate_review_bundle(bundle)

    def test_empty_empty_is_presence_true_negative_not_iou_one(self):
        bundle = build_review_bundle([record(bits="000000")])
        labelled(bundle, bits="000000", visibility="absent")
        result = evaluate_review_bundle(bundle)
        row, metrics = result["records"][0], result["summary"]["evaluation"]
        self.assertEqual(row["pixel_counts"], {"tp": 0, "fp": 0, "fn": 0, "tn": 6})
        self.assertEqual(row["presence"], "tn")
        self.assertIsNone(row["iou"])
        self.assertIsNone(row["dice"])
        self.assertEqual(metrics["scored_records"], 1)
        self.assertEqual(metrics["macro_excluded_empty_union"], 1)
        self.assertEqual(metrics["macro_iou"]["denominator"], 0)
        self.assertEqual(metrics["micro_iou"]["undefined_reason"], "empty_union")

    def test_false_positive_on_absent_and_false_negative_on_visible(self):
        bundle = build_review_bundle([record(), record("r1", bits="000000")])
        labelled(bundle, bits="000000", visibility="absent")
        labelled(bundle, index=1, bits="110000")
        result = evaluate_review_bundle(bundle)
        self.assertEqual([row["presence"] for row in result["records"]], ["fp", "fn"])
        self.assertEqual([row["iou"] for row in result["records"]], [0, 0])
        self.assertEqual(result["summary"]["evaluation"]["pixel_counts"], {"tp": 0, "fp": 2, "fn": 2, "tn": 8})

    def test_micro_and_macro_have_different_explicit_denominators(self):
        bundle = build_review_bundle([record(bits="100000"), record("r1", bits="111100")])
        labelled(bundle, bits="100000")
        labelled(bundle, index=1, bits="100000")
        metrics = evaluate_review_bundle(bundle)["summary"]["evaluation"]
        self.assertEqual(metrics["micro_iou"]["numerator"], 2)
        self.assertEqual(metrics["micro_iou"]["denominator"], 5)
        self.assertEqual(metrics["micro_iou"]["value"], 0.4)
        self.assertAlmostEqual(metrics["micro_dice"]["value"], 4 / 7)
        self.assertEqual(metrics["macro_iou"]["denominator"], 2)
        self.assertEqual(metrics["macro_iou"]["value"], 0.625)
        self.assertAlmostEqual(metrics["macro_dice"]["value"], 0.7)

    def test_override_forms_do_not_mutate_pending_bundle(self):
        bundle = build_review_bundle([record()])
        alternate = deepcopy(bundle)
        labelled(alternate)
        result = evaluate_review_bundle(bundle, annotations=alternate["annotations"])
        self.assertEqual(result["summary"]["evaluation"]["scored_records"], 1)
        self.assertEqual(bundle["annotations"][0]["status"], "pending")


class SyntheticBenchmarkTests(unittest.TestCase):
    def test_fixed_arithmetic_expected_results_and_all_split_denominators(self):
        benchmark = make_synthetic_review_benchmark()
        before = deepcopy(benchmark)
        result = evaluate_review_bundle(benchmark["bundle"])
        self.assertEqual(benchmark, before)
        self.assertEqual(result["summary"]["record_count"], 33)
        self.assertEqual(result["summary"]["evaluation"]["scored_records"], 18)
        for split in ("development", "validation", "test"):
            metrics = result["summary"]["by_split"][split]
            self.assertEqual(metrics["scored_records"], 6)
            self.assertEqual(metrics["excluded_records"], 5)
            self.assertEqual(metrics["pixel_counts"], {"tp": 3, "fp": 5, "fn": 5, "tn": 83})
            self.assertEqual(metrics["presence_counts"], {"tp": 3, "fp": 1, "fn": 1, "tn": 1})
            for name, expected in (("micro_iou", 3 / 13), ("micro_dice", 3 / 8),
                                   ("macro_iou", 4 / 15), ("macro_dice", 0.3)):
                self.assertAlmostEqual(metrics[name]["value"], expected)
            self.assertEqual(metrics["macro_iou"]["denominator"], 5)
        for row in result["records"]:
            case = row["record_id"].rsplit(":", 1)[-1]
            if case in benchmark["expected"]["case_iou"]:
                self.assertEqual(row["iou"], benchmark["expected"]["case_iou"][case])

    def test_deterministic_source_groups_never_cross_split(self):
        first, second = make_synthetic_review_benchmark(), make_synthetic_review_benchmark()
        self.assertEqual(first, second)
        groups = {}
        for row in first["bundle"]["records"]:
            self.assertEqual(row["split"], split_group(row["group_id"]))
            self.assertEqual(row["original_episode_id"], row["group_id"])
            groups.setdefault(row["group_id"], set()).add(row["split"])
            self.assertEqual(row["source_type"], "synthetic")
        self.assertEqual(len(groups), 3)
        self.assertTrue(all(len(splits) == 1 for splits in groups.values()))

    def test_labels_are_fixed_geometry_not_prediction_or_review_verdict(self):
        benchmark = make_synthetic_review_benchmark()
        first = next(row for row in benchmark["bundle"]["records"] if row["record_id"].endswith(":disjoint"))
        annotation = next(row for row in benchmark["bundle"]["annotations"] if row["record_id"] == first["record_id"])
        self.assertNotEqual(first["candidate_mask"], annotation["mask"])
        self.assertEqual(annotation["mask"], {"size": [4, 4], "counts": [0, 2, 14]})
        self.assertEqual(first["candidate_mask"], {"size": [4, 4], "counts": [2, 2, 12]})
        self.assertEqual(benchmark["expected"]["per_split"]["pixel_counts"], {"tp": 3, "fp": 5, "fn": 5, "tn": 83})


if __name__ == "__main__":
    unittest.main()
