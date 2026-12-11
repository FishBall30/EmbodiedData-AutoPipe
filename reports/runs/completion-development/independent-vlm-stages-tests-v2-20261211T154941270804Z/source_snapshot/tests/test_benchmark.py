"""Synthetic benchmark tests with edit-based truth and intentional misses.

The tests do not require every injected anomaly to be detected. In particular,
the weak timing edit is expected to remain a false negative at the default gap
threshold while retaining its original ground-truth label.
"""

from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from embodied_data.benchmark import (  # noqa: E402
    CASES,
    confusion_counts,
    evaluate_cases,
    inject_case,
    make_synthetic_parents,
    run_benchmark,
)
from embodied_data.quality import QCConfig, audit_episode, verify_split_isolation  # noqa: E402


EXPECTED_LABELS = {
    "normal": [],
    "duplicate_time": ["TIMESTAMP_DUPLICATE"],
    "reverse_time": ["TIMESTAMP_REVERSED"],
    "time_gap": ["TIME_GAP"],
    "frame_drop": ["FRAME_GAP", "TIME_GAP"],
    "state_invalid": ["STATE_INVALID"],
    "state_shape": ["STATE_SHAPE"],
    "rgb_missing": ["RGB_MISSING"],
    "missing_timestamp": ["TIMESTAMP_INVALID"],
    "rgb_misaligned": ["RGB_TIME_MISMATCH"],
    "action_invalid": ["ACTION_INVALID"],
    "normal_recovery": [],
    "subthreshold_gap": ["TIME_GAP"],
}


def canonical_sha(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class InjectionTruthTests(unittest.TestCase):
    def setUp(self):
        self.parents = make_synthetic_parents()
        self.parent = self.parents[0]

    def test_parents_have_six_deterministic_source_ids_and_balanced_splits(self):
        expected = (
            ("synthetic-parent-000", "development"),
            ("synthetic-parent-001", "validation"),
            ("synthetic-parent-002", "development"),
            ("synthetic-parent-004", "test"),
            ("synthetic-parent-006", "validation"),
            ("synthetic-parent-007", "test"),
        )
        self.assertEqual(tuple((parent["episode_id"], parent["split"]) for parent in self.parents), expected)
        self.assertEqual(Counter(parent["split"] for parent in self.parents),
                         {"development": 2, "validation": 2, "test": 2})
        self.assertEqual(make_synthetic_parents(), self.parents)
        for parent in self.parents:
            self.assertEqual(parent["original_episode_id"], parent["episode_id"])
            self.assertEqual(parent["group_id"], parent["episode_id"])
            self.assertEqual(parent["source_type"], "synthetic")
            self.assertEqual(parent["capabilities"]["depth"], "absent")

    def test_cases_use_predeclared_labels_and_preserve_parent_identity_and_split(self):
        self.assertEqual(set(CASES), set(EXPECTED_LABELS))
        self.assertEqual(len(CASES), 13)
        for parent in self.parents:
            original = deepcopy(parent)
            for kind, labels in EXPECTED_LABELS.items():
                with self.subTest(parent=parent["episode_id"], kind=kind):
                    derived, manifest = inject_case(parent, kind)
                    self.assertEqual(parent, original)
                    self.assertEqual(manifest["expected_codes"], sorted(labels))
                    self.assertEqual(derived["episode_id"], manifest["case_id"])
                    self.assertNotEqual(derived["episode_id"], parent["episode_id"])
                    for field in ("original_episode_id", "group_id", "split", "source_type"):
                        self.assertEqual(derived[field], parent[field])
                        self.assertEqual(manifest[field], parent[field])
                    self.assertIn("independent", manifest["label_source"])
                    self.assertIs(manifest["random_draws"], False)

    def test_injected_copy_is_deep_and_hashes_identify_actual_parent_and_derived_data(self):
        original = deepcopy(self.parent)
        derived, manifest = inject_case(self.parent, "state_invalid")
        self.assertEqual(manifest["parent_sha256"], canonical_sha(original))
        self.assertEqual(manifest["derived_sha256"], canonical_sha(derived))
        self.assertNotEqual(manifest["parent_sha256"], manifest["derived_sha256"])
        repeated, repeated_manifest = inject_case(self.parent, "state_invalid")
        self.assertEqual(derived, repeated)
        self.assertEqual(manifest, repeated_manifest)
        derived["frames"][0]["state"][0] = 9999.0
        derived["capabilities"]["depth"] = "metric_z"
        self.assertEqual(self.parent, original)

    def test_normal_case_changes_no_measurement_and_has_no_damage_label(self):
        derived, manifest = inject_case(self.parent, "normal")
        self.assertEqual(derived["frames"], self.parent["frames"])
        self.assertEqual(manifest["expected_codes"], [])
        self.assertEqual(manifest["edits"], [])

    def test_recovery_case_changes_state_without_claiming_damage(self):
        derived, manifest = inject_case(self.parent, "normal_recovery")
        self.assertNotEqual(derived["frames"], self.parent["frames"])
        self.assertEqual(manifest["expected_codes"], [])
        self.assertTrue(manifest["edits"])
        self.assertEqual(manifest["edits"][0]["fields"], ["state"])
        for original_row, modified_row in zip(self.parent["frames"], derived["frames"]):
            for field in ("timestamp", "frame_index", "action", "rgb_valid", "rgb_timestamp"):
                self.assertEqual(original_row[field], modified_row[field])
        values = [row["state"][0] for row in derived["frames"]]
        self.assertTrue(any(right < left for left, right in zip(values, values[1:])))
        self.assertEqual(audit_episode(derived)["alerts"], [])

    def test_time_edits_match_manifest_offsets_and_predeclared_anomaly(self):
        for kind, expected_interval in (("duplicate_time", 0.0), ("reverse_time", -0.1),
                                        ("time_gap", 0.5), ("subthreshold_gap", 0.12)):
            with self.subTest(kind=kind):
                derived, manifest = inject_case(self.parent, kind)
                edit = manifest["edits"][0]
                start = edit["row_start"]
                end = edit["row_end_exclusive"]
                self.assertEqual(derived["frames"][:start], self.parent["frames"][:start])
                self.assertAlmostEqual(derived["frames"][start]["timestamp"] - derived["frames"][start - 1]["timestamp"], expected_interval)
                self.assertEqual(edit["fields"], ["timestamp", "rgb_timestamp"])
                for index in range(start, end):
                    for field in edit["fields"]:
                        self.assertAlmostEqual(derived["frames"][index][field] - self.parent["frames"][index][field],
                                               edit["offset_in_declared_units"])
                    for field in ("frame_index", "state", "action", "rgb_valid"):
                        self.assertEqual(derived["frames"][index][field], self.parent["frames"][index][field])

    def test_frame_drop_actually_removes_one_original_row_and_has_two_labels(self):
        derived, manifest = inject_case(self.parent, "frame_drop")
        edit = manifest["edits"][0]
        removed_index = edit["removed_original_row"]
        self.assertEqual(edit["removed_frame_index"], self.parent["frames"][removed_index]["frame_index"])
        expected = deepcopy(self.parent["frames"])
        expected.pop(removed_index)
        self.assertEqual(derived["frames"], expected)
        self.assertEqual(len(derived["frames"]), len(self.parent["frames"]) - 1)
        self.assertEqual(manifest["expected_codes"], ["FRAME_GAP", "TIME_GAP"])

    def test_state_action_and_rgb_labels_correspond_to_actual_field_edits(self):
        for kind in ("state_invalid", "action_invalid", "state_shape", "rgb_missing", "missing_timestamp", "rgb_misaligned"):
            with self.subTest(kind=kind):
                derived, manifest = inject_case(self.parent, kind)
                edit = manifest["edits"][0]
                row_index = edit["row"]
                self.assertEqual(len(derived["frames"]), len(self.parent["frames"]))
                for index, (before, after) in enumerate(zip(self.parent["frames"], derived["frames"])):
                    if index != row_index:
                        self.assertEqual(after, before)
                    else:
                        actual_changed = {field for field in before if before[field] != after[field]}
                        self.assertEqual(actual_changed, set(edit["fields"]))
                row = derived["frames"][row_index]
                if kind in ("state_invalid", "action_invalid"):
                    vector_name = "state" if kind == "state_invalid" else "action"
                    self.assertIsNone(row[vector_name][edit["component"]])
                    self.assertEqual(len(row[vector_name]), derived[vector_name]["dimension"])
                elif kind == "state_shape":
                    self.assertEqual(len(row["state"]), derived["state"]["dimension"] - 1)
                elif kind == "rgb_missing":
                    self.assertIs(row["rgb_valid"], False)
                    self.assertIsNone(row["rgb_timestamp"])
                elif kind == "missing_timestamp":
                    self.assertIsNone(row["timestamp"])
                else:
                    self.assertAlmostEqual(row["rgb_timestamp"] - self.parent["frames"][row_index]["rgb_timestamp"], 0.01)

    def test_millisecond_injection_keeps_declared_units_and_equivalent_weak_gap(self):
        parent_ms = deepcopy(self.parent)
        parent_ms["timestamp_unit"] = "ms"
        for row in parent_ms["frames"]:
            row["timestamp"] *= 1000
            row["rgb_timestamp"] *= 1000
        derived, manifest = inject_case(parent_ms, "subthreshold_gap")
        start = manifest["edits"][0]["row_start"]
        self.assertAlmostEqual(manifest["edits"][0]["offset_in_declared_units"], 20.0)
        self.assertAlmostEqual(derived["frames"][start]["timestamp"] - derived["frames"][start - 1]["timestamp"], 120.0)
        self.assertEqual(manifest["expected_codes"], ["TIME_GAP"])

    def test_injection_rejects_unsupported_case_real_source_and_short_parent(self):
        with self.assertRaises(ValueError):
            inject_case(self.parent, "unsupported")
        real = deepcopy(self.parent)
        real["source_type"] = "real"
        with self.assertRaises(ValueError):
            inject_case(real, "state_invalid")
        short = deepcopy(self.parent)
        short["frames"] = short["frames"][:7]
        with self.assertRaises(ValueError):
            inject_case(short, "state_invalid")


class BenchmarkEvaluationTests(unittest.TestCase):
    def test_benchmark_preserves_parent_group_isolation_and_accounts_for_all_78_cases(self):
        parents = make_synthetic_parents()
        before = deepcopy(parents)
        episodes, manifests, predictions, metrics = run_benchmark(parents, QCConfig())
        self.assertEqual(parents, before)
        self.assertEqual((len(episodes), len(manifests), len(predictions)), (78, 78, 78))
        self.assertEqual(len({row["episode_id"] for row in episodes}), 78)
        self.assertEqual({row["episode_id"] for row in episodes}, {row["case_id"] for row in manifests})
        self.assertEqual({row["episode_id"] for row in predictions}, {row["case_id"] for row in manifests})
        self.assertIsNone(verify_split_isolation(episodes))
        self.assertEqual(Counter(row["split"] for row in manifests), {"development": 26, "validation": 26, "test": 26})
        self.assertEqual(metrics["splits"]["all"]["cases"], 78)
        self.assertIsNone(metrics["real_anomaly_metrics"])

    def test_weak_gap_is_an_intentional_default_false_negative(self):
        parent = make_synthetic_parents()[0]
        derived, manifest = inject_case(parent, "subthreshold_gap")
        report = audit_episode(derived, QCConfig(gap_factor=1.5))
        self.assertEqual(manifest["expected_codes"], ["TIME_GAP"])
        self.assertFalse(any(alert["code"] == "TIME_GAP" for alert in report["alerts"]))
        metric = evaluate_cases([report], [manifest])["splits"]["all"]["by_type"]["TIME_GAP"]
        self.assertEqual((metric["tp"], metric["fp"], metric["fn"], metric["tn"]), (0, 0, 1, 0))
        self.assertEqual(metric["recall"], 0.0)
        self.assertIsNone(metric["precision"])

    def test_detector_threshold_changes_predictions_without_relabeling_or_reinjecting_data(self):
        parents = [make_synthetic_parents()[0]]
        default_episodes, default_manifests, default_predictions, _ = run_benchmark(parents, QCConfig(gap_factor=1.5))
        sensitive_episodes, sensitive_manifests, sensitive_predictions, _ = run_benchmark(parents, QCConfig(gap_factor=1.1))
        self.assertEqual(default_episodes, sensitive_episodes)
        self.assertEqual(default_manifests, sensitive_manifests)
        weak_id = next(row["case_id"] for row in default_manifests if row["kind"] == "subthreshold_gap")
        default = next(row for row in default_predictions if row["episode_id"] == weak_id)
        sensitive = next(row for row in sensitive_predictions if row["episode_id"] == weak_id)
        self.assertFalse(any(alert["code"] == "TIME_GAP" for alert in default["alerts"]))
        self.assertTrue(any(alert["code"] == "TIME_GAP" for alert in sensitive["alerts"]))

    def test_repeated_alerts_are_collapsed_to_one_positive_per_case_and_type(self):
        manifests = [
            {"case_id": "damaged", "split": "test", "expected_codes": ["STATE_INVALID"]},
            {"case_id": "clean", "split": "test", "expected_codes": []},
        ]
        predictions = [
            {"episode_id": "damaged", "alerts": [{"code": "STATE_INVALID", "row_index": index} for index in range(20)]},
            {"episode_id": "clean", "alerts": [{"code": "STATE_INVALID", "row_index": index} for index in range(3)]},
        ]
        metrics = evaluate_cases(predictions, manifests)
        counts = metrics["splits"]["test"]["by_type"]["STATE_INVALID"]
        self.assertEqual((counts["tp"], counts["fp"], counts["fn"], counts["tn"]), (1, 1, 0, 0))
        self.assertEqual(counts["samples"], 2)
        self.assertEqual(counts["precision"], 0.5)
        self.assertEqual(counts["recall"], 1.0)
        self.assertEqual(metrics["splits"]["test"]["any_flag"]["samples"], 2)

    def test_prediction_and_manifest_ids_must_match_one_to_one(self):
        manifest = {"case_id": "one", "split": "test", "expected_codes": []}
        prediction = {"episode_id": "one", "alerts": []}
        cases = (
            ([], [manifest]),
            ([prediction], []),
            ([prediction, deepcopy(prediction)], [manifest]),
            ([prediction], [manifest, deepcopy(manifest)]),
            ([{"episode_id": "different", "alerts": []}], [manifest]),
        )
        for predictions, manifests in cases:
            with self.subTest(predictions=predictions, manifests=manifests):
                with self.assertRaises(ValueError):
                    evaluate_cases(predictions, manifests)

    def test_identity_join_is_independent_of_input_list_order(self):
        manifests = [
            {"case_id": "a", "split": "development", "expected_codes": ["TIME_GAP"]},
            {"case_id": "b", "split": "test", "expected_codes": []},
        ]
        predictions = [
            {"episode_id": "a", "alerts": [{"code": "TIME_GAP", "row_index": 1}]},
            {"episode_id": "b", "alerts": []},
        ]
        self.assertEqual(evaluate_cases(predictions, manifests), evaluate_cases(list(reversed(predictions)), list(reversed(manifests))))


class ConfusionCountTests(unittest.TestCase):
    def test_hand_calculated_confusion_matrix_has_all_four_outcomes(self):
        result = confusion_counts([True, True, False, False], [True, False, True, False])
        self.assertEqual((result["tp"], result["fp"], result["fn"], result["tn"]), (1, 1, 1, 1))
        self.assertEqual(result["samples"], 4)
        self.assertEqual(result["precision"], 0.5)
        self.assertEqual(result["recall"], 0.5)
        self.assertIsNone(result["precision_undefined_reason"])
        self.assertIsNone(result["recall_undefined_reason"])

    def test_no_predictions_keeps_precision_undefined_and_recall_zero(self):
        result = confusion_counts([True, False], [False, False])
        self.assertIsNone(result["precision"])
        self.assertEqual(result["precision_undefined_reason"], "no_predicted_positives")
        self.assertEqual(result["recall"], 0.0)
        self.assertIsNone(result["recall_undefined_reason"])

    def test_no_ground_truth_positives_keeps_recall_undefined(self):
        result = confusion_counts([False, False], [True, False])
        self.assertEqual(result["precision"], 0.0)
        self.assertIsNone(result["recall"])
        self.assertEqual(result["recall_undefined_reason"], "no_ground_truth_positives")

    def test_empty_or_all_negative_cases_do_not_report_perfect_scores(self):
        for truth, predictions in (([], []), ([False, False], [False, False])):
            with self.subTest(truth=truth):
                result = confusion_counts(truth, predictions)
                self.assertIsNone(result["precision"])
                self.assertIsNone(result["recall"])
                self.assertTrue(result["precision_undefined_reason"])
                self.assertTrue(result["recall_undefined_reason"])
                self.assertEqual(result["samples"], len(truth))

    def test_mismatched_lengths_and_nonboolean_labels_are_rejected(self):
        for truth, predictions in (([True], []), ([1], [True]), ([True], [0]),
                                   ([None], [False]), ([False], ["false"])):
            with self.subTest(truth=truth, predictions=predictions):
                with self.assertRaises(ValueError):
                    confusion_counts(truth, predictions)


if __name__ == "__main__":
    unittest.main(verbosity=2)
