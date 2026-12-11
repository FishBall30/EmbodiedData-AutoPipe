"""Independent synthetic checks for metadata and temporal data quality.

The fixture state is an uninterpreted vector, not robot XYZ or metric depth.
Passing these checks does not validate physical motion or real-data accuracy.
"""

from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from embodied_data.quality import (  # noqa: E402
    QCConfig,
    audit_episode,
    load_episode,
    split_group,
    validate_episode,
    verify_split_isolation,
)


def episode():
    return {
        "schema_version": 1,
        "episode_id": "synthetic-episode-001",
        "original_episode_id": "synthetic-original-001",
        "source_type": "synthetic",
        "source_revision": "test-fixture-v1",
        "group_id": "synthetic-group-001",
        "split": "development",
        "task": "Synthetic temporal contract check",
        "nominal_fps": 10,
        "timestamp_unit": "s",
        "state": {"dimension": 2, "unit": "unknown", "semantics": "uninterpreted_vector"},
        "action": {"dimension": 1, "unit": "unknown", "semantics": "uninterpreted_command"},
        "capabilities": {"rgb": True, "depth": "absent", "intrinsics": False,
                         "extrinsics": False, "mask": False},
        "frames": [
            {"frame_index": index, "timestamp": time, "state": [0.0, 0.0],
             "action": [0.0], "rgb_valid": True, "rgb_timestamp": time}
            for index, time in enumerate((0.0, 0.1, 0.2))
        ],
    }


class QualityContractTests(unittest.TestCase):
    @staticmethod
    def alerts(report, code):
        return [alert for alert in report["alerts"] if alert["code"] == code]

    def assert_rows(self, report, code, expected_rows):
        self.assertEqual([alert["row_index"] for alert in self.alerts(report, code)], expected_rows)

    def test_normal_episode_passes_available_checks_without_claiming_geometry(self):
        sample = episode()
        self.assertIsNone(validate_episode(sample))
        report = audit_episode(sample)
        self.assertEqual(report["episode_id"], sample["episode_id"])
        self.assertEqual(report["status"], "pass")
        self.assertEqual(report["alerts"], [])
        for name in ("timestamp", "state", "action", "rgb", "alignment"):
            with self.subTest(check=name):
                self.assertEqual(report["checks"][name]["status"], "pass")
        for name in ("metric_geometry", "mask_tracking"):
            self.assertEqual(report["checks"][name]["status"], "not_evaluable")
            self.assertTrue(report["checks"][name]["reason"])

    def test_empty_episode_is_not_evaluable_and_has_no_fabricated_alerts(self):
        sample = episode()
        sample["frames"] = []
        report = audit_episode(sample)
        self.assertEqual(report["status"], "not_evaluable")
        self.assertEqual(report["alerts"], [])

    def test_single_frame_has_no_pairwise_timestamp_faults(self):
        sample = episode()
        sample["frames"] = sample["frames"][:1]
        report = audit_episode(sample)
        for code in ("TIMESTAMP_DUPLICATE", "TIMESTAMP_REVERSED", "TIME_GAP", "FRAME_INDEX_ORDER", "FRAME_GAP"):
            self.assertEqual(self.alerts(report, code), [])

    def test_invalid_timestamps_are_flagged_instead_of_coerced(self):
        for value in (None, True, False, -0.1, float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=value):
                sample = episode()
                sample["frames"][1]["timestamp"] = value
                report = audit_episode(sample)
                self.assert_rows(report, "TIMESTAMP_INVALID", [1])
                self.assertEqual(report["status"], "flagged")
                self.assertEqual(report["checks"]["timestamp"]["status"], "flagged")

    def test_duplicate_timestamp_is_reported_at_the_second_row(self):
        sample = episode()
        sample["frames"][2]["timestamp"] = 0.1
        sample["frames"][2]["rgb_timestamp"] = 0.1
        report = audit_episode(sample)
        self.assert_rows(report, "TIMESTAMP_DUPLICATE", [2])
        self.assertEqual(self.alerts(report, "TIMESTAMP_REVERSED"), [])

    def test_reversed_timestamp_is_not_hidden_by_sorting(self):
        sample = episode()
        sample["frames"][2]["timestamp"] = 0.05
        sample["frames"][2]["rgb_timestamp"] = 0.05
        before = deepcopy(sample)
        report = audit_episode(sample)
        self.assert_rows(report, "TIMESTAMP_REVERSED", [2])
        self.assertEqual(sample, before)

    def test_time_gap_uses_fps_and_explicit_comparison_tolerance(self):
        for interval, expected_rows in ((0.15, []), (0.1500000005, []), (0.150000002, [1])):
            with self.subTest(interval=interval):
                sample = episode()
                sample["frames"] = sample["frames"][:2]
                sample["frames"][1]["timestamp"] = interval
                sample["frames"][1]["rgb_timestamp"] = interval
                self.assert_rows(audit_episode(sample, QCConfig(gap_factor=1.5)), "TIME_GAP", expected_rows)

    def test_millisecond_and_second_inputs_produce_same_temporal_alert_locations(self):
        seconds = episode()
        seconds["frames"][2].update(timestamp=0.4, rgb_timestamp=0.403)
        milliseconds = deepcopy(seconds)
        milliseconds["timestamp_unit"] = "ms"
        for frame in milliseconds["frames"]:
            frame["timestamp"] *= 1000
            frame["rgb_timestamp"] *= 1000
        second_report = audit_episode(seconds)
        millisecond_report = audit_episode(milliseconds)
        for code in ("TIME_GAP", "RGB_TIME_MISMATCH"):
            self.assert_rows(second_report, code, [2])
            self.assert_rows(millisecond_report, code, [2])

    def test_invalid_timestamp_breaks_neighbor_comparison_across_missing_row(self):
        sample = episode()
        sample["frames"][1]["timestamp"] = None
        sample["frames"][2].update(timestamp=10.0, rgb_timestamp=10.0)
        report = audit_episode(sample)
        self.assert_rows(report, "TIMESTAMP_INVALID", [1])
        for code in ("TIME_GAP", "TIMESTAMP_REVERSED", "TIMESTAMP_DUPLICATE"):
            self.assertEqual(self.alerts(report, code), [])

    def test_frame_index_is_strict_nonnegative_integer(self):
        for value in (None, True, False, -1, 1.0, "1"):
            with self.subTest(value=value):
                sample = episode()
                sample["frames"][1]["frame_index"] = value
                self.assert_rows(audit_episode(sample), "FRAME_INDEX_INVALID", [1])

    def test_frame_index_order_and_gaps_have_distinct_codes(self):
        for indices, order_rows, gap_rows in (((0, 0, 1), [1], []), ((1, 0, 1), [1], []), ((0, 2, 3), [], [1])):
            with self.subTest(indices=indices):
                sample = episode()
                for frame, index in zip(sample["frames"], indices):
                    frame["frame_index"] = index
                report = audit_episode(sample)
                self.assert_rows(report, "FRAME_INDEX_ORDER", order_rows)
                self.assert_rows(report, "FRAME_GAP", gap_rows)

    def test_invalid_frame_index_breaks_neighbor_comparison(self):
        sample = episode()
        sample["frames"][1]["frame_index"] = None
        sample["frames"][2]["frame_index"] = 100
        report = audit_episode(sample)
        self.assert_rows(report, "FRAME_INDEX_INVALID", [1])
        self.assertEqual(self.alerts(report, "FRAME_GAP"), [])
        self.assertEqual(self.alerts(report, "FRAME_INDEX_ORDER"), [])

    def test_known_vector_dimensions_distinguish_shape_and_invalid_values(self):
        for field, prefix, valid_length in (("state", "STATE", 2), ("action", "ACTION", 1)):
            for vector in (None, [], [0.0] * (valid_length + 1)):
                with self.subTest(field=field, vector=vector):
                    sample = episode()
                    sample["frames"][1][field] = vector
                    report = audit_episode(sample)
                    self.assert_rows(report, prefix + "_SHAPE", [1])
                    self.assertEqual(self.alerts(report, prefix + "_INVALID"), [])
            for bad_value in (None, True, float("nan"), float("inf")):
                with self.subTest(field=field, bad_value=bad_value):
                    sample = episode()
                    sample["frames"][1][field] = [bad_value] + [0.0] * (valid_length - 1)
                    report = audit_episode(sample)
                    self.assert_rows(report, prefix + "_INVALID", [1])
                    self.assertEqual(self.alerts(report, prefix + "_SHAPE"), [])

    def test_unknown_vector_dimension_is_not_treated_as_successful_validation(self):
        sample = episode()
        for field in ("state", "action"):
            sample[field]["dimension"] = None
            for frame in sample["frames"]:
                frame[field] = None
        report = audit_episode(sample)
        for field, prefix in (("state", "STATE"), ("action", "ACTION")):
            self.assertEqual(report["checks"][field]["status"], "not_evaluable")
            self.assertEqual(self.alerts(report, prefix + "_SHAPE"), [])
            self.assertEqual(self.alerts(report, prefix + "_INVALID"), [])

    def test_rgb_missing_and_unknown_are_different_outcomes(self):
        unknown = episode()
        unknown["frames"][1]["rgb_valid"] = None
        unknown_report = audit_episode(unknown)
        self.assertEqual(self.alerts(unknown_report, "RGB_MISSING"), [])
        self.assertEqual(unknown_report["checks"]["rgb"]["status"], "not_evaluable")
        missing = deepcopy(unknown)
        missing["frames"][2]["rgb_valid"] = False
        missing_report = audit_episode(missing)
        self.assert_rows(missing_report, "RGB_MISSING", [2])
        self.assertEqual(missing_report["checks"]["rgb"]["status"], "flagged")

    def test_disabled_rgb_is_not_evaluated_even_if_frame_flags_are_false(self):
        sample = episode()
        sample["capabilities"]["rgb"] = False
        for frame in sample["frames"]:
            frame["rgb_valid"] = False
            frame["rgb_timestamp"] = None
        report = audit_episode(sample)
        self.assertEqual(report["checks"]["rgb"]["status"], "not_evaluable")
        self.assertEqual(report["checks"]["alignment"]["status"], "not_evaluable")
        self.assertEqual(self.alerts(report, "RGB_MISSING"), [])

    def test_alignment_threshold_includes_explicit_numeric_tolerance(self):
        for delta, expected in ((0.002, []), (0.0020000005, []), (0.002000002, [0])):
            with self.subTest(delta=delta):
                sample = episode()
                sample["frames"][0]["rgb_timestamp"] = delta
                self.assert_rows(audit_episode(sample, QCConfig(alignment_tolerance_s=0.002)), "RGB_TIME_MISMATCH", expected)

    def test_missing_alignment_pairs_are_not_scored_as_aligned(self):
        sample = episode()
        for frame in sample["frames"]:
            frame["rgb_timestamp"] = None
        report = audit_episode(sample)
        self.assertEqual(report["checks"]["alignment"]["status"], "not_evaluable")
        self.assertEqual(self.alerts(report, "RGB_TIME_MISMATCH"), [])

    def test_declared_geometry_and_masks_do_not_enable_unimplemented_modules(self):
        sample = episode()
        sample["capabilities"].update(depth="metric_z", intrinsics=True, extrinsics=True, mask=True)
        report = audit_episode(sample)
        for check in ("metric_geometry", "mask_tracking"):
            self.assertEqual(report["checks"][check]["status"], "not_evaluable")
            self.assertTrue(report["checks"][check]["reason"])

    def test_long_static_and_finite_recovery_vectors_are_not_physical_faults(self):
        for vector_mode in ("static", "recovery"):
            with self.subTest(mode=vector_mode):
                sample = episode()
                template = sample["frames"][0]
                frames = []
                for index in range(100):
                    frame = deepcopy(template)
                    time = index / 10
                    frame.update(frame_index=index, timestamp=time, rgb_timestamp=time)
                    if vector_mode == "recovery":
                        frame["state"] = [float(index if index < 50 else 100 - index), 0.0]
                    frames.append(frame)
                sample["frames"] = frames
                report = audit_episode(sample)
                self.assertEqual(report["alerts"], [])
                self.assertEqual(report["status"], "pass")

    def test_audit_preserves_original_frame_order_and_measurements(self):
        sample = episode()
        sample["frames"][1].update(frame_index=2, timestamp=0.2, rgb_timestamp=0.2)
        sample["frames"][2].update(frame_index=1, timestamp=0.1, rgb_timestamp=0.1, state=None)
        before = deepcopy(sample)
        audit_episode(sample)
        self.assertEqual(sample, before)


class MetadataAndLoadingTests(unittest.TestCase):
    def test_required_episode_and_frame_fields_cannot_be_silently_defaulted(self):
        for field in episode():
            with self.subTest(missing=field):
                sample = episode()
                del sample[field]
                with self.assertRaises(ValueError):
                    validate_episode(sample)
        for field in episode()["frames"][0]:
            with self.subTest(missing_frame_field=field):
                sample = episode()
                del sample["frames"][0][field]
                with self.assertRaises(ValueError):
                    validate_episode(sample)

    def test_unknown_metadata_keys_are_rejected(self):
        for section in (None, "state", "action", "capabilities"):
            with self.subTest(section=section):
                sample = episode()
                destination = sample if section is None else sample[section]
                destination["invented_default"] = True
                with self.assertRaises(ValueError):
                    validate_episode(sample)

    def test_metadata_types_and_enums_are_strict(self):
        changes = (
            ("schema_version", True), ("schema_version", 1.0), ("schema_version", 2),
            ("episode_id", None), ("source_type", "unknown"), ("source_revision", None),
            ("split", "train"), ("task", True), ("timestamp_unit", "seconds"),
            ("nominal_fps", True), ("nominal_fps", 0), ("nominal_fps", -1),
            ("nominal_fps", float("nan")), ("nominal_fps", float("inf")),
            ("frames", {}),
        )
        for field, value in changes:
            with self.subTest(field=field, value=value):
                sample = episode()
                sample[field] = value
                with self.assertRaises(ValueError):
                    validate_episode(sample)

    def test_nested_metadata_rejects_implicit_numeric_boolean_coercion(self):
        changes = (
            ("state", "dimension", True), ("action", "dimension", 1.0),
            ("state", "unit", None), ("action", "semantics", None),
            ("capabilities", "rgb", 1), ("capabilities", "intrinsics", 0),
            ("capabilities", "extrinsics", None), ("capabilities", "mask", "false"),
            ("capabilities", "depth", "meters"),
        )
        for section, field, value in changes:
            with self.subTest(section=section, field=field, value=value):
                sample = episode()
                sample[section][field] = value
                with self.assertRaises(ValueError):
                    validate_episode(sample)

    def test_null_task_and_declared_source_types_are_accepted(self):
        for source_type in ("real", "simulation", "synthetic"):
            with self.subTest(source_type=source_type):
                sample = episode()
                sample["source_type"] = source_type
                sample["task"] = None
                self.assertIsNone(validate_episode(sample))

    def test_json_loader_preserves_null_measurements_for_auditing(self):
        sample = episode()
        sample["frames"][1]["timestamp"] = None
        with TemporaryDirectory() as directory:
            path = Path(directory) / "episode.json"
            path.write_text(json.dumps(sample), encoding="utf-8")
            loaded = load_episode(path)
        self.assertEqual(loaded, sample)
        self.assertEqual(loaded["source_type"], "synthetic")
        report = audit_episode(loaded)
        self.assertTrue(any(alert["code"] == "TIMESTAMP_INVALID" for alert in report["alerts"]))

    def test_json_loader_rejects_nonstandard_nonfinite_constants(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "episode.json"
            for value in (float("nan"), float("inf"), -float("inf")):
                with self.subTest(value=value):
                    sample = episode()
                    sample["frames"][1]["timestamp"] = value
                    path.write_text(json.dumps(sample, allow_nan=True), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        load_episode(path)


class EpisodeSplitIsolationTests(unittest.TestCase):
    def test_group_hash_assignment_matches_independent_golden_examples(self):
        # SHA256 integer modulo 10 for seed 7: a=3, e=6, i=7, n=9.
        expected = {"group-a": "development", "group-e": "validation",
                    "group-i": "validation", "group-n": "test"}
        for group, split in expected.items():
            with self.subTest(group=group):
                self.assertEqual(split_group(group, seed=7), split)

    def test_derived_episodes_with_same_origin_and_same_split_are_accepted(self):
        first = episode()
        second = deepcopy(first)
        second["episode_id"] = "synthetic-episode-derived"
        self.assertIsNone(verify_split_isolation([first, second]))

    def test_same_original_cannot_cross_split_even_if_group_changes(self):
        first = episode()
        second = deepcopy(first)
        second.update(episode_id="synthetic-episode-derived", group_id="different-group", split="test")
        with self.assertRaises(ValueError):
            verify_split_isolation([first, second])

    def test_same_group_cannot_cross_split_even_if_original_changes(self):
        first = episode()
        second = deepcopy(first)
        second.update(episode_id="synthetic-episode-002", original_episode_id="synthetic-original-002", split="validation")
        with self.assertRaises(ValueError):
            verify_split_isolation([first, second])

    def test_duplicate_episode_id_is_rejected_even_with_same_split(self):
        first = episode()
        with self.assertRaises(ValueError):
            verify_split_isolation([first, deepcopy(first)])

    def test_distinct_groups_and_origins_can_occupy_different_splits(self):
        first = episode()
        second = deepcopy(first)
        second.update(episode_id="synthetic-episode-002", original_episode_id="synthetic-original-002",
                      group_id="synthetic-group-002", split="test")
        before = deepcopy([first, second])
        self.assertIsNone(verify_split_isolation([first, second]))
        self.assertEqual([first, second], before)


if __name__ == "__main__":
    unittest.main(verbosity=2)
