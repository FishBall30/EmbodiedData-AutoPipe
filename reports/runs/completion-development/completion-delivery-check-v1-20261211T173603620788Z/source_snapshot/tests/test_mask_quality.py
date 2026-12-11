"""Independent hand-calculated contracts for 2D mask review signals only."""

from copy import deepcopy
import json
import math
from pathlib import Path
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from embodied_data.mask_quality import (  # noqa: E402
    MaskQCConfig, audit_tracks, decode_mask, encode_mask,
)


def mask(width, height, pixels):
    occupied = set(pixels)
    return [[(x, y) in occupied for x in range(width)] for y in range(height)]


def frame(index, time, objects, width=4, height=3):
    return {"frame_index": index, "timestamp": time, "width": width, "height": height,
            "objects": [{"object_id": identity, "mask": encode_mask(mask(width, height, pixels))}
                        for identity, pixels in objects.items()]}


def quiet(**overrides):
    values = {"min_area_pixels": 1, "max_area_ratio": 4,
              "min_adjacent_iou": 0, "max_centroid_speed_diagonals_s": 1e12,
              "max_overlap_iou": 1}
    values.update(overrides)
    return MaskQCConfig(**values)


class RunLengthEncodingTests(unittest.TestCase):
    def test_hand_calculated_zero_first_row_major_runs(self):
        rows = [[False, True, True], [True, False, False]]
        self.assertEqual(encode_mask(rows), {"size": [2, 3], "counts": [1, 3, 2]})
        self.assertEqual(decode_mask({"size": [2, 3], "counts": [1, 3, 2]}), rows)

    def test_all_foreground_background_and_alternating_masks(self):
        for rows, counts in (([[True, True], [True, True]], [0, 4]),
                             ([[False, False], [False, False]], [4]),
                             ([[True, False], [True, False]], [0, 1, 1, 1, 1])):
            with self.subTest(rows=rows):
                self.assertEqual(encode_mask(rows), {"size": [2, 2], "counts": counts})
                self.assertEqual(decode_mask({"size": [2, 2], "counts": counts}), rows)

    def test_nonnegative_zero_runs_preserve_alternation(self):
        self.assertEqual(decode_mask({"size": [2, 2], "counts": [0, 0, 4]}),
                         [[False, False], [False, False]])

    def test_round_trip_and_returned_rows_are_independent(self):
        rows = [[True, False], [False, True]]
        before = deepcopy(rows)
        encoded = encode_mask(rows)
        encoded_before = deepcopy(encoded)
        decoded = decode_mask(encoded)
        decoded[0][0] = False
        self.assertEqual(rows, before)
        self.assertEqual(encoded, encoded_before)
        self.assertTrue(decoded[1][1])

    def test_encode_rejects_nonrectangular_and_nonboolean_pixels(self):
        for rows in (None, [], [[]], [[True], []], ((True,),), [[1]], [[0.0]], [[None]], [["true"]]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                encode_mask(rows)

    def test_decode_rejects_invalid_shapes_and_unknown_fields(self):
        examples = (None, {}, {"size": [1, 1], "counts": [1], "extra": 0},
                    {"size": [1], "counts": [1]}, {"size": (1, 1), "counts": [1]},
                    {"size": [True, 1], "counts": [1]}, {"size": [1.0, 1], "counts": [1]},
                    {"size": [0, 1], "counts": [0]}, {"size": [-1, 1], "counts": [1]},
                    {"size": [2049, 1], "counts": [2049]},
                    {"size": [10**1000, 1], "counts": [1]})
        for rle in examples:
            with self.subTest(rle=rle), self.assertRaises(ValueError):
                decode_mask(rle)

    def test_decode_rejects_bad_counts_without_numeric_coercion(self):
        for counts in (None, [], (4,), [True, 3], [-1, 5], [1.0, 3], [None],
                       [float("nan")], [float("inf")], [3], [5], [10**1000], [0] * 10 + [4]):
            with self.subTest(counts=counts), self.assertRaises(ValueError):
                decode_mask({"size": [2, 2], "counts": counts})

    def test_maximum_side_is_supported_without_expanding_huge_fixture(self):
        row = [[False] * 2048]
        self.assertEqual(decode_mask(encode_mask(row)), row)
        self.assertEqual(encode_mask(row)["counts"], [2048])
        with self.assertRaises(ValueError):
            encode_mask([[False] * 2049])


class MaskMeasurementTests(unittest.TestCase):
    def test_hand_calculated_area_pixel_center_centroid_and_half_open_box(self):
        sample = frame(7, 1.0, {9: [(1, 0), (2, 0), (0, 1)]}, width=3, height=2)
        row = audit_tracks([sample], quiet())["records"][0]
        self.assertEqual(row["area"], 3)
        self.assertAlmostEqual(row["centroid_xy"][0], 1.5)
        self.assertAlmostEqual(row["centroid_xy"][1], 5 / 6)
        self.assertEqual(row["bbox_xyxy"], [0, 0, 3, 2])
        self.assertEqual(row["temporal_status"], "not_evaluable")
        self.assertEqual(row["temporal_reason"], "first_frame")
        self.assertIsNone(row["previous_iou"])

    def test_rle_run_crossing_rows_has_correct_centroid_and_bounds(self):
        sample = frame(0, 0, {1: []}, width=3, height=3)
        sample["objects"][0]["mask"] = {"size": [3, 3], "counts": [2, 5, 2]}
        row = audit_tracks([sample], quiet())["records"][0]
        self.assertEqual(row["area"], 5)
        self.assertEqual(row["centroid_xy"], [1.5, 1.5])
        self.assertEqual(row["bbox_xyxy"], [0, 0, 3, 3])

    def test_maximum_pixel_count_is_measured_without_expanding_rle(self):
        sample = {"frame_index": 0, "timestamp": 0, "height": 2048, "width": 2048,
                  "objects": [{"object_id": 1, "mask": {"size": [2048, 2048],
                                                            "counts": [0, 4_194_304]}}]}
        row = audit_tracks([sample], quiet())["records"][0]
        self.assertEqual(row["area"], 4_194_304)
        self.assertEqual(row["centroid_xy"], [1024.0, 1024.0])
        self.assertEqual(row["bbox_xyxy"], [0, 0, 2048, 2048])

    def test_empty_masks_preserve_null_geometry_and_do_not_claim_bad_accuracy(self):
        report = audit_tracks([frame(0, 0, {1: []})])
        row = report["records"][0]
        self.assertEqual(row["area"], 0)
        self.assertIsNone(row["centroid_xy"])
        self.assertIsNone(row["bbox_xyxy"])
        self.assertEqual(row["flags"], ["empty_mask"])
        self.assertEqual(report["summary"]["ground_truth"], "unknown")
        self.assertIsNone(report["summary"]["segmentation_accuracy"])
        self.assertIsNone(report["summary"]["robot_task_success"])

    def test_small_area_is_strictly_less_than_threshold(self):
        for pixels, expected in (([(0, 0)] * 1, ["small_mask"]),
                                 ([(0, 0), (1, 0)], [])):
            with self.subTest(pixels=pixels):
                row = audit_tracks([frame(0, 0, {1: pixels})], quiet(min_area_pixels=2))["records"][0]
                self.assertEqual(row["flags"], expected)

    def test_iou_and_symmetric_area_ratio_have_independent_hand_answers(self):
        # A = {0,1}, B = {1,2,3}: intersection 1, union 4, ratio 3/2.
        samples = [frame(0, 0, {1: [(0, 0), (1, 0)]}),
                   frame(1, 1, {1: [(1, 0), (2, 0), (3, 0)]})]
        row = audit_tracks(samples, quiet())["records"][1]
        self.assertEqual(row["previous_iou"], 0.25)
        self.assertEqual(row["area_ratio"], 1.5)
        reverse = [deepcopy(samples[1]), deepcopy(samples[0])]
        reverse[0].update(frame_index=0, timestamp=0)
        reverse[1].update(frame_index=1, timestamp=1)
        self.assertEqual(audit_tracks(reverse, quiet())["records"][1]["area_ratio"], 1.5)

    def test_iou_and_area_ratio_threshold_equality_do_not_flag(self):
        samples = [frame(0, 0, {1: [(0, 0), (1, 0)]}),
                   frame(1, 1, {1: [(1, 0), (2, 0), (3, 0)]})]
        equal = audit_tracks(samples, quiet(max_area_ratio=1.5, min_adjacent_iou=0.25))["records"][1]
        self.assertNotIn("area_change", equal["flags"])
        self.assertNotIn("low_adjacent_iou", equal["flags"])
        exceeded = audit_tracks(samples, quiet(max_area_ratio=1.49, min_adjacent_iou=0.251))["records"][1]
        self.assertIn("area_change", exceeded["flags"])
        self.assertIn("low_adjacent_iou", exceeded["flags"])

    def test_speed_uses_actual_elapsed_seconds_and_image_diagonal(self):
        # 4x3 image has diagonal 5. One-pixel shift / .25s = 4 px/s = .8 diag/s.
        first = frame(10, 2, {1: [(0, 0)]})
        fast = frame(20, 2.25, {1: [(1, 0)]})
        slow = frame(20, 3, {1: [(1, 0)]})
        fast_row = audit_tracks([first, fast], quiet(max_centroid_speed_diagonals_s=0.5))["records"][1]
        slow_row = audit_tracks([first, slow], quiet(max_centroid_speed_diagonals_s=0.5))["records"][1]
        self.assertEqual(fast_row["centroid_speed_px_s"], 4)
        self.assertEqual(fast_row["centroid_speed_diagonals_s"], 0.8)
        self.assertEqual(slow_row["centroid_speed_px_s"], 1)
        self.assertEqual(slow_row["centroid_speed_diagonals_s"], 0.2)
        self.assertIn("high_centroid_speed", fast_row["flags"])
        self.assertNotIn("high_centroid_speed", slow_row["flags"])

    def test_speed_threshold_equality_does_not_flag(self):
        samples = [frame(0, 0, {1: [(0, 0)]}), frame(1, 1, {1: [(1, 0)]})]
        row = audit_tracks(samples, quiet(max_centroid_speed_diagonals_s=0.2))["records"][1]
        self.assertNotIn("high_centroid_speed", row["flags"])
        row = audit_tracks(samples, quiet(max_centroid_speed_diagonals_s=0.199))["records"][1]
        self.assertIn("high_centroid_speed", row["flags"])

    def test_missing_or_invalid_timestamp_is_not_fixed_fps_and_breaks_pairs(self):
        for invalid in (None, True, False, -1, "0.5", float("nan"), float("inf"), 10**1000):
            with self.subTest(invalid=invalid):
                samples = [frame(0, 0, {1: [(0, 0)]}), frame(1, invalid, {1: [(1, 0)]}),
                           frame(2, 2, {1: [(2, 0)]}), frame(3, 3, {1: [(3, 0)]})]
                report = audit_tracks(samples, quiet())
                for row in report["records"][1:3]:
                    self.assertEqual(row["temporal_status"], "not_evaluable")
                    self.assertEqual(row["temporal_reason"], "missing_or_invalid_timestamp")
                    self.assertIsNone(row["centroid_speed_px_s"])
                    self.assertIsNone(row["previous_iou"])
                self.assertIsNone(report["records"][1]["timestamp"])
                self.assertEqual(report["records"][3]["temporal_status"], "evaluated")
                json.dumps(report, allow_nan=False)

    def test_duplicate_and_reversed_times_are_not_evaluable(self):
        for second_time in (1, 0.5):
            with self.subTest(time=second_time):
                samples = [frame(0, 1, {1: [(0, 0)]}), frame(1, second_time, {1: [(1, 0)]})]
                row = audit_tracks(samples, quiet())["records"][1]
                self.assertEqual(row["temporal_status"], "not_evaluable")
                self.assertEqual(row["temporal_reason"], "non_increasing_timestamp")
                self.assertIsNone(row["centroid_speed_px_s"])

    def test_overflow_from_tiny_valid_dt_is_unknown_not_infinity(self):
        samples = [frame(0, 0, {1: [(0, 0)]}), frame(1, 5e-324, {1: [(1, 0)]})]
        report = audit_tracks(samples, quiet())
        row = report["records"][1]
        self.assertEqual(row["temporal_status"], "not_evaluable")
        self.assertEqual(row["temporal_reason"], "nonfinite_derived_speed")
        self.assertIsNone(row["centroid_speed_px_s"])
        self.assertIsNone(row["centroid_speed_diagonals_s"])
        self.assertEqual(row["previous_iou"], 0)
        self.assertEqual(report["summary"]["checks"]["centroid_speed"], {"evaluated": 0, "not_evaluable": 2})
        json.dumps(report, allow_nan=False)

    def test_empty_mask_and_reappearance_do_not_bridge_missing_geometry(self):
        samples = [frame(0, 0, {1: [(0, 0)]}), frame(1, 1, {1: []}),
                   frame(2, 2, {1: [(2, 0)]}), frame(3, 3, {1: [(3, 0)]})]
        rows = audit_tracks(samples, quiet())["records"]
        for row in rows[1:3]:
            self.assertIsNone(row["previous_iou"])
            self.assertIsNone(row["centroid_speed_px_s"])
            self.assertEqual(row["temporal_reason"], "empty_current_or_previous_mask")
        self.assertEqual(rows[1]["flags"], ["empty_mask"])
        self.assertEqual(rows[3]["centroid_speed_px_s"], 1)

    def test_two_empty_masks_have_no_artificial_perfect_iou(self):
        rows = audit_tracks([frame(0, 0, {1: []}), frame(1, 1, {1: []})], quiet())["records"]
        self.assertIsNone(rows[1]["previous_iou"])
        self.assertIsNone(rows[1]["area_ratio"])

    def test_overlap_counts_unordered_pairs_and_flags_both_objects(self):
        sample = frame(0, 0, {1: [(0, 0), (1, 0)], 2: [(1, 0), (2, 0)]})
        report = audit_tracks([sample], quiet(max_overlap_iou=0.3))
        self.assertEqual(report["summary"]["checks"]["overlap"], {"evaluated": 1, "not_evaluable": 0})
        self.assertEqual(report["summary"]["flags_count"]["object_overlap"], 2)
        for row in report["records"]:
            self.assertAlmostEqual(row["overlaps"][0]["iou"], 1 / 3)
            self.assertEqual(row["flags"], ["object_overlap"])
        equal = audit_tracks([sample], quiet(max_overlap_iou=1 / 3))
        self.assertEqual(equal["summary"]["flags_count"]["object_overlap"], 0)

    def test_multiple_overlap_neighbors_flag_once_per_object(self):
        sample = frame(0, 0, {1: [(0, 0)], 2: [(0, 0)], 3: [(0, 0)]})
        report = audit_tracks([sample], quiet(max_overlap_iou=0.2))
        self.assertEqual(report["summary"]["checks"]["overlap"]["evaluated"], 3)
        self.assertEqual(report["summary"]["flags_count"]["object_overlap"], 3)
        self.assertTrue(all(len(row["overlaps"]) == 2 for row in report["records"]))

    def test_empty_overlap_is_unknown_and_does_not_claim_disjointness(self):
        sample = frame(0, 0, {1: [], 2: [(0, 0)]})
        report = audit_tracks([sample], quiet())
        self.assertEqual(report["summary"]["checks"]["overlap"], {"evaluated": 0, "not_evaluable": 1})
        self.assertTrue(all(row["overlaps"] == [] for row in report["records"]))

    def test_static_and_backtracking_motion_does_not_invent_task_failure(self):
        samples = [frame(i, i, {1: [(x, 0)]}) for i, x in enumerate((0, 0, 1, 0))]
        report = audit_tracks(samples, quiet())
        self.assertEqual(report["summary"]["review_candidate_records"], 0)
        self.assertIsNone(report["summary"]["robot_task_success"])

    def test_input_is_unchanged_and_mutating_result_does_not_pollute_it(self):
        samples = [frame(0, 0, {2: [(1, 0)], 1: [(0, 0)]}),
                   frame(5, 1, {1: [(1, 0)], 2: [(2, 0)]})]
        before = deepcopy(samples)
        report = audit_tracks(samples, quiet())
        self.assertEqual(samples, before)
        self.assertEqual([row["object_id"] for row in report["records"]], [1, 2, 1, 2])
        report["records"][0]["centroid_xy"][0] = 999
        report["records"][0]["flags"].append("invented")
        self.assertEqual(samples, before)


class TrackValidationTests(unittest.TestCase):
    def test_empty_sequence_has_zero_counts_and_unknown_accuracy(self):
        report = audit_tracks([])
        self.assertEqual(report["records"], [])
        self.assertEqual(report["summary"]["frame_count"], 0)
        self.assertEqual(report["summary"]["object_count"], 0)
        self.assertEqual(report["summary"]["record_count"], 0)
        self.assertIsNone(report["summary"]["segmentation_accuracy"])

    def test_duplicate_object_ids_and_changed_identity_sets_are_rejected(self):
        first = frame(0, 0, {1: [(0, 0)]})
        duplicate = deepcopy(first)
        duplicate["objects"].append(deepcopy(duplicate["objects"][0]))
        with self.assertRaises(ValueError):
            audit_tracks([duplicate])
        for second in (frame(1, 1, {2: [(0, 0)]}), frame(1, 1, {1: [(0, 0)], 2: []})):
            with self.subTest(second=second), self.assertRaises(ValueError):
                audit_tracks([first, second])

    def test_object_ids_are_positive_strict_integers(self):
        for identity in (0, -1, True, 1.0, "1", None, 2**63):
            with self.subTest(identity=identity):
                sample = frame(0, 0, {1: []})
                sample["objects"][0]["object_id"] = identity
                with self.assertRaises(ValueError):
                    audit_tracks([sample])

    def test_frame_index_must_increase_without_sorting_or_repair(self):
        for index in (0, -1, True, 0.5, None, 2**63):
            with self.subTest(index=index):
                first, second = frame(0, 0, {1: []}), frame(1, 1, {1: []})
                second["frame_index"] = index
                with self.assertRaises(ValueError):
                    audit_tracks([first, second])

    def test_frame_resolution_and_mask_dimensions_must_agree(self):
        first = frame(0, 0, {1: []})
        second = frame(1, 1, {1: []}, width=5)
        with self.assertRaises(ValueError):
            audit_tracks([first, second])
        first["objects"][0]["mask"] = {"size": [2, 3], "counts": [6]}
        with self.assertRaises(ValueError):
            audit_tracks([first])

    def test_frame_and_object_fields_are_strict(self):
        original = frame(0, 0, {1: []})
        malformed = []
        for key in original:
            sample = deepcopy(original)
            del sample[key]
            malformed.append(sample)
        for value in ([], None, [None], [dict(original["objects"][0], extra=1)]):
            sample = deepcopy(original)
            sample["objects"] = value
            malformed.append(sample)
        malformed.append(dict(original, extra=1))
        for sample in malformed:
            with self.subTest(sample=sample), self.assertRaises(ValueError):
                audit_tracks([sample])
        for samples in (None, {}, (), [None]):
            with self.subTest(samples=samples), self.assertRaises(ValueError):
                audit_tracks(samples)

    def test_config_rejects_bool_nonfinite_and_unsupported_bounds(self):
        invalid = {"min_area_pixels": (True, 0, -1, 1.0, 4_194_305),
                   "max_area_ratio": (True, 0.9, float("nan"), float("inf"), 10**1000),
                   "min_adjacent_iou": (False, -0.1, 1.1, float("nan")),
                   "max_overlap_iou": (True, -0.1, 1.1, None),
                   "max_centroid_speed_diagonals_s": (True, -1, float("inf"), "0.5")}
        for name, values in invalid.items():
            for value in values:
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    MaskQCConfig(**{name: value})
        with self.assertRaises(ValueError):
            audit_tracks([], {})


if __name__ == "__main__":
    unittest.main(verbosity=2)
