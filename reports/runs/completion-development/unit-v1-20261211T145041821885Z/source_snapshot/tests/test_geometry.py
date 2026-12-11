"""Independent analytic checks for metric camera geometry, not sensor accuracy."""
from copy import deepcopy
import json
import math
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from embodied_data.geometry import (  # noqa: E402
    COORDINATE_FRAME, backproject, depth_metrics, make_synthetic_geometry_benchmark,
    project, validate_calibration,
)


def camera(width=3, height=3):
    return {"camera_model": "pinhole", "width": width, "height": height,
            "K": [[2, 0, 1], [0, 2, 1], [0, 0, 1]], "distortion_model": "none",
            "pixel_convention": "integer_center", "coordinate_frame": COORDINATE_FRAME}


def depth(values):
    return {"kind": "metric_depth", "unit": "m", "values": values}


def truth(values):
    return {**depth(values), "provenance": {"independent": True,
            "method": "synthetic_geometry", "identifier": "test-analytic-plane-v1"}}


class CalibrationTests(unittest.TestCase):
    def test_calibration_copy_and_no_mutation(self):
        original = camera()
        before = deepcopy(original)
        normalized = validate_calibration(original)
        self.assertEqual(normalized, before)
        normalized["K"][0][0] = 17
        self.assertEqual(original, before)

    def test_absent_extra_fields_and_boolean_dimensions_rejected(self):
        malformed = [None, {}, [], {**camera(), "width": True},
                     {**camera(), "height": 3.0}, {**camera(), "width": 0},
                     {**camera(), "height": 2049}, {**camera(), "assumed": True}]
        for field in camera():
            incomplete = camera()
            incomplete.pop(field)
            malformed.append(incomplete)
        for value in malformed:
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_calibration(value)

    def test_k_requires_finite_positive_zero_skew_pinhole_matrix(self):
        matrices = [None, [2, 2, 1], [[2, 0], [0, 2]],
                    [[2, 0, 1], [0, 2, 1], [0, 1]],
                    [[True, 0, 1], [0, 2, 1], [0, 0, 1]],
                    [[2, 0, 1], [0, 0, 1], [0, 0, 1]],
                    [[-2, 0, 1], [0, 2, 1], [0, 0, 1]],
                    [[2, .1, 1], [0, 2, 1], [0, 0, 1]],
                    [[2, 0, 1], [.1, 2, 1], [0, 0, 1]],
                    [[2, 0, 1], [0, 2, 1], [0, 0, 2]],
                    [[2, 0, float("nan")], [0, 2, 1], [0, 0, 1]],
                    [[float("inf"), 0, 1], [0, 2, 1], [0, 0, 1]],
                    np.eye(3, dtype=bool), np.eye(3, dtype=complex)]
        for value in matrices:
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_calibration({**camera(), "K": value})

    def test_wrong_coordinate_distortion_and_pixel_conventions_rejected(self):
        for key, value in (("camera_model", "fisheye"), ("distortion_model", "unknown"),
                           ("pixel_convention", "half_pixel"), ("coordinate_frame", "world")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_calibration({**camera(), key: value})


class BackprojectionTests(unittest.TestCase):
    def test_independent_hand_z2_plane(self):
        result = backproject(depth([[2, 2, 2], [2, 2, 2], [2, 2, 2]]), camera())
        expected = [[-1, -1, 2], [0, -1, 2], [1, -1, 2],
                    [-1, 0, 2], [0, 0, 2], [1, 0, 2],
                    [-1, 1, 2], [0, 1, 2], [1, 1, 2]]
        np.testing.assert_array_equal(result["points_xyz_m"], expected)
        np.testing.assert_array_equal(result["pixels_uv"],
            [[0, 0], [1, 0], [2, 0], [0, 1], [1, 1], [2, 1], [0, 2], [1, 2], [2, 2]])
        np.testing.assert_allclose(result["stats"]["centroid_xyz_m"], [0., 0., 2.], atol=1e-12, rtol=0)
        self.assertEqual(result["stats"]["bounds_min_xyz_m"], [-1., -1., 2.])
        self.assertEqual(result["stats"]["bounds_max_xyz_m"], [1., 1., 2.])
        self.assertEqual(result["stats"]["depth_mean_m"], 2.)
        self.assertEqual(result["coordinate_frame"], COORDINATE_FRAME)

    def test_independent_off_axis_z_is_not_ray_distance(self):
        calibration = {**camera(2, 2), "K": [[4, 0, 0], [0, 2, 0], [0, 0, 1]]}
        result = backproject(depth([[2, 4], [6, 8]]), calibration)
        np.testing.assert_array_equal(result["points_xyz_m"],
                                      [[0, 0, 2], [1, 0, 4], [0, 3, 6], [2, 4, 8]])
        self.assertNotEqual(float(np.linalg.norm(result["points_xyz_m"][-1])), 8.)

    def test_invalid_values_excluded_and_disjoint_counts(self):
        values = [[0, float("nan"), float("inf")], [float("-inf"), 2, 3]]
        result = backproject(depth(values), camera(3, 2))
        stats = result["stats"]
        self.assertEqual(stats["point_count"], 2)
        self.assertEqual(stats["invalid_counts"], {"zero": 1, "nan": 1,
                         "positive_infinity": 1, "negative_infinity": 1})
        self.assertEqual(stats["excluded_selected_invalid_pixels"], 4)
        self.assertEqual(sum(stats["invalid_counts"].values()) + stats["valid_depth_pixels"], 6)
        np.testing.assert_array_equal(result["pixels_uv"], [[1, 1], [2, 1]])
        self.assertTrue(np.isfinite(result["points_xyz_m"]).all())

    def test_mask_and_invalid_counts_have_explicit_denominators(self):
        values = depth([[0, 2], [float("nan"), 4]])
        result = backproject(values, camera(2, 2), [[False, True], [True, False]])
        self.assertEqual(result["stats"]["selected_pixels"], 2)
        self.assertEqual(result["stats"]["masked_out_pixels"], 2)
        self.assertEqual(result["stats"]["point_count"], 1)
        self.assertEqual(result["stats"]["selected_invalid_counts"]["nan"], 1)
        self.assertEqual(result["stats"]["selected_invalid_counts"]["zero"], 0)
        np.testing.assert_array_equal(result["pixels_uv"], [[1, 0]])

    def test_empty_cloud_is_valid_and_statistics_are_null(self):
        for values, mask in (([[0, 0], [0, 0]], None),
                             ([[2, 2], [2, 2]], [[False, False], [False, False]])):
            with self.subTest(values=values):
                result = backproject(depth(values), camera(2, 2), mask)
                self.assertEqual(result["points_xyz_m"].shape, (0, 3))
                self.assertEqual(result["pixels_uv"].shape, (0, 2))
                self.assertEqual(result["stats"]["point_count"], 0)
                for key in ("depth_min_m", "depth_max_m", "depth_mean_m", "centroid_xyz_m",
                            "bounds_min_xyz_m", "bounds_max_xyz_m"):
                    self.assertIsNone(result["stats"][key])

    def test_relative_units_and_missing_contract_never_become_metres(self):
        cases = [None, [[2]], {"values": [[2]]}, {**depth([[2]]), "kind": "relative_depth"},
                 {**depth([[2]]), "unit": "mm"}, {**depth([[2]]), "unit": None},
                 {**depth([[2]]), "scale": 1.0}]
        for value in cases:
            with self.subTest(value=value), self.assertRaises(ValueError):
                backproject(value, camera(1, 1))

    def test_depth_boolean_nonmatrix_ragged_object_complex_rejected(self):
        cases = [2, [2, 2], [[[2]]], [], [[]], [[2], [2, 2]], [[True]],
                 [[1, False]], [["2"]], [[None]], np.ones((1, 1), dtype=bool),
                 np.ones((1, 1), dtype=object), np.ones((1, 1), dtype=complex),
                 [[10 ** 1000]]]
        for value in cases:
            with self.subTest(value=type(value)), self.assertRaises(ValueError):
                backproject(depth(value), camera(1, 1))

    def test_negative_finite_rejected_even_when_masked_out(self):
        for value in (-1, -0.00001):
            with self.subTest(value=value), self.assertRaises(ValueError):
                backproject(depth([[value, 2]]), camera(2, 1), [[False, True]])

    def test_calibration_dimensions_and_strict_boolean_mask(self):
        with self.assertRaises(ValueError):
            backproject(depth([[2, 2]]), camera())
        for mask in ([[1]], [[1.0]], [["false"]], [], [True], np.array([[1]]), np.ones((2, 2), dtype=bool)):
            with self.subTest(mask=mask), self.assertRaises(ValueError):
                backproject(depth([[2]]), camera(1, 1), mask)

    def test_no_mutation_or_shared_output_memory(self):
        values = np.array([[2., 2.], [2., 2.]])
        selected = np.array([[True, False], [True, True]])
        before_values, before_mask = values.copy(), selected.copy()
        result = backproject(depth(values), camera(2, 2), selected)
        result["points_xyz_m"][0, 2] = 100
        result["pixels_uv"][0, 0] = 100
        np.testing.assert_array_equal(values, before_values)
        np.testing.assert_array_equal(selected, before_mask)

    def test_arithmetic_overflow_is_an_error_not_nonfinite_output(self):
        bad_camera = {**camera(1, 1), "K": [[1e-300, 0, 1], [0, 2, 0], [0, 0, 1]]}
        with self.assertRaises(ValueError):
            backproject(depth([[1e300]]), bad_camera)


class ProjectionTests(unittest.TestCase):
    def test_projection_independent_coordinates_and_outside_not_clipped(self):
        result = project([[-1, -1, 2], [0, 0, 2], [1, 1, 2], [2, 0, 2]], camera(), unit="m")
        np.testing.assert_array_equal(result["pixels_uv"], [[0, 0], [1, 1], [2, 2], [3, 1]])
        np.testing.assert_array_equal(result["in_image"], [True, True, True, False])
        np.testing.assert_array_equal(result["depth_m"], [2, 2, 2, 2])

    def test_roundtrip_nonuniform_depth_and_intrinsics(self):
        calibration = {**camera(4, 2), "K": [[3.5, 0, 1.2], [0, 2.7, 0.4], [0, 0, 1]]}
        cloud = backproject(depth([[1, 2, 3, 4], [5, 6, 7, 8]]), calibration)
        projected = project(cloud["points_xyz_m"], calibration, unit="m")
        np.testing.assert_allclose(projected["pixels_uv"], cloud["pixels_uv"], atol=1e-12, rtol=0)
        np.testing.assert_array_equal(projected["depth_m"], [1, 2, 3, 4, 5, 6, 7, 8])

    def test_project_units_required_and_bad_points_rejected(self):
        with self.assertRaises(TypeError):
            project([[0, 0, 2]], camera())
        with self.assertRaises(ValueError):
            project([[0, 0, 2]], camera(), unit="mm")
        for points in ([[0, 0, 0]], [[0, 0, -1]], [[float("nan"), 0, 1]],
                       [[0, float("inf"), 1]], [[True, 0, 1]], [[0, 1]], [0, 0, 1],
                       [[[0, 0, 1]]], np.array([[0, 0, 1]], dtype=complex)):
            with self.subTest(points=points), self.assertRaises(ValueError):
                project(points, camera(), unit="m")

    def test_empty_projection_and_overflow(self):
        result = project([], camera(), unit="m")
        self.assertEqual(result["pixels_uv"].shape, (0, 2))
        self.assertEqual(result["in_image_count"], 0)
        with self.assertRaises(ValueError):
            project([[1e300, 0, 1e-300]], camera(), unit="m")


class DepthMetricTests(unittest.TestCase):
    def test_independent_hand_error_oracle_and_coverage(self):
        result = depth_metrics(depth([[1, 4], [5, 0]]), truth([[2, 2], [4, 8]]))
        # Valid errors = (1,2,1); relative errors = (1/2,1,1/4).
        self.assertEqual(result["count"], 3)
        self.assertAlmostEqual(result["mae_m"], 4 / 3)
        self.assertAlmostEqual(result["rmse_m"], math.sqrt(2))
        self.assertAlmostEqual(result["absrel"], 7 / 12)
        self.assertEqual(result["ground_truth_valid_pixels"], 4)
        self.assertEqual(result["coverage_of_valid_ground_truth"], .75)
        self.assertEqual(result["status"], "evaluated")

    def test_perfect_match_zero_metrics_is_not_null(self):
        result = depth_metrics(depth([[1, 2]]), truth([[1, 2]]))
        self.assertEqual(result["count"], 2)
        for key in ("mae_m", "rmse_m", "absrel"):
            self.assertEqual(result[key], 0.)

    def test_no_truth_and_no_common_valid_pixels_are_not_evaluable(self):
        for target, expected_reason in ((None, "ground_truth_missing"),
                                        (truth([[0, float("nan")]]), "no_common_valid_pixels")):
            result = depth_metrics(depth([[1, 2]]), target)
            self.assertEqual(result["status"], "not_evaluable")
            self.assertEqual(result["reason"], expected_reason)
            self.assertEqual(result["count"], 0)
            for key in ("mae_m", "rmse_m", "absrel"):
                self.assertIsNone(result[key])

    def test_invalid_predictions_not_disguised_as_full_coverage(self):
        result = depth_metrics(depth([[0, float("nan")]]), truth([[1, 2]]))
        self.assertEqual(result["count"], 0)
        self.assertEqual(result["coverage_of_valid_ground_truth"], 0.)
        self.assertEqual(result["prediction_invalid_counts"]["zero"], 1)
        self.assertEqual(result["prediction_invalid_counts"]["nan"], 1)

    def test_mask_changes_denominator_without_mutation(self):
        target = truth([[2, 2], [4, 8]])
        before = deepcopy(target)
        result = depth_metrics(depth([[1, 4], [5, 0]]), target, [[True, False], [False, True]])
        self.assertEqual(result["count"], 1)
        self.assertEqual(result["mae_m"], 1.)
        self.assertEqual(result["coverage_of_valid_ground_truth"], .5)
        self.assertEqual(target, before)

    def test_gt_requires_independent_metric_provenance(self):
        for target in (depth([[2]]), {**truth([[2]]), "kind": "relative_depth"},
                       {**truth([[2]]), "unit": "unknown"}):
            with self.subTest(target=target), self.assertRaises(ValueError):
                depth_metrics(depth([[2]]), target)
        for provenance in (None, {}, {"independent": 1, "method": "synthetic_geometry", "identifier": "x"},
                           {"independent": False, "method": "synthetic_geometry", "identifier": "x"},
                           {"independent": True, "method": "candidate_copy", "identifier": "x"},
                           {"independent": True, "method": "independent_sensor", "identifier": " "}):
            with self.subTest(provenance=provenance), self.assertRaises(ValueError):
                depth_metrics(depth([[2]]), {**truth([[2]]), "provenance": provenance})

    def test_mismatched_gt_dimensions_and_relative_prediction_rejected(self):
        with self.assertRaises(ValueError):
            depth_metrics(depth([[1, 2]]), truth([[1], [2]]))
        with self.assertRaises(ValueError):
            depth_metrics({**depth([[1]]), "kind": "relative_depth"})

    def test_extreme_finite_rmse_stable_and_nonfinite_ratio_rejected(self):
        result = depth_metrics(depth([[1e300, 1e300]]), truth([[1., 1.]]))
        for key in ("mae_m", "rmse_m", "absrel"):
            self.assertTrue(math.isfinite(result[key]))
            self.assertAlmostEqual(result[key] / 1e300, 1.)
        with self.assertRaises(ValueError):
            depth_metrics(depth([[1e300]]), truth([[1e-300]]))


class AnalyticBenchmarkTests(unittest.TestCase):
    def test_public_benchmark_has_literal_oracles_and_strict_json(self):
        result = make_synthetic_geometry_benchmark()
        encoded = json.dumps(result, allow_nan=False)
        self.assertEqual(json.loads(encoded), result)
        self.assertTrue(result["all_passed"])
        self.assertEqual(len(result["checks"]), 9)
        self.assertEqual(result["point_cloud"]["points_xyz_m"][0], [-1., -1., 2.])
        self.assertEqual(result["point_cloud"]["points_xyz_m"][-1], [1., 1., 2.])
        self.assertEqual(result["depth_metrics"]["count"], 3)
        self.assertAlmostEqual(result["depth_metrics"]["mae_m"], 4 / 3)


if __name__ == "__main__":
    unittest.main()
