"""Small, explicit metric-depth geometry contract for an undistorted camera.

This module cannot infer metric scale, camera calibration, object pose, contact,
or collision. Callers must supply a trustworthy metric depth and calibration.
Depth means optical-axis Z in metres, not Euclidean distance along a ray.
Integer pixel coordinates (u=column, v=row) name pixel centres. Camera axes are
x right, y down, z forward. No resize, distortion correction, extrinsics, unit
conversion, scale fitting, or ground-truth construction happens implicitly.
"""
from __future__ import annotations

import math
import numpy as np

MAX_SIDE = 2048
MAX_PIXELS = MAX_SIDE * MAX_SIDE
COORDINATE_FRAME = "optical_x_right_y_down_z_forward"
_CALIBRATION_KEYS = {"camera_model", "width", "height", "K", "distortion_model",
                     "pixel_convention", "coordinate_frame"}
_DEPTH_KEYS = {"kind", "unit", "values"}


def _numeric_array(value, name):
    """Reject coercions such as strings, mixed booleans, objects and complex."""
    if isinstance(value, np.ndarray):
        if type(value) is not np.ndarray or value.dtype.kind not in "iuf":
            raise ValueError(f"{name} must be a real numeric ndarray")
    elif type(value) is list:
        def inspect(item):
            if type(item) is list:
                for child in item:
                    inspect(child)
            elif type(item) not in (int, float):
                raise ValueError(f"{name} list values must be numbers, never bool")
        inspect(value)
    else:
        raise ValueError(f"{name} must be a numeric ndarray or rectangular list")
    try:
        with np.errstate(over="raise", invalid="raise"):
            result = np.array(value, dtype=np.float64, copy=True)
    except (TypeError, ValueError, OverflowError, FloatingPointError) as error:
        raise ValueError(f"{name} cannot be represented as float64") from error
    return result


def _shape(height, width):
    if (type(height) is not int or type(width) is not int
            or not 1 <= height <= MAX_SIDE or not 1 <= width <= MAX_SIDE):
        raise ValueError("image dimensions must be integers in [1, 2048]")


def validate_calibration(calibration):
    """Validate our zero-skew, undistorted pinhole subset, returning a copy.

    A supplied declaration is not independent evidence of a real calibration.
    Its provenance and association with the actual image belong to the caller.
    Principal points outside the image are allowed; fx and fy must be positive.
    """
    if type(calibration) is not dict or set(calibration) != _CALIBRATION_KEYS:
        raise ValueError("calibration must contain exactly the documented fields")
    expected = {"camera_model": "pinhole", "distortion_model": "none",
                "pixel_convention": "integer_center", "coordinate_frame": COORDINATE_FRAME}
    if any(calibration[key] != value for key, value in expected.items()):
        raise ValueError("only explicit undistorted optical-camera calibration is supported")
    width, height = calibration["width"], calibration["height"]
    _shape(height, width)
    matrix = _numeric_array(calibration["K"], "K")
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError("K must be a finite 3 by 3 matrix")
    if (matrix[0, 0] <= 0 or matrix[1, 1] <= 0 or matrix[0, 1] != 0
            or matrix[1, 0] != 0 or not np.array_equal(matrix[2], [0., 0., 1.])):
        raise ValueError("K must have positive fx/fy, zero skew and last row [0,0,1]")
    return {**expected, "width": width, "height": height, "K": matrix.tolist()}


def _depth(depth):
    if (type(depth) is not dict or not _DEPTH_KEYS.issubset(depth)
            or not set(depth).issubset(_DEPTH_KEYS | {"provenance"})):
        raise ValueError("depth must contain kind, unit, values and optional provenance")
    if depth["kind"] != "metric_depth" or depth["unit"] != "m":
        raise ValueError("only explicit metric_depth in metres is accepted; relative depth is not metric")
    values = _numeric_array(depth["values"], "depth values")
    if values.ndim != 2:
        raise ValueError("depth values must be a two-dimensional image")
    _shape(*values.shape)
    if np.any(np.isfinite(values) & (values < 0)):
        raise ValueError("finite negative depth is rejected, including outside the selected mask")
    valid = np.isfinite(values) & (values > 0)
    return values, valid


def _mask(value, shape):
    if value is None:
        return np.ones(shape, dtype=np.bool_)
    if type(value) is list:
        if (len(value) != shape[0] or any(type(row) is not list or len(row) != shape[1]
                or any(type(item) is not bool for item in row) for row in value)):
            raise ValueError("mask must be a boolean image matching depth dimensions")
        return np.array(value, dtype=np.bool_)
    if type(value) is not np.ndarray or value.dtype != np.bool_ or value.shape != shape:
        raise ValueError("mask must be a boolean image matching depth dimensions")
    return value.copy()


def _invalid_counts(values, selected):
    return {"zero": int(np.count_nonzero(selected & (values == 0))),
            "nan": int(np.count_nonzero(selected & np.isnan(values))),
            "positive_infinity": int(np.count_nonzero(selected & np.isposinf(values))),
            "negative_infinity": int(np.count_nonzero(selected & np.isneginf(values)))}


def _positive_mean(values):
    if not values.size:
        return None
    scale = float(np.max(values))
    return 0.0 if scale == 0 else float(np.mean(values / scale) * scale)


def backproject(depth, calibration, mask=None):
    """Return row-major valid points in optical coordinates, in metres.

    Zero, NaN and either infinity are excluded and counted. All finite negative
    depth is rejected. A false mask excludes a pixel but does not excuse an
    invalid depth contract. Empty clouds are legal; their geometric summaries
    are null, never a fabricated zero centroid or bounding box.
    """
    values, valid = _depth(depth)
    camera = validate_calibration(calibration)
    if values.shape != (camera["height"], camera["width"]):
        raise ValueError("depth dimensions do not match this calibration")
    selected = _mask(mask, values.shape)
    rows, columns = np.nonzero(valid & selected)
    z = values[rows, columns]
    fx, fy = camera["K"][0][0], camera["K"][1][1]
    cx, cy = camera["K"][0][2], camera["K"][1][2]
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            x, y = (columns - cx) / fx * z, (rows - cy) / fy * z
            points = np.column_stack((x, y, z))
            if points.size:
                # Mean of divided coordinates avoids overflow of a naive sum.
                centroid = np.sum(points / len(points), axis=0).tolist()
                minimum, maximum = points.min(axis=0).tolist(), points.max(axis=0).tolist()
            else:
                centroid = minimum = maximum = None
    except FloatingPointError as error:
        raise ValueError("backprojection exceeds finite float64 arithmetic") from error
    if not np.isfinite(points).all() or centroid is not None and not all(map(math.isfinite, centroid)):
        raise ValueError("backprojection produced a nonfinite coordinate")
    total, selected_count, valid_count = values.size, int(selected.sum()), len(z)
    stats = {"total_pixels": int(total), "selected_pixels": selected_count,
             "masked_out_pixels": int(total - selected_count),
             "valid_depth_pixels": int(valid.sum()), "point_count": valid_count,
             "excluded_selected_invalid_pixels": selected_count - valid_count,
             "invalid_counts": _invalid_counts(values, np.ones(values.shape, dtype=np.bool_)),
             "selected_invalid_counts": _invalid_counts(values, selected),
             "depth_min_m": float(z.min()) if valid_count else None,
             "depth_max_m": float(z.max()) if valid_count else None,
             "depth_mean_m": _positive_mean(z), "centroid_xyz_m": centroid,
             "bounds_min_xyz_m": minimum, "bounds_max_xyz_m": maximum}
    return {"unit": "m", "coordinate_frame": COORDINATE_FRAME,
            "pixel_convention": "integer_center", "points_xyz_m": points,
            "pixels_uv": np.column_stack((columns, rows)), "stats": stats}


def project(points_xyz_m, calibration, *, unit):
    """Project finite optical-camera XYZ with positive Z to floating UV.

    Explicit unit='m' is required. Points outside the image are returned with
    in_image=False; there is no clipping, rounding, z-buffer or rasterization.
    The accepted centre-coordinate domain is 0 <= u <= width-1, likewise v.
    """
    if unit != "m":
        raise ValueError("project requires explicit points in metres")
    camera = validate_calibration(calibration)
    points = _numeric_array(points_xyz_m, "points_xyz_m")
    if points.shape == (0,):
        points = points.reshape(0, 3)
    if (points.ndim != 2 or points.shape[1] != 3 or len(points) > MAX_PIXELS
            or not np.isfinite(points).all() or np.any(points[:, 2] <= 0)):
        raise ValueError("points must be finite N by 3 optical XYZ with Z > 0")
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            uv = points[:, :2] / points[:, 2, None]
            uv = uv * [camera["K"][0][0], camera["K"][1][1]] + [camera["K"][0][2], camera["K"][1][2]]
    except FloatingPointError as error:
        raise ValueError("projection exceeds finite float64 arithmetic") from error
    if not np.isfinite(uv).all():
        raise ValueError("projection produced nonfinite pixel coordinates")
    inside = ((uv[:, 0] >= 0) & (uv[:, 0] <= camera["width"] - 1)
              & (uv[:, 1] >= 0) & (uv[:, 1] <= camera["height"] - 1))
    return {"pixels_uv": uv, "depth_m": points[:, 2].copy(), "in_image": inside,
            "point_count": len(points), "in_image_count": int(inside.sum())}


def _gt_provenance(ground_truth):
    provenance = ground_truth.get("provenance")
    if (type(provenance) is not dict or set(provenance) != {"independent", "method", "identifier"}
            or provenance["independent"] is not True
            or provenance["method"] not in ("synthetic_geometry", "independent_sensor", "manual_metric")
            or type(provenance["identifier"]) is not str
            or not provenance["identifier"].strip() or len(provenance["identifier"]) > 256):
        raise ValueError("ground truth requires explicit independent metric provenance")
    return dict(provenance)


def depth_metrics(prediction, ground_truth=None, mask=None):
    """MAE/RMSE in metres and unitless absrel over common valid pixels.

    Ground truth requires declared independent provenance; this declaration is
    not proof of physical accuracy. No alignment, fit, rescale or interpolation
    is performed. Invalid prediction pixels remain visible through coverage,
    rather than being silently counted as accurate. No GT => all metrics null.
    """
    predicted, prediction_valid = _depth(prediction)
    selected = _mask(mask, predicted.shape)
    result = {"status": "not_evaluable", "reason": "ground_truth_missing",
              "total_pixels": int(predicted.size), "selected_pixels": int(selected.sum()),
              "prediction_valid_pixels": int(np.count_nonzero(prediction_valid & selected)),
              "ground_truth_valid_pixels": None, "count": 0,
              "coverage_of_valid_ground_truth": None,
              "prediction_invalid_counts": _invalid_counts(predicted, selected),
              "ground_truth_invalid_counts": None, "ground_truth_provenance": None,
              "mae_m": None, "rmse_m": None, "absrel": None}
    if ground_truth is None:
        return result
    target, target_valid = _depth(ground_truth)
    provenance = _gt_provenance(ground_truth)
    if target.shape != predicted.shape:
        raise ValueError("prediction and ground truth must have identical dimensions")
    both = selected & prediction_valid & target_valid
    count, target_count = int(both.sum()), int(np.count_nonzero(selected & target_valid))
    result.update({"reason": "no_common_valid_pixels", "count": count,
                   "ground_truth_valid_pixels": target_count,
                   "coverage_of_valid_ground_truth": count / target_count if target_count else None,
                   "ground_truth_invalid_counts": _invalid_counts(target, selected),
                   "ground_truth_provenance": provenance})
    if not count:
        return result
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            errors = np.abs(predicted[both] - target[both])
            scale = float(errors.max())
            rmse = float(np.sqrt(np.mean((errors / scale) ** 2)) * scale) if scale else 0.0
            relative_errors = errors / target[both]
            mae, absrel = _positive_mean(errors), _positive_mean(relative_errors)
    except FloatingPointError as error:
        raise ValueError("depth error metrics exceed finite float64 arithmetic") from error
    if not all(math.isfinite(value) for value in (mae, rmse, absrel)):
        raise ValueError("depth error metrics are nonfinite")
    result.update({"status": "evaluated", "reason": None, "mae_m": mae,
                   "rmse_m": rmse, "absrel": absrel})
    return result


def make_synthetic_geometry_benchmark():
    """Original analytic fixtures, not measured real-scene accuracy.

    Expected coordinates and error values are supplied by hand formulas and
    literals, independently of backproject/project/depth_metrics outputs.
    The returned object is strict JSON, including when exercising NaN/Inf input.
    """
    calibration = {"camera_model": "pinhole", "width": 3, "height": 3,
                   "K": [[2, 0, 1], [0, 2, 1], [0, 0, 1]], "distortion_model": "none",
                   "pixel_convention": "integer_center", "coordinate_frame": COORDINATE_FRAME}
    depth = {"kind": "metric_depth", "unit": "m", "values": [[2., 2., 2.]] * 3}
    cloud = backproject(depth, calibration)
    expected_cloud = [[-1., -1., 2.], [0., -1., 2.], [1., -1., 2.],
                      [-1., 0., 2.], [0., 0., 2.], [1., 0., 2.],
                      [-1., 1., 2.], [0., 1., 2.], [1., 1., 2.]]
    checks = []
    def check(name, expected, observed, passed):
        checks.append({"name": name, "expected": expected, "observed": observed, "passed": bool(passed)})
    check("known_z2_plane", expected_cloud, cloud["points_xyz_m"].tolist(),
          np.array_equal(cloud["points_xyz_m"], expected_cloud))
    projected = project(cloud["points_xyz_m"], calibration, unit="m")
    expected_uv = [[0., 0.], [1., 0.], [2., 0.], [0., 1.], [1., 1.], [2., 1.], [0., 2.], [1., 2.], [2., 2.]]
    check("projection_roundtrip", expected_uv, projected["pixels_uv"].tolist(),
          np.array_equal(projected["pixels_uv"], expected_uv) and projected["in_image_count"] == 9)
    invalid = {**depth, "values": [[0., float("nan"), float("inf")],
                                   [float("-inf"), 2., 3.], [0., 0., 0.]]}
    invalid_stats = backproject(invalid, calibration)["stats"]
    invalid_expected = {"zero": 4, "nan": 1, "positive_infinity": 1, "negative_infinity": 1}
    check("invalid_depth_excluded", {"point_count": 2, "invalid_counts": invalid_expected},
          {"point_count": invalid_stats["point_count"], "invalid_counts": invalid_stats["invalid_counts"]},
          invalid_stats["point_count"] == 2 and invalid_stats["invalid_counts"] == invalid_expected)
    empty = backproject(depth, calibration, [[False] * 3 for _ in range(3)])["stats"]
    check("empty_cloud", {"point_count": 0, "centroid_xyz_m": None, "depth_mean_m": None},
          {key: empty[key] for key in ("point_count", "centroid_xyz_m", "depth_mean_m")},
          empty["point_count"] == 0 and empty["centroid_xyz_m"] is None and empty["depth_mean_m"] is None)
    no_gt = depth_metrics(depth)
    check("no_ground_truth", [None, None, None], [no_gt[key] for key in ("mae_m", "rmse_m", "absrel")],
          no_gt["status"] == "not_evaluable" and all(no_gt[key] is None for key in ("mae_m", "rmse_m", "absrel")))
    target = {"kind": "metric_depth", "unit": "m", "values": [[2., 2.], [4., 8.]],
              "provenance": {"independent": True, "method": "synthetic_geometry", "identifier": "hand-depth-grid-v1"}}
    prediction = {"kind": "metric_depth", "unit": "m", "values": [[1., 4.], [5., 0.]]}
    measured = depth_metrics(prediction, target)
    expected_metrics = {"count": 3, "mae_m": 4 / 3, "rmse_m": math.sqrt(2),
                        "absrel": 7 / 12, "coverage_of_valid_ground_truth": 3 / 4}
    check("independent_hand_error_oracle", expected_metrics, {key: measured[key] for key in expected_metrics},
          all(math.isclose(measured[key], value, rel_tol=1e-12, abs_tol=1e-12) for key, value in expected_metrics.items()))
    for name, changed_depth, changed_calibration in (
            ("relative_depth_rejected", {**depth, "kind": "relative_depth"}, calibration),
            ("millimetres_not_silently_converted", {**depth, "unit": "mm"}, calibration),
            ("missing_calibration_rejected", depth, None)):
        try:
            backproject(changed_depth, changed_calibration)
            rejected = False
        except ValueError:
            rejected = True
        check(name, True, rejected, rejected)
    return {"schema_version": 1, "scope": "original analytic metric-depth geometry; not real-source accuracy",
            "calibration": calibration, "depth_input": depth,
            "point_cloud": {"unit": "m", "coordinate_frame": COORDINATE_FRAME,
                            "points_xyz_m": cloud["points_xyz_m"].tolist(), "stats": cloud["stats"]},
            "known_error_prediction": prediction, "independent_ground_truth": target,
            "depth_metrics": measured, "checks": checks,
            "all_passed": all(entry["passed"] for entry in checks),
            "limitations": ["No real-scene metric calibration or depth GT is established.",
                            "No extrinsics, 6D pose, collision, or robot task-success evaluation."]}
