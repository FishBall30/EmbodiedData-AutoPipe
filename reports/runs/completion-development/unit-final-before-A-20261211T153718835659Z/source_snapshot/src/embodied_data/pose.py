"""Explicit metric point-cloud registration; no claim of universal pose recovery."""
from __future__ import annotations
import math
import numpy as np


def _array(value, shape_tail, name):
    raw = np.asarray(value)
    if raw.dtype.kind not in "iuf" or raw.shape[-len(shape_tail):] != tuple(shape_tail):
        raise ValueError(f"{name}: expected real array ending in {shape_tail}")
    # Reject bool even if a mixed Python sequence would otherwise be coerced.
    def has_bool(item):
        if isinstance(item, (bool, np.bool_)): return True
        if isinstance(item, (list, tuple)): return any(has_bool(x) for x in item)
        return False
    if has_bool(value): raise ValueError(f"{name}: boolean is not a coordinate")
    result = raw.astype(np.float64)
    if not np.isfinite(result).all() or (result.size and np.max(np.abs(result)) > 1e100): raise ValueError(f"{name}: nonfinite or unsupported magnitude")
    return result


def points(value, *, minimum=0):
    result = _array(value, (3,), "points")
    if result.ndim != 2 or len(result) < minimum: raise ValueError("invalid point count or shape")
    if result.size and np.max(np.abs(result)) > 1e6: raise ValueError("metric coordinates exceed supported range")
    return result


def rotation(value):
    result = _array(value, (3, 3), "rotation")
    if result.shape != (3, 3) or not np.allclose(result.T @ result, np.eye(3), atol=1e-8, rtol=0) or not np.isclose(np.linalg.det(result), 1, atol=1e-8, rtol=0):
        raise ValueError("rotation must be proper orthonormal SO(3)")
    return result


def rotation_from_sixd(value):
    """Two column vectors -> Gram-Schmidt SO(3); zero/parallel input is invalid."""
    result = _array(value, (6,), "rotation6d")
    if result.shape != (6,) or np.max(np.abs(result)) > 1e100: raise ValueError("invalid rotation6d shape/range")
    a, b = result[:3], result[3:]
    norm = np.linalg.norm(a)
    if norm < 1e-12: raise ValueError("degenerate first rotation vector")
    x = a / norm
    y = b - x * np.dot(x, b)
    if np.linalg.norm(y) < 1e-12 * max(1., np.linalg.norm(b)): raise ValueError("parallel rotation vectors")
    y = y / np.linalg.norm(y)
    return np.column_stack((x, y, np.cross(x, y)))


def transform_points(value, R, t, *, unit):
    if unit != "m": raise ValueError("point-cloud transform requires metric meters")
    cloud, matrix, offset = points(value), rotation(R), _array(t, (3,), "translation")
    if offset.shape != (3,): raise ValueError("translation must be a vector")
    result = cloud @ matrix.T + offset
    if not np.isfinite(result).all(): raise ValueError("nonfinite transformed cloud")
    return result


def rigid_alignment(source, target, *, unit):
    """Kabsch known-correspondence least squares, source -> target, meters."""
    if unit != "m": raise ValueError("alignment requires metric meters")
    source, target = points(source, minimum=3), points(target, minimum=3)
    if source.shape != target.shape: raise ValueError("corresponding point shapes differ")
    x, y = source - source.mean(axis=0), target - target.mean(axis=0)
    if np.linalg.matrix_rank(x, tol=1e-10) < 2 or np.linalg.matrix_rank(y, tol=1e-10) < 2:
        raise ValueError("collinear or coincident correspondences cannot determine full rotation")
    u, _, vt = np.linalg.svd(x.T @ y)
    correction = np.eye(3)
    correction[2, 2] = np.linalg.det(vt.T @ u.T)
    matrix = vt.T @ correction @ u.T
    offset = target.mean(axis=0) - matrix @ source.mean(axis=0)
    residual = np.linalg.norm(source @ matrix.T + offset - target, axis=1)
    return {"rotation": matrix, "translation_m": offset, "rmse_m": float(np.sqrt(np.mean(residual**2))), "point_count": len(source)}


def nearest_neighbors(source, target):
    source, target = points(source), points(target, minimum=1)
    indices, distances = [], []
    for start in range(0, len(source), 256):
        squared = np.sum((source[start:start+256, None, :] - target[None, :, :])**2, axis=2)
        index = np.argmin(squared, axis=1)
        indices.extend(index.tolist())
        distances.extend(np.sqrt(squared[np.arange(len(index)), index]).tolist())
    return np.asarray(indices, dtype=np.int64), np.asarray(distances, dtype=np.float64)


def icp(source, target, *, unit, max_iterations=30, max_correspondence_m=0.05, trim_fraction=0.8, tolerance_m=1e-7, initial_rotation=None, initial_translation=None):
    """Point-to-point local ICP, with distance gating and trimmed correspondences.

    A converged local fit is not an object-identity or global-optimum guarantee.
    Input points must already share a metric coordinate convention.
    """
    if unit != "m": raise ValueError("ICP requires meters")
    source, target = points(source, minimum=3), points(target, minimum=3)
    if type(max_iterations) is not int or not 1 <= max_iterations <= 200: raise ValueError("invalid ICP iteration limit")
    for value in (max_correspondence_m, trim_fraction, tolerance_m):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float)) or not math.isfinite(value): raise ValueError("invalid ICP numeric configuration")
    if max_correspondence_m <= 0 or not 0 < trim_fraction <= 1 or tolerance_m <= 0: raise ValueError("invalid ICP threshold")
    matrix = np.eye(3) if initial_rotation is None else rotation(initial_rotation)
    offset = np.zeros(3) if initial_translation is None else _array(initial_translation, (3,), "initial_translation")
    if offset.shape != (3,): raise ValueError("translation must be vector")
    trace, reason = [], "iteration_limit"
    for iteration in range(max_iterations):
        moved = transform_points(source, matrix, offset, unit="m")
        index, distance = nearest_neighbors(moved, target)
        valid = np.flatnonzero(distance <= max_correspondence_m)
        if len(valid) < 3:
            reason = "insufficient_correspondences"; break
        order = valid[np.argsort(distance[valid], kind="stable")]
        selected = order[:max(3, int(math.ceil(len(order) * trim_fraction)))]
        try: delta = rigid_alignment(moved[selected], target[index[selected]], unit="m")
        except ValueError:
            reason = "degenerate_correspondences"; break
        dr, dt = delta["rotation"], delta["translation_m"]
        step = np.max(np.linalg.norm(moved[selected] @ dr.T + dt - moved[selected], axis=1))
        matrix, offset = dr @ matrix, dr @ offset + dt
        trace.append({"iteration": iteration + 1, "inliers": len(selected), "fit_rmse_m": delta["rmse_m"], "max_step_m": float(step)})
        if step <= tolerance_m:
            reason = "step_tolerance"; break
    _, final_distance = nearest_neighbors(transform_points(source, matrix, offset, unit="m"), target)
    inlier = final_distance <= max_correspondence_m
    return {"rotation": matrix, "translation_m": offset, "iterations": len(trace), "reason": reason,
            "converged": reason == "step_tolerance", "source_points": len(source), "target_points": len(target),
            "inliers": int(inlier.sum()), "fitness": float(inlier.mean()),
            "inlier_rmse_m": float(np.sqrt(np.mean(final_distance[inlier]**2))) if inlier.any() else None, "trace": trace}


def oriented_box(value, *, unit, eigen_gap_relative=0.05):
    """PCA enclosure of the observed surface, not a semantic object pose."""
    if unit != "m": raise ValueError("OBB requires meters")
    cloud = points(value, minimum=3)
    if isinstance(eigen_gap_relative, bool) or not isinstance(eigen_gap_relative, (int, float)) or not 0 < eigen_gap_relative < 1: raise ValueError("invalid eigen gap")
    centroid = cloud.mean(axis=0)
    eigen, axes = np.linalg.eigh((cloud - centroid).T @ (cloud - centroid) / len(cloud))
    eigen, axes = eigen[::-1], axes[:, ::-1]
    for column in range(2):
        anchor = np.argmax(np.abs(axes[:, column]))
        if axes[anchor, column] < 0: axes[:, column] *= -1
    axes[:, 2] = np.cross(axes[:, 0], axes[:, 1])
    local = (cloud - centroid) @ axes
    low, high = local.min(axis=0), local.max(axis=0)
    center = centroid + axes @ ((low + high) / 2)
    ambiguous = eigen[0] <= 1e-12 or any(abs(eigen[i] - eigen[i+1]) <= eigen_gap_relative * max(eigen[0], 1e-12) for i in range(2))
    return {"center_m": center, "axes": axes, "extent_m": high-low, "eigenvalues_m2": eigen,
            "orientation_ambiguous": bool(ambiguous), "semantic_pose": False, "point_count": len(cloud)}


def pose_error(estimated_rotation, estimated_translation, gt_rotation, gt_translation, *, unit):
    if unit != "m": raise ValueError("pose error requires meters")
    estimated, gt = rotation(estimated_rotation), rotation(gt_rotation)
    a, b = _array(estimated_translation, (3,), "estimated t"), _array(gt_translation, (3,), "GT t")
    if a.shape != (3,) or b.shape != (3,): raise ValueError("translation shape")
    cosine = np.clip((np.trace(estimated @ gt.T) - 1) / 2, -1, 1)
    return {"translation_error_m": float(np.linalg.norm(a-b)), "rotation_error_deg": float(np.degrees(np.arccos(cosine))), "symmetry_adjusted": False}
