"""Image-space depth diagnostics; these are review cues, never metric accuracy."""
from __future__ import annotations
import numpy as np


def relative_values(depth):
    if type(depth) is list and any(isinstance(cell, (bool, np.bool_))
            for row in depth if type(row) is list for cell in row):
        raise ValueError('relative values must not coerce booleans to numbers')
    value = np.asarray(depth)
    if value.ndim != 2 or not value.size or value.size > 4194304 or value.dtype.kind not in 'fiu':
        raise ValueError('relative depth must be a bounded nonempty numeric HxW array')
    if not np.isfinite(value).all():
        raise ValueError('relative predictions must be finite')
    return value.astype(np.float64)


def normalized_relative(depth):
    """Min/max scaling only for display/edge diagnostics; never a unit conversion."""
    value = relative_values(depth)
    scale = max(abs(float(value.min())), abs(float(value.max())))
    scaled = value / scale if scale else value
    span = float(scaled.max() - scaled.min())
    return np.zeros_like(value) if span == 0 else (scaled - scaled.min()) / span


def depth_statistics(depth, mask=None):
    value = relative_values(depth)
    if mask is not None:
        mask = np.asarray(mask)
        if mask.dtype != np.bool_ or mask.shape != value.shape:
            raise ValueError('mask must have bool dtype and match depth dimensions')
        value = value[mask]
    count = int(value.size)
    scale = float(np.max(np.abs(value))) if count else 0.
    # Quantile's interpolation/median average must not overflow for finite data.
    quantiles = np.quantile(value / scale if scale else value, [.25,.5,.75]) * (scale or 1) if count else [None]*3
    return {'pixels': count, 'negative_pixels': int((value < 0).sum()),
            'zero_pixels': int((value == 0).sum()), 'min': float(value.min()) if count else None,
            'max': float(value.max()) if count else None,
            'median': float(quantiles[1]) if count else None,
            'q25': float(quantiles[0]) if count else None,
            'q75': float(quantiles[2]) if count else None,
            'units': 'relative_model_output_not_meters'}


def edges(value, threshold):
    """Forward differences anchored at the left/top pixel, no wraparound."""
    value = np.asarray(value)
    if (value.ndim != 2 or not value.size or value.dtype.kind not in 'fiu'
            or not np.isfinite(value).all()):
        raise ValueError('edge input must be finite numeric HxW')
    if type(threshold) not in (float, int) or not 0 < threshold <= 1:
        raise ValueError('threshold must be in (0,1]')
    value = value.astype(np.float64)
    result = np.zeros(value.shape, dtype=bool)
    result[:, :-1] |= np.abs(value[:, 1:] - value[:, :-1]) >= threshold
    result[:-1, :] |= np.abs(value[1:, :] - value[:-1, :]) >= threshold
    return result


def dilate(mask, radius):
    mask = np.asarray(mask)
    if mask.ndim != 2 or not mask.size or mask.dtype != np.bool_:
        raise ValueError('edge mask must be a nonempty boolean image')
    if type(radius) is not int or not 0 <= radius <= 4:
        raise ValueError('pixel tolerance must be an integer in [0,4]')
    height, width = mask.shape
    padded = np.pad(mask, radius)
    return np.logical_or.reduce([padded[y:y+height, x:x+width]
        for y in range(2*radius+1) for x in range(2*radius+1)])


def edge_agreement(rgb, depth, rgb_threshold=.08, depth_threshold=.08, tolerance=1):
    rgb = np.asarray(rgb)
    value = relative_values(depth)
    if rgb.dtype != np.uint8 or rgb.shape != (*value.shape, 3):
        raise ValueError('RGB must be uint8 HxWx3 matching depth')
    gray = rgb.astype(np.float64).mean(axis=2) / 255
    rgb_edges = edges(gray, rgb_threshold)
    depth_edges = edges(normalized_relative(value), depth_threshold)
    nr, nd = int(rgb_edges.sum()), int(depth_edges.sum())
    matched_d = int((depth_edges & dilate(rgb_edges, tolerance)).sum())
    matched_r = int((rgb_edges & dilate(depth_edges, tolerance)).sum())
    return {'rgb_edge_pixels': nr, 'depth_edge_pixels': nd,
            'depth_edges_near_rgb': matched_d, 'rgb_edges_near_depth': matched_r,
            'depth_to_rgb_fraction': matched_d / nd if nd else None,
            'rgb_to_depth_fraction': matched_r / nr if nr else None,
            'tolerance_pixels': tolerance,
            'scope': 'image-space heuristic; texture and occlusion can disagree; not ground-truth accuracy'}
