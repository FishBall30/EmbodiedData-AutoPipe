"""Standard-library, two-dimensional review signals for explicit mask tracks.

RLE is zero-first, row-major, uncompressed run lengths. Coordinates refer to
pixel centers (x + 0.5, y + 0.5); boxes have half-open pixel-edge coordinates.
No signal in this module establishes segmentation accuracy, object identity,
metric motion, contact, or robot task success.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math


MAX_SIDE = 2048
MAX_PIXELS = 4_194_304
MAX_FRAMES = 100_000
FRAME_KEYS = {"frame_index", "timestamp", "width", "height", "objects"}
FLAGS = ("empty_mask", "small_mask", "area_change", "low_adjacent_iou",
         "high_centroid_speed", "object_overlap")


def _integer(value, low: int, high: int) -> bool:
    return type(value) is int and low <= value <= high


def _finite(value) -> bool:
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except (OverflowError, ValueError):
        return False


def _dimensions(height, width) -> int:
    if not _integer(height, 1, MAX_SIDE) or not _integer(width, 1, MAX_SIDE):
        raise ValueError("mask dimensions must be integers in [1, 2048]")
    pixels = height * width
    if pixels > MAX_PIXELS:
        raise ValueError("mask exceeds the supported pixel count")
    return pixels


def _validate_rle(rle: dict) -> tuple[int, int, list[int]]:
    if type(rle) is not dict or set(rle) != {"size", "counts"}:
        raise ValueError("RLE must contain exactly size and counts")
    size = rle["size"]
    if type(size) is not list or len(size) != 2:
        raise ValueError("RLE size must be [height, width]")
    height, width = size
    pixels = _dimensions(height, width)
    counts = rle["counts"]
    # An alternating pixel sequence needs at most pixels + 1 runs. Zero runs
    # are allowed (including the initial zero), but an unbounded zero list is not.
    if type(counts) is not list or not 1 <= len(counts) <= pixels + 1:
        raise ValueError("RLE counts must be a bounded, nonempty list")
    if any(not _integer(count, 0, pixels) for count in counts):
        raise ValueError("RLE run lengths must be nonnegative integers, not bool")
    if sum(counts) != pixels:
        raise ValueError("RLE run lengths must sum to height * width")
    return height, width, counts


def encode_mask(rows: list[list[bool]]) -> dict:
    """Encode a nonempty rectangular boolean image without coercing values."""
    if type(rows) is not list or not rows or type(rows[0]) is not list:
        raise ValueError("mask must be a nonempty list of boolean rows")
    height, width = len(rows), len(rows[0])
    _dimensions(height, width)
    counts, current, length = [], False, 0
    for row in rows:
        if type(row) is not list or len(row) != width:
            raise ValueError("mask rows must be rectangular lists")
        for value in row:
            if type(value) is not bool:
                raise ValueError("mask pixels must be bool, not numeric values")
            if value is current:
                length += 1
            else:
                counts.append(length)
                current, length = value, 1
    counts.append(length)
    return {"size": [height, width], "counts": counts}


def decode_mask(rle: dict) -> list[list[bool]]:
    """Decode validated row-major runs; the returned rows share no input data."""
    height, width, counts = _validate_rle(rle)
    flat = []
    for index, count in enumerate(counts):
        flat.extend([bool(index % 2)] * count)
    return [flat[row * width:(row + 1) * width] for row in range(height)]


@dataclass(frozen=True, slots=True)
class MaskQCConfig:
    min_area_pixels: int = 4
    max_area_ratio: float = 4.0
    min_adjacent_iou: float = 0.05
    max_centroid_speed_diagonals_s: float = 0.5
    max_overlap_iou: float = 0.2

    def __post_init__(self):
        if not _integer(self.min_area_pixels, 1, MAX_PIXELS):
            raise ValueError("min_area_pixels must be an integer in [1, 4194304]")
        if not _finite(self.max_area_ratio) or not 1 <= self.max_area_ratio <= 1e12:
            raise ValueError("max_area_ratio must be finite and in [1, 1e12]")
        for name in ("min_adjacent_iou", "max_overlap_iou"):
            value = getattr(self, name)
            if not _finite(value) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be finite and in [0, 1]")
        speed = self.max_centroid_speed_diagonals_s
        if not _finite(speed) or not 0 <= speed <= 1e12:
            raise ValueError("max_centroid_speed_diagonals_s must be finite and in [0, 1e12]")


def _mask_measurements(rle: dict, height: int, width: int) -> dict:
    mask_height, mask_width, counts = _validate_rle(rle)
    if (mask_height, mask_width) != (height, width):
        raise ValueError("mask size disagrees with frame height and width")
    position, area, sum_x, sum_y = 0, 0, 0.0, 0.0
    x_min, y_min, x_max, y_max = width, height, 0, 0
    intervals = []
    for run_index, count in enumerate(counts):
        stop = position + count
        if run_index % 2 and count:
            intervals.append((position, stop))
            area += count
            cursor = position
            while cursor < stop:
                y, x = divmod(cursor, width)
                row_stop = min(stop, (y + 1) * width)
                length = row_stop - cursor
                sum_x += length * (2 * x + length) / 2
                sum_y += length * (y + 0.5)
                x_min, y_min = min(x_min, x), min(y_min, y)
                x_max, y_max = max(x_max, x + length), max(y_max, y + 1)
                cursor = row_stop
        position = stop
    return {"area": area, "centroid_xy": [sum_x / area, sum_y / area] if area else None,
            "bbox_xyxy": [x_min, y_min, x_max, y_max] if area else None,
            "intervals": intervals}


def _iou(left: dict, right: dict) -> float:
    first, second = left["intervals"], right["intervals"]
    i, j, intersection = 0, 0, 0
    while i < len(first) and j < len(second):
        a, b = first[i], second[j]
        intersection += max(0, min(a[1], b[1]) - max(a[0], b[0]))
        if a[1] <= b[1]:
            i += 1
        else:
            j += 1
    union = left["area"] + right["area"] - intersection
    return intersection / union


def _time_valid(timestamp) -> bool:
    return _finite(timestamp) and 0 <= timestamp <= 1e12


def audit_tracks(frames: list[dict], config: MaskQCConfig = MaskQCConfig()) -> dict:
    """Measure fixed-ID tracks; every flag is only a candidate for review.

    All previous-frame comparisons require two nonempty masks and strictly
    increasing, finite timestamps in seconds. Missing measurements break the
    adjacent pair; no temporal interpolation, sorting or identity repair occurs.
    Thresholds are strict: area < minimum, ratio > maximum, IoU < minimum,
    speed > maximum, overlap IoU > maximum. Equality does not raise a flag.
    """
    if type(frames) is not list or len(frames) > MAX_FRAMES:
        raise ValueError("frames must be a list with at most 100000 entries")
    if not isinstance(config, MaskQCConfig):
        raise ValueError("config must be MaskQCConfig")
    records, previous = [], None
    expected_ids, expected_shape, previous_index = None, None, -1
    flag_counts = Counter({name: 0 for name in FLAGS})
    checks = {name: {"evaluated": 0, "not_evaluable": 0}
              for name in ("area", "adjacent_iou", "area_ratio", "centroid_speed", "overlap")}
    for frame in frames:
        if type(frame) is not dict or set(frame) != FRAME_KEYS:
            raise ValueError("frame must contain exactly frame_index, timestamp, width, height, objects")
        frame_index = frame["frame_index"]
        if not _integer(frame_index, 0, 2**63 - 1) or frame_index <= previous_index:
            raise ValueError("frame_index must be a strictly increasing nonnegative integer")
        height, width = frame["height"], frame["width"]
        _dimensions(height, width)
        if expected_shape is not None and expected_shape != (height, width):
            raise ValueError("all frames must use the same image dimensions")
        objects = frame["objects"]
        if type(objects) is not list or not 1 <= len(objects) <= 256:
            raise ValueError("objects must be a nonempty list with at most 256 objects")
        measured = {}
        for obj in objects:
            if type(obj) is not dict or set(obj) != {"object_id", "mask"}:
                raise ValueError("object must contain exactly object_id and mask")
            identity = obj["object_id"]
            if not _integer(identity, 1, 2**63 - 1) or identity in measured:
                raise ValueError("object IDs must be positive, unique integers, not bool")
            measured[identity] = _mask_measurements(obj["mask"], height, width)
        ids = set(measured)
        if expected_ids is not None and ids != expected_ids:
            raise ValueError("every frame must preserve exactly the same object ID set")
        time = frame["timestamp"]
        valid_time = _time_valid(time)
        current_records = {}
        for identity in sorted(ids):
            mask = measured[identity]
            record = {"frame_index": frame_index, "timestamp": time if valid_time else None,
                      "object_id": identity, "width": width, "height": height,
                      "area": mask["area"], "centroid_xy": mask["centroid_xy"],
                      "bbox_xyxy": mask["bbox_xyxy"], "previous_frame_index": previous_index if previous else None,
                      "previous_iou": None, "area_ratio": None, "centroid_speed_px_s": None,
                      "centroid_speed_diagonals_s": None, "overlaps": [], "flags": [],
                      "temporal_status": "not_evaluable", "temporal_reason": None}
            checks["area"]["evaluated"] += 1
            if mask["area"] == 0:
                record["flags"].append("empty_mask")
            elif mask["area"] < config.min_area_pixels:
                record["flags"].append("small_mask")
            if previous is None:
                reason = "first_frame"
            elif not valid_time or not previous["valid_time"]:
                reason = "missing_or_invalid_timestamp"
            elif time <= previous["time"]:
                reason = "non_increasing_timestamp"
            elif not mask["area"] or not previous["masks"][identity]["area"]:
                reason = "empty_current_or_previous_mask"
            else:
                reason = None
            record["temporal_reason"] = reason
            for name in ("adjacent_iou", "area_ratio", "centroid_speed"):
                checks[name]["not_evaluable" if reason else "evaluated"] += 1
            if reason is None:
                old = previous["masks"][identity]
                dt = time - previous["time"]
                overlap = _iou(old, mask)
                ratio = max(old["area"], mask["area"]) / min(old["area"], mask["area"])
                speed = math.dist(old["centroid_xy"], mask["centroid_xy"]) / dt
                normalized_speed = speed / math.hypot(width, height)
                # Tiny positive intervals can overflow float. They are invalid
                # measurements for speed, never JSON Infinity or automatic pass.
                if not math.isfinite(speed) or not math.isfinite(normalized_speed):
                    record["temporal_reason"] = "nonfinite_derived_speed"
                    checks["centroid_speed"]["evaluated"] -= 1
                    checks["centroid_speed"]["not_evaluable"] += 1
                else:
                    record.update(centroid_speed_px_s=speed, centroid_speed_diagonals_s=normalized_speed,
                                  temporal_status="evaluated")
                    if normalized_speed > config.max_centroid_speed_diagonals_s:
                        record["flags"].append("high_centroid_speed")
                record.update(previous_iou=overlap, area_ratio=ratio)
                if ratio > config.max_area_ratio:
                    record["flags"].append("area_change")
                if overlap < config.min_adjacent_iou:
                    record["flags"].append("low_adjacent_iou")
            current_records[identity] = record
        ordered_ids = sorted(ids)
        for offset, identity in enumerate(ordered_ids):
            for other in ordered_ids[offset + 1:]:
                if not measured[identity]["area"] or not measured[other]["area"]:
                    checks["overlap"]["not_evaluable"] += 1
                    continue
                overlap = _iou(measured[identity], measured[other])
                checks["overlap"]["evaluated"] += 1
                for source, target in ((identity, other), (other, identity)):
                    current_records[source]["overlaps"].append({"object_id": target, "iou": overlap})
                    if overlap > config.max_overlap_iou and "object_overlap" not in current_records[source]["flags"]:
                        current_records[source]["flags"].append("object_overlap")
        for record in current_records.values():
            record["flags"].sort()
            flag_counts.update(record["flags"])
            records.append(record)
        previous = {"time": time, "valid_time": valid_time, "masks": measured}
        expected_ids, expected_shape, previous_index = ids, (height, width), frame_index
    return {"schema_version": 1, "records": records,
            "summary": {"frame_count": len(frames), "object_count": len(expected_ids or ()),
                        "record_count": len(records), "review_candidate_records": sum(bool(row["flags"]) for row in records),
                        "flags_count": dict(flag_counts), "checks": checks, "ground_truth": "unknown",
                        "segmentation_accuracy": None, "robot_task_success": None,
                        "coordinate_convention": "pixel centers (x+0.5,y+0.5); half-open xyxy boxes",
                        "speed_units": ["pixels/second", "image_diagonals/second"],
                        "flag_count_unit": "one flag per frame/object; overlap pair can flag both objects",
                        "check_count_unit": "frame/object except overlap, which counts unordered object pairs"},
            "limitations": ["Review candidates only; flags are not independent accuracy or task-failure labels.",
                            "Object IDs are supplied by the caller; identity correctness is not inferred.",
                            "Two-dimensional image motion is not metric 3D motion, contact or pose.",
                            "Actual timestamps in seconds are required; missing pairs are not interpolated."]}
