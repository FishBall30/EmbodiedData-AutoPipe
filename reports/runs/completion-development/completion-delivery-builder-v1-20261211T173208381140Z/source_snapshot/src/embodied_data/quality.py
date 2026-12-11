"""Deterministic field/time checks, not robot safety or model-quality validation."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

EPISODE_KEYS = {"schema_version", "episode_id", "original_episode_id", "source_type", "source_revision",
                "group_id", "split", "task", "nominal_fps", "timestamp_unit", "state", "action",
                "capabilities", "frames"}
FRAME_KEYS = {"frame_index", "timestamp", "state", "action", "rgb_valid", "rgb_timestamp"}
SPLITS = {"development", "validation", "test"}


def finite_number(value) -> bool:
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


@dataclass(frozen=True, slots=True)
class QCConfig:
    gap_factor: float = 1.5
    alignment_tolerance_s: float = 0.002

    def __post_init__(self):
        if not finite_number(self.gap_factor) or not 1 < self.gap_factor <= 100:
            raise ValueError("gap_factor must be finite and in (1, 100]")
        if not finite_number(self.alignment_tolerance_s) or not 0 <= self.alignment_tolerance_s <= 10:
            raise ValueError("alignment_tolerance_s must be finite and in [0, 10]")


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def read_json(path: str | Path):
    def invalid_constant(value):
        raise ValueError(f"non-standard JSON numeric constant: {value}")
    path = Path(path)
    if path.stat().st_size > 16 * 1024 * 1024:
        raise ValueError("JSON input exceeds 16 MiB")
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=invalid_constant,
                      object_pairs_hook=_unique_object)


def load_episode(path: str | Path) -> dict:
    episode = read_json(path)
    validate_episode(episode)
    return episode


def validate_episode(episode: dict) -> None:
    if not isinstance(episode, dict) or set(episode) != EPISODE_KEYS:
        raise ValueError("episode has missing or unexpected fields")
    if type(episode["schema_version"]) is not int or episode["schema_version"] != 1:
        raise ValueError("unsupported episode schema_version")
    for key in ("episode_id", "original_episode_id", "source_revision", "group_id"):
        if type(episode[key]) is not str or not episode[key].strip() or len(episode[key]) > 256:
            raise ValueError(f"{key} must be a nonempty bounded string")
    if episode["source_type"] not in ("real", "simulation", "synthetic"):
        raise ValueError("unknown source_type")
    if type(episode["split"]) is not str or episode["split"] not in SPLITS:
        raise ValueError("unknown split")
    if episode["task"] is not None and (type(episode["task"]) is not str or not episode["task"].strip()):
        raise ValueError("task must be a nonempty string or null")
    if not finite_number(episode["nominal_fps"]) or not 0 < episode["nominal_fps"] <= 10000:
        raise ValueError("nominal_fps must be finite and in (0, 10000]")
    if episode["timestamp_unit"] not in ("s", "ms"):
        raise ValueError("timestamp_unit must explicitly be s or ms")
    for name in ("state", "action"):
        field = episode[name]
        if not isinstance(field, dict) or set(field) != {"dimension", "unit", "semantics"}:
            raise ValueError(f"invalid {name} metadata")
        if field["dimension"] is not None and (type(field["dimension"]) is not int or not 1 <= field["dimension"] <= 10000):
            raise ValueError(f"invalid {name} dimension")
        if any(type(field[key]) is not str or not field[key].strip() for key in ("unit", "semantics")):
            raise ValueError(f"{name} unit/semantics must be explicit strings, possibly 'unknown'")
    caps = episode["capabilities"]
    if not isinstance(caps, dict) or set(caps) != {"rgb", "depth", "intrinsics", "extrinsics", "mask"}:
        raise ValueError("invalid capabilities")
    if any(type(caps[key]) is not bool for key in ("rgb", "intrinsics", "extrinsics", "mask")):
        raise ValueError("capability flags must be booleans")
    if caps["depth"] not in ("absent", "relative", "metric_z", "unknown"):
        raise ValueError("unknown depth semantics")
    if type(episode["frames"]) is not list or len(episode["frames"]) > 100000:
        raise ValueError("frames must be a list of at most 100000 rows")
    for row in episode["frames"]:
        if not isinstance(row, dict) or set(row) != FRAME_KEYS:
            raise ValueError("frame has missing or unexpected fields")
        # Measurement defects are data-quality findings, not silent coercions.
        if row["rgb_valid"] is not None and type(row["rgb_valid"]) is not bool:
            raise ValueError("rgb_valid must be a boolean or null")


def split_group(group_id: str, seed: int = 20261206) -> str:
    if type(group_id) is not str or not group_id.strip():
        raise ValueError("group_id must be nonempty")
    if type(seed) is not int or not 0 <= seed <= 2**32 - 1:
        raise ValueError("seed must be an integer in [0, 2**32-1]")
    bucket = int(hashlib.sha256(f"{seed}:{group_id}".encode("utf-8")).hexdigest(), 16) % 10
    return "development" if bucket < 6 else "validation" if bucket < 8 else "test"


def verify_split_isolation(episodes) -> None:
    parents, groups, ids = {}, {}, set()
    for episode in episodes:
        validate_episode(episode)
        identifier = episode["episode_id"]
        if identifier in ids:
            raise ValueError("duplicate episode_id")
        ids.add(identifier)
        for mapping, key in ((parents, episode["original_episode_id"]), (groups, episode["group_id"])):
            if key in mapping and mapping[key] != episode["split"]:
                raise ValueError("original episode or group leaked across splits")
            mapping[key] = episode["split"]


def audit_episode(episode: dict, config: QCConfig = QCConfig()) -> dict:
    validate_episode(episode)
    alerts = []
    check_names = ("timestamp", "frame_index", "state", "action", "rgb", "alignment")
    checks = {name: {"status": "pass", "evaluated": 0, "missing": 0, "reason": None} for name in check_names}

    def alert(code, row_index, check, **details):
        alerts.append({"code": code, "row_index": row_index, "details": details})
        checks[check]["status"] = "flagged"

    scale = 0.001 if episode["timestamp_unit"] == "ms" else 1.0
    previous_time = previous_index = None
    for index, row in enumerate(episode["frames"]):
        timestamp = row["timestamp"]
        valid_time = finite_number(timestamp) and 0 <= timestamp <= 1e12
        checks["timestamp"]["evaluated"] += 1
        if not valid_time:
            alert("TIMESTAMP_INVALID", index, "timestamp")
            previous_time = None
        else:
            time_s = timestamp * scale
            if previous_time is not None:
                dt = time_s - previous_time
                if dt == 0:
                    alert("TIMESTAMP_DUPLICATE", index, "timestamp", delta_s=dt)
                elif dt < 0:
                    alert("TIMESTAMP_REVERSED", index, "timestamp", delta_s=dt)
                elif dt > config.gap_factor / episode["nominal_fps"] + 1e-9:
                    alert("TIME_GAP", index, "timestamp", delta_s=dt,
                          threshold_s=config.gap_factor / episode["nominal_fps"])
            previous_time = time_s
        frame_index = row["frame_index"]
        checks["frame_index"]["evaluated"] += 1
        if type(frame_index) is not int or not 0 <= frame_index <= 2**63 - 1:
            alert("FRAME_INDEX_INVALID", index, "frame_index")
            previous_index = None
        else:
            if previous_index is not None:
                delta = frame_index - previous_index
                if delta <= 0:
                    alert("FRAME_INDEX_ORDER", index, "frame_index", delta=delta)
                elif delta > 1:
                    alert("FRAME_GAP", index, "frame_index", missing_indices=delta - 1)
            previous_index = frame_index
        for name in ("state", "action"):
            dimension = episode[name]["dimension"]
            values = row[name]
            if dimension is None:
                checks[name]["missing"] += 1
                continue
            checks[name]["evaluated"] += 1
            if type(values) is not list or len(values) != dimension:
                alert(name.upper() + "_SHAPE", index, name, expected_dimension=dimension)
            elif not all(finite_number(value) for value in values):
                alert(name.upper() + "_INVALID", index, name)
        if episode["capabilities"]["rgb"] and row["rgb_valid"] is not None:
            checks["rgb"]["evaluated"] += 1
            if not row["rgb_valid"]:
                alert("RGB_MISSING", index, "rgb")
        else:
            checks["rgb"]["missing"] += 1
        rgb_timestamp = row["rgb_timestamp"]
        if (episode["capabilities"]["rgb"] and row["rgb_valid"] is True and valid_time
                and finite_number(rgb_timestamp) and 0 <= rgb_timestamp <= 1e12):
            checks["alignment"]["evaluated"] += 1
            delta = abs(rgb_timestamp - timestamp) * scale
            if delta > config.alignment_tolerance_s + 1e-9:
                alert("RGB_TIME_MISMATCH", index, "alignment", absolute_delta_s=delta,
                      threshold_s=config.alignment_tolerance_s)
        else:
            checks["alignment"]["missing"] += 1
    for check in checks.values():
        if check["status"] != "flagged" and (check["evaluated"] == 0 or check["missing"]):
            check.update(status="not_evaluable", reason="missing_required_observations_or_metadata")
    for name in ("metric_geometry", "mask_tracking"):
        checks[name] = {"status": "not_evaluable", "evaluated": 0, "missing": len(episode["frames"]),
                        "reason": "module_not_implemented; capability declarations alone are not validation"}
    status = "flagged" if alerts else ("not_evaluable" if any(checks[name]["status"] == "not_evaluable" for name in check_names) else "pass")
    return {"schema_version": 1, "episode_id": episode["episode_id"],
            "original_episode_id": episode["original_episode_id"], "group_id": episode["group_id"],
            "source_type": episode["source_type"], "source_revision": episode["source_revision"],
            "split": episode["split"], "status": status, "alerts": alerts, "checks": checks,
            "summary": {"frame_count": len(episode["frames"]), "alert_count": len(alerts),
                        "alert_counts": dict(sorted(Counter(a["code"] for a in alerts).items())),
                        "kinematic_metrics": None,
                        "interpretation": "pass means no flags in evaluated field/time checks; not physical or task success"}}
