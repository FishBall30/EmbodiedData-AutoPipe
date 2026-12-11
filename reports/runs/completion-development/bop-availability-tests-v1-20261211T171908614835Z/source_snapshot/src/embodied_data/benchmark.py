"""Original synthetic inputs and independently specified injection ground truth."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json

from .quality import QCConfig, audit_episode, split_group, verify_split_isolation

CODES = ("TIMESTAMP_INVALID", "TIMESTAMP_DUPLICATE", "TIMESTAMP_REVERSED", "TIME_GAP",
         "FRAME_INDEX_INVALID", "FRAME_INDEX_ORDER", "FRAME_GAP", "STATE_SHAPE", "STATE_INVALID",
         "ACTION_SHAPE", "ACTION_INVALID", "RGB_MISSING", "RGB_TIME_MISMATCH")
CASES = ("normal", "duplicate_time", "reverse_time", "time_gap", "frame_drop", "state_invalid",
         "state_shape", "rgb_missing", "missing_timestamp", "rgb_misaligned", "action_invalid",
         "normal_recovery", "subthreshold_gap")


def make_synthetic_parents(seed: int = 20261206) -> list[dict]:
    """Take the first two deterministic IDs in each group; no metric-based choice."""
    parents, counts = [], {name: 0 for name in ("development", "validation", "test")}
    for index in range(1000):
        identity = f"synthetic-parent-{index:03d}"
        split = split_group(identity, seed)
        if counts[split] >= 2:
            continue
        parents.append({"schema_version": 1, "episode_id": identity, "original_episode_id": identity,
            "source_type": "synthetic", "source_revision": "original-synthetic-v1", "group_id": identity,
            "split": split, "task": "synthetic field/time contract", "nominal_fps": 10.0,
            "timestamp_unit": "s", "state": {"dimension": 2, "unit": "unitless", "semantics": "synthetic values, not XYZ"},
            "action": {"dimension": 2, "unit": "unitless", "semantics": "synthetic command, not observed outcome"},
            "capabilities": {"rgb": True, "depth": "absent", "intrinsics": False, "extrinsics": False, "mask": False},
            "frames": [{"frame_index": frame, "timestamp": frame / 10, "state": [frame / 100, 0.25],
                        "action": [0.01, 0.0], "rgb_valid": True, "rgb_timestamp": frame / 10}
                       for frame in range(12)]})
        counts[split] += 1
        if all(count == 2 for count in counts.values()):
            return parents
    raise RuntimeError("could not allocate the controlled synthetic groups")


def _sha(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def inject_case(parent: dict, kind: str, seed: int = 20261206) -> tuple[dict, dict]:
    """Labels follow the deliberate edits, never the detector output or threshold."""
    if kind not in CASES:
        raise ValueError("unsupported injection case")
    if parent["source_type"] != "synthetic" or len(parent["frames"]) < 8:
        raise ValueError("this benchmark only mutates original synthetic fixtures with at least eight rows")
    derived = deepcopy(parent)
    derived["episode_id"] = parent["episode_id"] + ":" + kind
    rows = derived["frames"]
    at = 4
    period = (1000 if parent["timestamp_unit"] == "ms" else 1) / parent["nominal_fps"]
    codes, edits = [], []
    if kind in ("duplicate_time", "reverse_time", "time_gap", "subthreshold_gap"):
        shift = {"duplicate_time": -period, "reverse_time": -2 * period,
                 "time_gap": 4 * period, "subthreshold_gap": 0.2 * period}[kind]
        codes = [{"duplicate_time": "TIMESTAMP_DUPLICATE", "reverse_time": "TIMESTAMP_REVERSED",
                  "time_gap": "TIME_GAP", "subthreshold_gap": "TIME_GAP"}[kind]]
        for row in rows[at:]:
            row["timestamp"] += shift
            row["rgb_timestamp"] += shift
        # Ensure a mathematically exact duplicate despite floating-point addition.
        if kind == "duplicate_time":
            rows[at]["timestamp"] = rows[at - 1]["timestamp"]
            rows[at]["rgb_timestamp"] = rows[at - 1]["rgb_timestamp"]
        edits = [{"fields": ["timestamp", "rgb_timestamp"], "row_start": at,
                  "row_end_exclusive": len(rows), "offset_in_declared_units": shift}]
    elif kind == "frame_drop":
        removed = rows.pop(at)
        codes = ["FRAME_GAP", "TIME_GAP"]
        edits = [{"fields": ["frames"], "removed_original_row": at, "removed_frame_index": removed["frame_index"]}]
    elif kind in ("state_invalid", "action_invalid"):
        name = kind.split("_")[0]
        rows[at][name][0] = None
        codes = [name.upper() + "_INVALID"]
        edits = [{"fields": [name], "row": at, "component": 0, "replacement": None}]
    elif kind == "state_shape":
        rows[at]["state"] = rows[at]["state"][:-1]
        codes = ["STATE_SHAPE"]
        edits = [{"fields": ["state"], "row": at, "removed_components": 1}]
    elif kind == "rgb_missing":
        rows[at]["rgb_valid"] = False
        rows[at]["rgb_timestamp"] = None
        codes = ["RGB_MISSING"]
        edits = [{"fields": ["rgb_valid", "rgb_timestamp"], "row": at, "replacement": [False, None]}]
    elif kind == "missing_timestamp":
        rows[at]["timestamp"] = None
        codes = ["TIMESTAMP_INVALID"]
        edits = [{"fields": ["timestamp"], "row": at, "replacement": None}]
    elif kind == "rgb_misaligned":
        offset = 0.01 * (1000 if parent["timestamp_unit"] == "ms" else 1)
        rows[at]["rgb_timestamp"] += offset
        codes = ["RGB_TIME_MISMATCH"]
        edits = [{"fields": ["rgb_timestamp"], "row": at, "offset_s": 0.01}]
    elif kind == "normal_recovery":
        for index, row in enumerate(rows):
            row["state"] = [0.2 if index < 8 else 0.2 - (index - 7) / 100, 0.25]
        edits = [{"fields": ["state"], "row_start": 0, "row_end_exclusive": len(rows),
                  "meaning": "valid stationary interval and reversed progress; no damage label"}]
    manifest = {"case_id": derived["episode_id"], "original_episode_id": parent["original_episode_id"],
                "group_id": parent["group_id"], "split": parent["split"], "source_type": "synthetic",
                "kind": kind, "seed": seed, "random_draws": False, "expected_codes": sorted(codes),
                "label_source": "predeclared deliberate edit, independent of detector output",
                "edits": edits, "parent_sha256": _sha(parent), "derived_sha256": _sha(derived)}
    return derived, manifest


def confusion_counts(truth: list[bool], predicted: list[bool]) -> dict:
    if len(truth) != len(predicted) or any(type(x) is not bool for x in truth + predicted):
        raise ValueError("truth/predicted must be equally sized boolean lists")
    tp = sum(a and b for a, b in zip(truth, predicted))
    fp = sum(not a and b for a, b in zip(truth, predicted))
    fn = sum(a and not b for a, b in zip(truth, predicted))
    tn = sum(not a and not b for a, b in zip(truth, predicted))
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "samples": len(truth),
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
            "precision_undefined_reason": None if tp + fp else "no_predicted_positives",
            "recall_undefined_reason": None if tp + fn else "no_ground_truth_positives"}


def evaluate_cases(predictions: list[dict], manifests: list[dict]) -> dict:
    predicted = {row["episode_id"]: set(a["code"] for a in row["alerts"]) for row in predictions}
    if len(predicted) != len(predictions) or len({m["case_id"] for m in manifests}) != len(manifests):
        raise ValueError("duplicate prediction or manifest identity")
    if set(predicted) != {m["case_id"] for m in manifests}:
        raise ValueError("prediction and ground-truth case IDs differ")
    phases = {}
    for split in ("all", "development", "validation", "test"):
        selected = [row for row in manifests if split == "all" or row["split"] == split]
        by_type = {code: confusion_counts([code in row["expected_codes"] for row in selected],
                                          [code in predicted[row["case_id"]] for row in selected]) for code in CODES}
        phases[split] = {"cases": len(selected), "by_type": by_type,
                         "any_flag": confusion_counts([bool(row["expected_codes"]) for row in selected],
                                                      [bool(predicted[row["case_id"]]) for row in selected])}
    return {"evaluation_unit": "one_derived_episode_case_per_type; repeated flags collapse to one positive",
            "label_source": "synthetic injection manifest", "real_anomaly_metrics": None,
            "limitations": "controlled fixtures; thresholds frozen; weak timing perturbations can be missed",
            "splits": phases}


def run_benchmark(parents: list[dict], config: QCConfig) -> tuple[list[dict], list[dict], list[dict], dict]:
    verify_split_isolation(parents)
    episodes, manifests, predictions = [], [], []
    for parent in parents:
        for kind in CASES:
            episode, manifest = inject_case(parent, kind)
            episodes.append(episode)
            manifests.append(manifest)
            predictions.append(audit_episode(episode, config))
    verify_split_isolation(episodes)
    return episodes, manifests, predictions, evaluate_cases(predictions, manifests)
