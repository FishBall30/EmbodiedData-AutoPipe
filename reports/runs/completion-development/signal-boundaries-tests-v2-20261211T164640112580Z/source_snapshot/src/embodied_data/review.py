"""Bound review forms and visible-pixel evaluation; no automated human attestation.

Image hashes identify decoded RGB24 C-order bytes for source records. Synthetic
examples instead explicitly hash a synthetic descriptor. Masks are row-major
RLE in original image coordinates; neither metric geometry nor identity is
inferred. A claimed blind human annotation is eligibility metadata, not proof
that the annotator was human, independent, or correct.
"""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from datetime import datetime
import hashlib
import json
import math
import re

from .mask_quality import decode_mask, encode_mask
from .quality import split_group


MAX_RECORDS = 10_000
MAX_TOTAL_PIXELS = 100_000_000
RECORD_KEYS = {"record_id", "episode_id", "original_episode_id", "group_id",
               "split", "source_type", "frame_index", "timestamp", "width",
               "height", "object_id", "image_sha256", "candidate_mask",
               "candidate_origin"}
BINDING_KEYS = {"candidate_mask_sha256", "binding_sha256"}
REVIEW_KEYS = {"schema_version", "record_id", "binding_sha256", "status",
               "reviewer_id", "reviewer_kind", "verdict", "reviewed_at", "notes"}
ANNOTATION_KEYS = {"schema_version", "record_id", "binding_sha256", "status",
                  "visibility", "mask", "annotated_at", "provenance"}
PROVENANCE_KEYS = {"annotator_id", "annotator_kind", "method", "source_reference",
                   "saw_candidate", "independence_attested"}
SPLITS = ("development", "validation", "test")


def _json_value(value, depth=0):
    if depth > 30:
        raise ValueError("JSON nesting exceeds 30")
    if type(value) is dict:
        if any(type(key) is not str for key in value):
            raise ValueError("JSON object keys must be strings")
        for item in value.values():
            _json_value(item, depth + 1)
    elif type(value) is list:
        for item in value:
            _json_value(item, depth + 1)
    elif type(value) is float:
        if not math.isfinite(value):
            raise ValueError("JSON values must be finite")
    elif value is not None and type(value) not in (str, int, bool):
        raise ValueError("unsupported JSON value")


def digest(value) -> str:
    """SHA-256 of strict UTF-8 canonical JSON (not file bytes)."""
    _json_value(value)
    try:
        raw = json.dumps(value, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (UnicodeError, ValueError) as error:
        raise ValueError("value is not canonical JSON") from error
    return hashlib.sha256(raw).hexdigest()


def _keys(value, expected, name):
    if type(value) is not dict or set(value) != expected:
        raise ValueError(f"{name} has missing or unknown fields")


def _text(value, name, limit=256):
    if type(value) is not str or not value.strip() or len(value) > limit:
        raise ValueError(f"{name} must be nonempty text of at most {limit} characters")
    if any(ord(char) < 32 for char in value):
        raise ValueError(f"{name} contains control characters")


def _choice(value, choices, name):
    if type(value) is not str or value not in choices:
        raise ValueError(f"invalid {name}")


def _int(value, low, high, name):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer in [{low}, {high}]")


def _sha(value, name):
    if type(value) is not str or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError(f"{name} must be a lowercase SHA-256")


def _date(value, name, optional=False):
    if value is None and optional:
        return
    _text(value, name, 64)
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as error:
        raise ValueError(f"invalid {name}") from error
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{name} requires an explicit timezone")


def _mask(rle, record):
    rows = decode_mask(rle)
    if rle["size"] != [record["height"], record["width"]]:
        raise ValueError("mask dimensions disagree with the bound original image")
    return rows


def _records(records, bound):
    if type(records) is not list or len(records) > MAX_RECORDS:
        raise ValueError("records must be a bounded list")
    _json_value(records)
    ids, identities, groups, originals, episodes, frames = set(), set(), {}, {}, {}, {}
    result, total_pixels = [], 0
    for source in records:
        _keys(source, RECORD_KEYS | BINDING_KEYS if bound else RECORD_KEYS, "record")
        record = deepcopy(source)
        for name in ("record_id", "episode_id", "original_episode_id", "group_id"):
            _text(record[name], name)
        for name in ("width", "height"):
            _int(record[name], 1, 2048, name)
        total_pixels += record["width"] * record["height"]
        if total_pixels > MAX_TOTAL_PIXELS:
            raise ValueError("record image pixel budget exceeded")
        _int(record["frame_index"], 0, 2**31 - 1, "frame_index")
        _int(record["object_id"], 1, 2**31 - 1, "object_id")
        _choice(record["split"], SPLITS, "split")
        _choice(record["source_type"], ("real", "simulation", "synthetic"), "source_type")
        _choice(record["candidate_origin"], ("sam2", "synthetic"), "candidate_origin")
        if (record["source_type"] == "synthetic") != (record["candidate_origin"] == "synthetic"):
            raise ValueError("synthetic candidates require synthetic source records")
        timestamp = record["timestamp"]
        if timestamp is not None:
            if type(timestamp) not in (int, float) or not 0 <= timestamp <= 1e12:
                raise ValueError("timestamp must be finite seconds or null")
        _sha(record["image_sha256"], "image_sha256")
        _mask(record["candidate_mask"], record)
        identity = (record["episode_id"], record["frame_index"], record["object_id"])
        if record["record_id"] in ids or identity in identities:
            raise ValueError("duplicate record ID or episode/frame/object identity")
        ids.add(record["record_id"])
        identities.add(identity)
        for mapping, key in ((groups, record["group_id"]), (originals, record["original_episode_id"])):
            if key in mapping and mapping[key] != record["split"]:
                raise ValueError("original episode or group crosses splits")
            mapping[key] = record["split"]
        episode_identity = (record["original_episode_id"], record["group_id"], record["split"], record["source_type"])
        if record["episode_id"] in episodes and episodes[record["episode_id"]] != episode_identity:
            raise ValueError("episode metadata is inconsistent")
        episodes[record["episode_id"]] = episode_identity
        frame_identity = (record["episode_id"], record["frame_index"])
        frame_metadata = digest([record[name] for name in ("timestamp", "width", "height", "image_sha256")])
        if frame_identity in frames and frames[frame_identity] != frame_metadata:
            raise ValueError("objects in the same frame disagree on image metadata")
        frames[frame_identity] = frame_metadata
        mask_hash = digest(record["candidate_mask"])
        binding = {name: record[name] for name in RECORD_KEYS - {"candidate_mask"}}
        binding["candidate_mask_sha256"] = mask_hash
        binding_hash = digest(binding)
        if bound and (record["candidate_mask_sha256"] != mask_hash or record["binding_sha256"] != binding_hash):
            raise ValueError("record content disagrees with its hashes")
        record.update(candidate_mask_sha256=mask_hash, binding_sha256=binding_hash)
        result.append(record)
    return result


def build_review_bundle(records: list[dict]) -> dict:
    """Validate unbound records and produce detached, strictly pending forms."""
    records = _records(records, False)
    reviews, annotations = [], []
    for record in records:
        identity = {"schema_version": 1, "record_id": record["record_id"],
                    "binding_sha256": record["binding_sha256"], "status": "pending"}
        reviews.append({**identity, "reviewer_id": None, "reviewer_kind": None,
                        "verdict": None, "reviewed_at": None, "notes": ""})
        annotations.append({**identity, "visibility": None, "mask": None,
                            "annotated_at": None,
                            "provenance": {name: None for name in sorted(PROVENANCE_KEYS)}})
    return {"schema_version": 1, "records": records, "reviews": reviews, "annotations": annotations}


def _forms(forms, record_map, expected, name):
    if type(forms) is not list or len(forms) != len(record_map):
        raise ValueError(f"{name} must contain exactly one form per record")
    _json_value(forms)
    mapped = {}
    for form in forms:
        _keys(form, expected, name)
        if type(form["schema_version"]) is not int or form["schema_version"] != 1:
            raise ValueError(f"invalid {name} schema version")
        key = form["record_id"]
        _text(key, "record_id")
        if key not in record_map or key in mapped:
            raise ValueError(f"unknown or duplicate {name} record ID")
        if form["binding_sha256"] != record_map[key]["binding_sha256"]:
            raise ValueError(f"{name} is bound to different image/candidate metadata")
        _choice(form["status"], ("pending", "completed"), "status")
        mapped[key] = form
    return mapped


def _review(form):
    if type(form["notes"]) is not str or len(form["notes"]) > 4000:
        raise ValueError("review notes must be bounded text")
    if form["status"] == "pending":
        if any(form[name] is not None for name in ("reviewer_id", "reviewer_kind", "verdict", "reviewed_at")):
            raise ValueError("pending reviews cannot contain a completed verdict or reviewer")
        return
    _text(form["reviewer_id"], "reviewer_id")
    _choice(form["reviewer_kind"], ("human", "ai"), "reviewer_kind")
    _choice(form["verdict"], ("accepted", "rejected", "uncertain"), "verdict")
    _date(form["reviewed_at"], "reviewed_at")


def _annotation(form, record):
    provenance = form["provenance"]
    _keys(provenance, PROVENANCE_KEYS, "annotation provenance")
    if form["status"] == "pending":
        if any(form[name] is not None for name in ("visibility", "mask", "annotated_at")) or any(value is not None for value in provenance.values()):
            raise ValueError("pending annotations cannot contain completed labels or provenance")
        return False, "annotation_pending", None
    _choice(form["visibility"], ("visible", "partial", "absent", "occluded", "unknown"), "visibility")
    _text(provenance["annotator_id"], "annotator_id")
    _text(provenance["source_reference"], "source_reference", 2048)
    _choice(provenance["annotator_kind"], ("human", "ai", "synthetic"), "annotator_kind")
    _choice(provenance["method"], ("manual_pixels", "synthetic_geometry", "candidate_copy", "ai_generated"), "annotation method")
    for name in ("saw_candidate", "independence_attested"):
        if type(provenance[name]) is not bool:
            raise ValueError(f"{name} must be a declared boolean")
    _date(form["annotated_at"], "annotated_at",
          optional=provenance["annotator_kind"] == "synthetic" or (
              record["source_type"] == "synthetic" and provenance["annotator_kind"] == "ai"))
    visibility = form["visibility"]
    rows = None
    if visibility in ("occluded", "unknown"):
        if form["mask"] is not None:
            raise ValueError("occluded/unknown labels have no evaluable visible-pixel mask")
    else:
        rows = _mask(form["mask"], record)
        area = sum(sum(row) for row in rows)
        if (visibility == "absent") != (area == 0):
            raise ValueError("absent requires an empty mask; visible/partial requires nonempty mask")
    independent = (not provenance["saw_candidate"] and provenance["independence_attested"] and (
        (provenance["annotator_kind"] == "human" and provenance["method"] == "manual_pixels") or
        (record["source_type"] == "synthetic" and provenance["annotator_kind"] == "synthetic" and provenance["method"] == "synthetic_geometry")))
    if not independent:
        return False, "annotation_not_independent", rows
    if visibility in ("occluded", "unknown"):
        return True, f"visibility_{visibility}", rows
    return True, None, rows


def _ratio(numerator, denominator, reason="zero_denominator"):
    return {"numerator": numerator, "denominator": denominator,
            "value": numerator / denominator if denominator else None,
            "undefined_reason": None if denominator else reason}


def _aggregate(results):
    scored = [row for row in results if row["evaluation_status"] == "scored"]
    pixels = {name: sum(row["pixel_counts"][name] for row in scored) for name in ("tp", "fp", "fn", "tn")}
    presence = {name: sum(row["presence"] == name for row in scored) for name in ("tp", "fp", "fn", "tn")}
    ious = [row["iou"] for row in scored if row["iou"] is not None]
    dices = [row["dice"] for row in scored if row["dice"] is not None]
    reason = "no_eligible_annotations" if not scored else "empty_union"
    return {"scored_records": len(scored), "excluded_records": len(results) - len(scored),
            "exclusion_reasons": dict(sorted(Counter(row["excluded_reason"] for row in results if row["excluded_reason"]).items())),
            "pixel_counts": pixels, "micro_iou": _ratio(pixels["tp"], pixels["tp"] + pixels["fp"] + pixels["fn"], reason),
            "micro_dice": _ratio(2 * pixels["tp"], 2 * pixels["tp"] + pixels["fp"] + pixels["fn"], reason),
            "macro_iou": _ratio(sum(ious), len(ious), reason),
            "macro_dice": _ratio(sum(dices), len(dices), reason),
            "macro_excluded_empty_union": sum(row["iou"] is None for row in scored),
            "presence_counts": presence,
            "presence_precision": _ratio(presence["tp"], presence["tp"] + presence["fp"]),
            "presence_recall": _ratio(presence["tp"], presence["tp"] + presence["fn"])}


def evaluate_review_bundle(bundle: dict, reviews=None, annotations=None) -> dict:
    """Validate all forms before returning evaluation; never mutate a bundle.

    Visibility means visible pixels of the designated object. Partial labels
    cover visible pixels only; occluded and unknown are excluded, not negatives.
    Absent masks contribute false-positive pixels and presence negatives. An
    empty/empty pair has undefined IoU/Dice and is excluded from macro averages.
    Review verdicts do not create truth and never gate annotation-based metrics.
    """
    _keys(bundle, {"schema_version", "records", "reviews", "annotations"}, "bundle")
    if type(bundle["schema_version"]) is not int or bundle["schema_version"] != 1:
        raise ValueError("invalid bundle schema version")
    records = _records(bundle["records"], True)
    record_map = {record["record_id"]: record for record in records}
    review_map = _forms(bundle["reviews"] if reviews is None else reviews, record_map, REVIEW_KEYS, "review")
    annotation_map = _forms(bundle["annotations"] if annotations is None else annotations, record_map, ANNOTATION_KEYS, "annotation")
    results = []
    for record in records:
        review, annotation = review_map[record["record_id"]], annotation_map[record["record_id"]]
        _review(review)
        eligible, reason, truth = _annotation(annotation, record)
        row = {name: record[name] for name in ("record_id", "episode_id", "group_id", "split", "source_type", "binding_sha256")}
        row.update(review_status=review["status"], review_verdict=review["verdict"],
                   reviewer_kind=review["reviewer_kind"], annotation_status=annotation["status"],
                   annotation_provenance_eligible=eligible, visibility=annotation["visibility"],
                   evaluation_status="excluded" if reason else "scored", excluded_reason=reason,
                   pixel_counts=None, iou=None, dice=None, presence=None)
        if reason is None:
            predicted = _mask(record["candidate_mask"], record)
            tp = fp = fn = tn = 0
            for pred_row, true_row in zip(predicted, truth):
                for pred, true in zip(pred_row, true_row):
                    if pred and true:
                        tp += 1
                    elif pred:
                        fp += 1
                    elif true:
                        fn += 1
                    else:
                        tn += 1
            union, denominator = tp + fp + fn, 2 * tp + fp + fn
            row.update(pixel_counts={"tp": tp, "fp": fp, "fn": fn, "tn": tn},
                       iou=tp / union if union else None, dice=2 * tp / denominator if denominator else None,
                       presence="tp" if tp + fp and tp + fn else "fp" if tp + fp else "fn" if tp + fn else "tn")
        results.append(row)
    summary = {"record_count": len(results),
               "review_counts": {"pending": sum(row["review_status"] == "pending" for row in results),
                                 "completed": sum(row["review_status"] == "completed" for row in results),
                                 "human_completed": sum(row["review_status"] == "completed" and row["reviewer_kind"] == "human" for row in results),
                                 "ai_completed": sum(row["review_status"] == "completed" and row["reviewer_kind"] == "ai" for row in results)},
               "annotation_counts": dict(sorted(Counter(row["annotation_status"] for row in results).items())),
               "evaluation": _aggregate(results),
               "by_split": {split: _aggregate([row for row in results if row["split"] == split]) for split in SPLITS},
               "by_source_type": {source: _aggregate([row for row in results if row["source_type"] == source]) for source in ("real", "simulation", "synthetic")},
               "metric_scope": "visible-pixel overlap and visible-mask presence, not object identity, metric geometry, or task success",
               "independence_limit": "provenance eligibility is a recorded attestation, not automatic proof of human independence or label correctness",
               "macro_policy": "one equal-weight object/frame per nonempty union; empty/empty excluded; micro pools eligible pixels",
               "human_review_status": "pending" if any(row["review_status"] == "pending" or row["reviewer_kind"] != "human" for row in results) else "completed" if results else "not_evaluable"}
    return {"schema_version": 1, "records": results, "summary": summary}


def make_synthetic_review_benchmark() -> dict:
    """Fixed 4x4 hand-counted examples; labels never inspect the candidate.

    Three groups repeat the same arithmetic cases to exercise split accounting,
    not to estimate generalization. Geometry annotations have no human author.
    Expected counts below are literal independent arithmetic, not scorer output.
    """
    cases = ("perfect", "partial_overlap", "disjoint", "missed", "absent_fp",
             "absent_empty", "occluded", "unknown", "pending", "candidate_copy", "ai_label")
    groups = {}
    for number in range(100):
        group = f"review-synthetic-parent-{number:03d}"
        groups.setdefault(split_group(group), group)
        if len(groups) == 3:
            break
    truth_pixels = {(0, 0), (1, 0)}
    def mask(points):
        return encode_mask([[(x, y) in points for x in range(4)] for y in range(4)])
    records = []
    for split in SPLITS:
        group = groups[split]
        for index, case in enumerate(cases):
            predicted = ({(1, 0), (2, 0)} if case == "partial_overlap" else
                         {(2, 0), (3, 0)} if case == "disjoint" else
                         set() if case in ("missed", "absent_empty") else truth_pixels)
            records.append({"record_id": f"{group}:{case}", "episode_id": f"{group}:{case}",
                            "original_episode_id": group, "group_id": group, "split": split,
                            "source_type": "synthetic", "frame_index": index, "timestamp": float(index),
                            "width": 4, "height": 4, "object_id": 1,
                            "image_sha256": digest({"synthetic_descriptor": case, "group": group}),
                            "candidate_mask": mask(predicted), "candidate_origin": "synthetic"})
    bundle = build_review_bundle(records)
    for annotation in bundle["annotations"]:
        case = annotation["record_id"].rsplit(":", 1)[-1]
        if case == "pending":
            continue
        visibility = "absent" if case.startswith("absent_") else case if case in ("occluded", "unknown") else "partial" if case == "partial_overlap" else "visible"
        annotation.update(status="completed", visibility=visibility,
                          mask=None if visibility in ("occluded", "unknown") else mask(set() if visibility == "absent" else truth_pixels),
                          provenance={"annotator_id": "synthetic-geometry-generator-v1", "annotator_kind": "synthetic",
                                      "method": "synthetic_geometry", "source_reference": f"synthetic:hand-counted-4x4:{case}",
                                      "saw_candidate": False, "independence_attested": True})
        if case == "candidate_copy":
            annotation["provenance"].update(method="candidate_copy", saw_candidate=True, independence_attested=False)
        if case == "ai_label":
            annotation["provenance"].update(annotator_kind="ai", method="ai_generated", independence_attested=False)
    expected = {"per_split": {"record_count": 11, "scored_records": 6, "excluded_records": 5,
                              "pixel_counts": {"tp": 3, "fp": 5, "fn": 5, "tn": 83},
                              "presence_counts": {"tp": 3, "fp": 1, "fn": 1, "tn": 1},
                              "micro_iou": 3 / 13, "micro_dice": 3 / 8,
                              "macro_iou": 4 / 15, "macro_dice": 3 / 10,
                              "macro_denominator": 5},
                "case_iou": {"perfect": 1.0, "partial_overlap": 1 / 3, "disjoint": 0.0,
                             "missed": 0.0, "absent_fp": 0.0, "absent_empty": None},
                "label_scope": "fixed original synthetic visible-pixel geometry; not RGB segmentation truth or model accuracy"}
    return {"bundle": bundle, "expected": expected}
