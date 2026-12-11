"""Build traceable SAM2 review bundles, or evaluate separately supplied records.

Source RGB and candidates stay local. No branch fabricates human review, pixel
annotations, model training, or physical geometry from synthetic verification.
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter
from dataclasses import asdict
import hashlib
import html
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from embodied_data.mask_quality import MaskQCConfig, audit_tracks, encode_mask
from embodied_data.quality import read_json, split_group
from embodied_data.lerobot_adapter import REVISION
from embodied_data.review import (build_review_bundle, evaluate_review_bundle,
    make_synthetic_review_benchmark, digest)
from run_segmentation import extract_frames, visuals, write_json, write_jsonl


def file_hash(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            value.update(chunk)
    return value.hexdigest()


def local_path(path, label):
    resolved = Path(path).resolve()
    base = (ROOT / "data/processed").resolve()
    if resolved == base or not resolved.is_relative_to(base):
        raise ValueError(label + " must stay under this repository's ignored data/processed")
    return resolved


def load_settings(path):
    value = read_json(path)
    if (type(value) is not dict or set(value) != {
            "schema_version", "episode_indices", "frame_indices", "mask_quality"}
            or type(value["schema_version"]) is not int or value["schema_version"] != 1):
        raise ValueError("invalid Day 4 config schema")
    if (type(value["episode_indices"]) is not list
            or any(type(i) is not int for i in value["episode_indices"])
            or value["episode_indices"] != list(range(10))):
        raise ValueError("Day 4 must cover the first ten consecutive episodes")
    if (type(value["frame_indices"]) is not list
            or any(type(i) is not int for i in value["frame_indices"])
            or value["frame_indices"] != [0, 120, 240, 360, 480]):
        raise ValueError("Day 4 has five predeclared original frame indices")
    if type(value["mask_quality"]) is not dict:
        raise ValueError("mask_quality must be an object")
    return value, MaskQCConfig(**value["mask_quality"])


def load_prompts(path):
    value = read_json(path)
    keys = {"schema_version", "source_revision", "coordinate_system", "prompt_source",
            "human_review_status", "objects", "episodes"}
    if (type(value) is not dict or set(value) != keys
            or type(value["schema_version"]) is not int or value["schema_version"] != 1
            or value["source_revision"] != REVISION
            or value["human_review_status"] != "pending"
            or type(value["prompt_source"]) is not str or not value["prompt_source"].strip()
            or value["coordinate_system"] != "original 640x480 RGB pixel x,y; origin top-left"):
        raise ValueError("invalid prompt provenance, revision, coordinates, or review status")
    objects = value["objects"]
    if (type(objects) is not list or len(objects) != 2
            or any(type(o) is not dict or set(o) != {"object_id", "description"}
                or type(o["object_id"]) is not int or type(o["description"]) is not str
                or not o["description"].strip() for o in objects)
            or [o["object_id"] for o in objects] != [1, 2]):
        raise ValueError("two explicit object definitions are required")
    episodes = value["episodes"]
    if (type(episodes) is not list or len(episodes) != 10
            or any(type(e) is not dict or set(e) != {
                "episode_index", "frame_index", "rgb_sha256", "prompts"}
                or type(e["episode_index"]) is not int for e in episodes)
            or [e["episode_index"] for e in episodes] != list(range(10))):
        raise ValueError("prompts must cover the first ten episodes in order")
    for episode in episodes:
        rgb_hash = episode["rgb_sha256"]
        if (type(episode["frame_index"]) is not int or episode["frame_index"] != 0
                or type(rgb_hash) is not str or len(rgb_hash) != 64
                or any(c not in "0123456789abcdef" for c in rgb_hash)):
            raise ValueError("initial prompts require frame 0 and its decoded RGB hash")
        prompts = episode["prompts"]
        if (type(prompts) is not list or len(prompts) != 2
                or any(type(p) is not dict or set(p) != {"object_id", "points", "labels"}
                    or type(p["object_id"]) is not int for p in prompts)
                or [p["object_id"] for p in prompts] != [1, 2]):
            raise ValueError("prompts need ordered unique IDs 1 and 2")
        for prompt in prompts:
            points, labels = prompt["points"], prompt["labels"]
            if (type(points) is not list or len(points) != 1 or type(labels) is not list
                    or len(labels) != 1 or type(labels[0]) is not int or labels != [1]):
                raise ValueError("the fixed protocol uses exactly one positive point per object")
            point = points[0]
            if (type(point) is not list or len(point) != 2
                    or any(type(v) not in (int, float) or not math.isfinite(v) for v in point)
                    or not 0 <= point[0] < 640 or not 0 <= point[1] < 480):
                raise ValueError("prompt point must be finite original-image x,y")
    return value


def _exclusive_text(path, value):
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(value)


def public_report(path, summary):
    _exclusive_text(path, "<!doctype html><html lang='en'><meta charset='utf-8'>"
        "<title>Day 4 review evidence</title><style>body{font:16px system-ui;max-width:1100px;"
        "margin:32px auto;padding:20px}pre{white-space:pre-wrap}</style>"
        "<h1>Review and independent-mask evaluation summary</h1>"
        "<p>Pending review is not acceptance. Synthetic metrics do not measure SAM2 accuracy.</p><pre>"
        + html.escape(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)) + "</pre></html>")


def write_review_pages(output, frame_assets, bundle, object_definitions):
    """Separate a truly candidate-free raw-image page from qualitative review.

    All images are embedded locally. The blind page never contains candidate
    images, masks, point coordinates, or quality scores, even when hidden.
    """
    common = ("<!doctype html><html lang='en'><meta charset='utf-8'><meta name='viewport' "
        "content='width=device-width,initial-scale=1'><style>body{font:16px system-ui;margin:24px auto;"
        "max-width:1400px;padding:16px}img{max-width:100%;height:auto}article{border:1px solid #ccc;"
        "padding:12px;margin:18px 0}.pair{display:grid;grid-template-columns:1fr 1fr;gap:12px}"
        "textarea{width:100%;height:320px;font:13px monospace}button{padding:10px;margin:10px 0}"
        "code{overflow-wrap:anywhere}</style>")
    raw = [common, "<title>Independent annotation: original RGB only</title><h1>Original RGB only</h1>",
        "<p>This page contains no candidate masks or overlays. Draw visible-object boundaries using the original "
        "640×480 pixels; use row-major zero-first integer RLE. Do not infer occluded physical shape. "
        "If you already viewed any candidate for the item, record saw_candidate=true; do not attest blind independence. "
        "Pending fields stay null until a real annotation is made. Save your completed JSON as a new file.</p>"]
    reviewed = [common, "<title>Qualitative review of SAM2 candidates</title><h1>SAM2 candidate review</h1>",
        "<p>Viewing these candidates is qualitative review, not independent pixel ground truth. "
        "AI-assisted prompts and model masks are not human labels. Preserve uncertain outcomes and note "
        "occlusion, identity, boundary, and recoveries. Fill real reviewer identity and timezone-aware date. "
        "A downloaded JSON file is not automatically approved; run the evaluate command to validate it.</p>"]
    descriptions = html.escape(json.dumps(object_definitions, ensure_ascii=False))
    raw.append("<p>Visible-object definitions: <code>" + descriptions + "</code></p>")
    reviewed.append("<p>Visible-object definitions: <code>" + descriptions + "</code></p>")
    for asset in frame_assets:
        image = base64.b64encode((output / asset["original_png"]).read_bytes()).decode("ascii")
        overlay = base64.b64encode((output / asset["overlay_png"]).read_bytes()).decode("ascii")
        heading = html.escape(f"{asset['episode_id']} frame {asset['frame_index']} | PTS {asset['timestamp']:.6f}s")
        ids = html.escape(", ".join(asset["record_ids"]))
        original_tag = "<img alt='Original RGB' src='data:image/png;base64," + image + "'>"
        raw.append(f"<article><h2>{heading}</h2><p><code>{ids}</code></p>{original_tag}</article>")
        reviewed.append(f"<article><h2>{heading}</h2><p><code>{ids}</code></p><div class='pair'>"
            + original_tag + "<img alt='SAM2 candidate overlay' src='data:image/png;base64," + overlay + "'></div></article>")
    def editor(key, filename):
        value = html.escape(json.dumps(bundle[key], ensure_ascii=False, indent=2, allow_nan=False))
        return (f"<h2>{filename}</h2><p>Edit only fields whose observation and provenance you can attest. "
            "Keep record IDs and binding hashes unchanged. Do not replace pending with completed without actual review.</p>"
            f"<textarea id='{key}' spellcheck='false'>{value}</textarea>"
            f"<button onclick=\"saveJSON('{key}','{filename}')\">Download edited JSON</button>")
    js = ("<script>function saveJSON(id,name){try{let v=JSON.parse(document.getElementById(id).value);"
        "let u=URL.createObjectURL(new Blob([JSON.stringify(v,null,2)+'\\n'],{type:'application/json'}));"
        "let a=document.createElement('a');a.href=u;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(u),1000);"
        "}catch(e){alert('Invalid JSON: '+e.message);}}</script></html>")
    raw.extend([editor("annotations", "annotations.completed.json"), js])
    reviewed.extend([editor("reviews", "reviews.completed.json"), js])
    _exclusive_text(output / "blind-annotation.html", "\n".join(raw))
    _exclusive_text(output / "local-review.html", "\n".join(reviewed))


def records_for_episode(episode, frame_map, predictions):
    if len(predictions) != len(frame_map):
        raise ValueError("model must return every sampled frame")
    frames, records = [], []
    group = f"aloha-{episode:06d}"
    for position, (prediction, source) in enumerate(zip(predictions, frame_map)):
        if (type(prediction) is not dict or set(prediction) != {"sample_index", "objects"}
                or type(prediction["sample_index"]) is not int or prediction["sample_index"] != position
                or type(prediction["objects"]) is not list
                or any(type(o) is not dict or set(o) != {"object_id", "mask"}
                    or type(o["object_id"]) is not int for o in prediction["objects"])
                or [o["object_id"] for o in prediction["objects"]] != [1, 2]):
            raise ValueError("model sample ordering or object IDs differ from the contract")
        objects = []
        for item in prediction["objects"]:
            mask = item["mask"]
            if getattr(mask, "shape", None) != (480, 640) or str(getattr(mask, "dtype", None)) != "bool":
                raise ValueError("model mask must be boolean original-resolution H,W")
            rle = encode_mask(mask.tolist())
            objects.append({"object_id": item["object_id"], "mask": rle})
            records.append({"record_id": f"{group}:f{source['frame_index']:06d}:o{item['object_id']}",
                "episode_id": group, "original_episode_id": group, "group_id": group,
                "split": split_group(group), "source_type": "simulation",
                "frame_index": source["frame_index"], "timestamp": source["timestamp"],
                "width": 640, "height": 480, "object_id": item["object_id"],
                "image_sha256": source["rgb_sha256"], "candidate_mask": rle, "candidate_origin": "sam2"})
        frames.append({"frame_index": source["frame_index"], "timestamp": source["timestamp"],
            "width": 640, "height": 480, "objects": objects})
    return frames, records


def _save_bundle(output, bundle, evaluation):
    write_json(output / "review_bundle.json", bundle)
    write_json(output / "reviews.template.json", bundle["reviews"])
    write_json(output / "annotations.template.json", bundle["annotations"])
    write_json(output / "evaluation.json", evaluation)


def verify_synthetic_expectations(benchmark, evaluation):
    expected = benchmark["expected"]
    for split in ("development", "validation", "test"):
        actual = evaluation["summary"]["by_split"][split]
        for key in ("scored_records", "excluded_records", "pixel_counts", "presence_counts"):
            if actual[key] != expected["per_split"][key]:
                raise ValueError("synthetic independent expectation failed: " + split + ":" + key)
        for key in ("micro_iou", "micro_dice", "macro_iou", "macro_dice"):
            value = actual[key]["value"]
            if value is None or not math.isclose(value, expected["per_split"][key], rel_tol=0, abs_tol=1e-12):
                raise ValueError("synthetic overlap arithmetic disagrees with independent expected values")
        if actual["macro_iou"]["denominator"] != expected["per_split"]["macro_denominator"]:
            raise ValueError("synthetic macro denominator differs")
    for row in evaluation["records"]:
        case = row["record_id"].rsplit(":", 1)[-1]
        if case in expected["case_iou"] and row["iou"] != expected["case_iou"][case]:
            raise ValueError("synthetic case IoU differs from its independent arithmetic")


def run(mode, output, config_path, prompts_path, model_dir, data_dir):
    output = Path(output).resolve()
    if output.exists():
        raise ValueError("output exists; preserve the previous evidence and choose a new directory")
    if mode not in ("source", "synthetic"):
        raise ValueError("generation mode must be source or synthetic")
    if mode == "source":
        local_path(output, "source output")
    settings, qc_config = load_settings(config_path)
    config_sha = file_hash(config_path)
    summary = {"schema_version": 1, "mode": mode, "config_sha256": config_sha,
        "is_model_training": False,
        "limitations": ["Review flags are not independent anomaly truth or physical failures.",
            "Independent source pixel accuracy requires actual eligible annotation; pending is not acceptance.",
            "Only sparse frames are modeled. More episodes of one task do not prove new scene coverage.",
            "No depth, calibration, VLM, physical velocity, 6D pose, or robot success evaluation."]}
    if mode == "synthetic":
        benchmark = make_synthetic_review_benchmark()
        bundle = benchmark["bundle"]
        evaluation = evaluate_review_bundle(bundle)
        verify_synthetic_expectations(benchmark, evaluation)
        output.mkdir(parents=True)
        _save_bundle(output, bundle, evaluation)
        write_json(output / "expected.json", benchmark["expected"])
        summary.update(source_type="original_synthetic_masks", model_inference_performed=False,
            benchmark_expected=benchmark["expected"], evaluation=evaluation["summary"],
            benchmark_matches_expected=True,
            synthetic_scope="Independent analytic mask/review cases; no source RGB or SAM2 accuracy claim.",
            input_unchanged_during_run=True)
        provenance = {"schema_version": 1, "mode": mode, "bundle_sha256": file_hash(output / "review_bundle.json"),
            "images": [], "image_hash_scope": "Synthetic source descriptions, not real RGB images."}
    else:
        from PIL import Image
        from embodied_data.day4_source import verify_day4_dataset_files, load_day4_episodes
        from embodied_data.sam2_backend import Sam2Tracker
        prompts = load_prompts(prompts_path)
        prompts_sha = file_hash(prompts_path)
        source_hashes = verify_day4_dataset_files(data_dir)
        episodes, source_audit = load_day4_episodes(data_dir)
        if ([e["episode_id"] for e in episodes] != [f"aloha-{i:06d}" for i in range(10)]
                or any(e["group_id"] != e["episode_id"] or e["split"] != split_group(e["group_id"])
                    for e in episodes)):
            raise ValueError("source episode/group/split audit differs from the fixed ten episodes")
        tracker = Sam2Tracker(model_dir)
        output.mkdir(parents=True)
        all_records, assets, episode_reports = [], [], []
        for item, normalized in zip(prompts["episodes"], episodes):
            episode = item["episode_index"]
            video = Path(data_dir) / f"videos/chunk-000/observation.images.top/episode_{episode:06d}.mp4"
            arrays, frame_map = extract_frames(video, settings["frame_indices"])
            if frame_map[0]["rgb_sha256"] != item["rgb_sha256"]:
                raise ValueError("initial prompt image hash differs from the actual source RGB")
            predictions = list(tracker.track(arrays, item["prompts"]))
            frames, records = records_for_episode(episode, frame_map, predictions)
            all_records.extend(records)
            quality = audit_tracks(frames, qc_config)
            directory = output / f"episode-{episode:06d}"
            directory.mkdir()
            (directory / "originals").mkdir()
            overlay_names = visuals(directory / "overlays", arrays, frames, episode)
            for array, frame, source, overlay_name in zip(arrays, frames, frame_map, overlay_names):
                name = f"frame-{frame['frame_index']:04d}.png"
                path = directory / "originals" / name
                Image.fromarray(array).save(path)
                asset = {"episode_id": normalized["episode_id"], **source,
                    "original_png": path.relative_to(output).as_posix(), "original_png_sha256": file_hash(path),
                    "overlay_png": (directory / "overlays" / overlay_name).relative_to(output).as_posix(),
                    "overlay_png_sha256": file_hash(directory / "overlays" / overlay_name),
                    "record_ids": [r["record_id"] for r in records if r["frame_index"] == frame["frame_index"]]}
                assets.append(asset)
            write_json(directory / "frame_map.json", frame_map)
            write_jsonl(directory / "masks.jsonl", frames)
            write_json(directory / "quality.json", quality)
            write_json(directory / "prompts.json", {"prompt_source": prompts["prompt_source"],
                "human_review_status": "pending", **item})
            episode_reports.append({"episode_id": normalized["episode_id"], "group_id": normalized["group_id"],
                "split": normalized["split"], **quality["summary"]})
            print(json.dumps({"progress": "clip_completed", "episode_index": episode,
                "sampled_frames": len(frame_map), "mask_records": len(records)}), file=sys.stderr, flush=True)
        bundle = build_review_bundle(all_records)
        evaluation = evaluate_review_bundle(bundle)
        _save_bundle(output, bundle, evaluation)
        write_json(output / "frame_assets.json", assets)
        write_review_pages(output, assets, bundle, prompts["objects"])
        if source_hashes != verify_day4_dataset_files(data_dir) or prompts_sha != file_hash(prompts_path):
            raise ValueError("source or prompt input changed during inference")
        tracker.verify_unchanged()
        source_audit["source_integrity"] = "verified_against_official_manifest_before_and_after_generation"
        flags = Counter()
        for report in episode_reports:
            flags.update(report.get("flags_count", {}))
        summary.update(source_type="simulation", source_revision=REVISION,
            input_sha256=source_hashes, source_audit=source_audit,
            model=tracker.metadata(), model_inference_performed=True,
            prompt_config_sha256=prompts_sha, prompt_source=prompts["prompt_source"],
            source_episode_count=len(episodes), source_frame_count=sum(len(e["frames"]) for e in episodes),
            sampled_frame_count=len(assets), object_mask_count=len(all_records),
            episode_indices=settings["episode_indices"], frame_indices=settings["frame_indices"],
            group_split_counts=dict(sorted(Counter(e["split"] for e in episodes).items())),
            mask_quality=asdict(qc_config), mask_qc_flags=dict(sorted(flags.items())),
            human_review_status="pending", source_mask_accuracy=None, source_anomaly_recall=None,
            evaluation=evaluation["summary"], input_unchanged_during_run=True,
            image_hash_scope="SHA256 of decoded original RGB24 C-order bytes; PNG file hashes recorded separately.",
            sampling="Five original frames per episode; actual decoded PTS, nominal 2.4 s spacing, not full-video inference.")
        provenance = {"schema_version": 1, "mode": mode,
            "bundle_sha256": file_hash(output / "review_bundle.json"), "images": assets,
            "source_revision": REVISION, "input_sha256": source_hashes,
            "model": tracker.metadata(), "config_sha256": config_sha, "prompt_config_sha256": prompts_sha,
            "image_hash_scope": summary["image_hash_scope"]}
    if config_sha != file_hash(config_path):
        raise ValueError("config changed during generation")
    write_json(output / "bundle_provenance.json", provenance)
    write_json(output / "summary.json", summary)
    public_report(output / "report.html", summary)
    return summary


def evaluate_saved(bundle_path, output, reviews_path=None, annotations_path=None):
    bundle_path = local_path(bundle_path, "input bundle")
    output = local_path(output, "evaluation output")
    if output.exists():
        raise ValueError("output exists; do not overwrite review history")
    inputs = [bundle_path, bundle_path.parent / "bundle_provenance.json"]
    for path in (reviews_path, annotations_path):
        if path is not None:
            inputs.append(local_path(path, "review/annotation input"))
    before = {str(path): file_hash(path) for path in inputs}
    provenance = read_json(inputs[1])
    if provenance.get("bundle_sha256") != before[str(bundle_path)]:
        raise ValueError("bundle differs from the original generated provenance")
    bundle = read_json(bundle_path)
    image_inputs = []
    if provenance.get("mode") == "source":
        if any(r.get("source_type") != "simulation" or r.get("candidate_origin") != "sam2"
                for r in bundle["records"]):
            raise ValueError("source provenance must contain only simulation SAM2 records")
        from PIL import Image
        records = {r["record_id"]: r for r in bundle["records"]}
        covered = set()
        for asset in provenance["images"]:
            for key in ("original_png", "overlay_png"):
                path = (bundle_path.parent / asset[key]).resolve()
                if not path.is_relative_to(bundle_path.parent.resolve()):
                    raise ValueError("image asset escapes the original bundle directory")
                if file_hash(path) != asset[key + "_sha256"]:
                    raise ValueError("original image or candidate overlay changed")
                image_inputs.append(path)
            original = bundle_path.parent / asset["original_png"]
            with Image.open(original) as image:
                if image.mode != "RGB" or image.size != (asset["width"], asset["height"]):
                    raise ValueError("original PNG changed dimensions or color mode")
                rgb_hash = hashlib.sha256(image.tobytes()).hexdigest()
            if rgb_hash != asset["rgb_sha256"]:
                raise ValueError("original PNG RGB bytes differ from source decoding")
            for record_id in asset["record_ids"]:
                if record_id in covered or record_id not in records:
                    raise ValueError("duplicate or unknown record in image binding")
                record = records[record_id]
                if (record["image_sha256"] != rgb_hash or record["frame_index"] != asset["frame_index"]
                        or record["episode_id"] != asset["episode_id"]
                        or digest([record[k] for k in ("timestamp", "width", "height")])
                        != digest([asset[k] for k in ("timestamp", "width", "height")])):
                    raise ValueError("record is bound to a different source image")
                covered.add(record_id)
        if covered != set(records):
            raise ValueError("not every record has an independently stored original image")
    elif provenance.get("mode") == "synthetic":
        if any(r.get("source_type") != "synthetic" or r.get("candidate_origin") != "synthetic"
                for r in bundle["records"]):
            raise ValueError("synthetic provenance cannot bypass source image verification")
    else:
        raise ValueError("unknown original bundle mode")
    before.update({str(path): file_hash(path) for path in image_inputs})
    reviews = read_json(reviews_path) if reviews_path is not None else None
    annotations = read_json(annotations_path) if annotations_path is not None else None
    evaluation = evaluate_review_bundle(bundle, reviews=reviews, annotations=annotations)
    if any(file_hash(Path(path)) != expected for path, expected in before.items()):
        raise ValueError("input changed during evaluation")
    submitted = {}
    for name, path in (("reviews", reviews_path), ("annotations", annotations_path)):
        if path is not None:
            raw = Path(path).read_bytes()
            if hashlib.sha256(raw).hexdigest() != before[str(local_path(path, "submitted input"))]:
                raise ValueError("submitted input changed before archival")
            submitted[name] = raw
    output.mkdir(parents=True)
    write_json(output / "evaluation.json", evaluation)
    # Preserve submitted payloads and the defaults actually used, in a new directory.
    write_json(output / "reviews.used.json", bundle["reviews"] if reviews is None else reviews)
    write_json(output / "annotations.used.json", bundle["annotations"] if annotations is None else annotations)
    for name, raw in submitted.items():
        with (output / (name + ".submitted.json")).open("xb") as stream:
            stream.write(raw)
    write_json(output / "input_hashes.json", {"bundle_sha256": before[str(bundle_path)],
        "provenance_sha256": before[str(inputs[1])],
        "reviews_sha256": before[str(local_path(reviews_path, "review input"))] if reviews_path else None,
        "annotations_sha256": before[str(local_path(annotations_path, "annotation input"))] if annotations_path else None,
        "used_default_reviews": reviews is None, "used_default_annotations": annotations is None,
        "input_unchanged_during_run": True, "verified_image_files": len(image_inputs)})
    summary = {"schema_version": 1, "mode": "evaluate", "original_mode": provenance["mode"],
        "bundle_sha256": before[str(bundle_path)], "evaluation": evaluation["summary"],
        "model_inference_performed": False, "is_model_training": False,
        "input_unchanged_during_run": True,
        "limitations": ["Completed JSON records are provenance attestations, not proof of human behavior.",
            "Qualitative approval is not pixel truth; only eligible independent annotations enter pixel metrics.",
            "No candidate or original input is modified; missing submissions retain bundle defaults."]}
    write_json(output / "summary.json", summary)
    public_report(output / "report.html", summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("synthetic", "source", "evaluate"), default="synthetic")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/day4.json")
    parser.add_argument("--prompts", type=Path, default=ROOT / "configs/day4_source_prompts.json")
    parser.add_argument("--model-dir", type=Path, default=ROOT / "checkpoints/sam2-tiny")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/raw/aloha-v21-day4")
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--reviews", type=Path)
    parser.add_argument("--annotations", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.mode == "evaluate":
            if args.bundle is None:
                raise ValueError("evaluate requires --bundle")
            summary = evaluate_saved(args.bundle, args.output, args.reviews, args.annotations)
        else:
            if any(p is not None for p in (args.bundle, args.reviews, args.annotations)):
                raise ValueError("--bundle/--reviews/--annotations are only for evaluate mode")
            summary = run(args.mode, args.output, args.config, args.prompts, args.model_dir, args.data_dir)
        print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    except Exception as exc:
        print(f"review pipeline failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
