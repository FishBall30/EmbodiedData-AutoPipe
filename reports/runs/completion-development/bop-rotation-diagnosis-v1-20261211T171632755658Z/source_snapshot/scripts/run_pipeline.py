"""Run field/time QC; never discard source episodes or claim model annotation."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import html
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from embodied_data.benchmark import run_benchmark
from embodied_data.quality import QCConfig, audit_episode, read_json, verify_split_isolation


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8", newline="\n")


def write_jsonl(path: Path, rows) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def write_html(path: Path, report: dict) -> None:
    # A self-contained local report, no external scripts, network or model output.
    def table(mapping):
        return "<table><tr><th>Field</th><th>Value</th></tr>" + "".join(
            f"<tr><td>{html.escape(str(key))}</td><td>{html.escape(str(value))}</td></tr>"
            for key, value in mapping.items()) + "</table>"
    sections = ["<h1>Episode field and time quality report</h1>",
                "<p>Rule-generated findings. No SAM, VLM, depth or 6D inference. Unknown is not pass.</p>",
                table({"mode": report["mode"], "source_type": report["source_type"],
                       "episodes_or_cases": report["episode_count"], "rows": report["frame_count"]}),
                "<h2>Status</h2>", table(report["status_counts"]),
                "<h2>Alert codes</h2>", table(report["alert_counts"]),
                "<h2>Checks by status</h2>", table(report["check_status_counts"]),
                "<h2>Group split and coverage</h2>", table(report["coverage"])]
    if report.get("benchmark"):
        sections += ["<h2>Synthetic injection benchmark</h2>",
                     "<p>Each case/type is one binary sample. A repeated frame alert is counted once per case. "
                     "Weak injected gaps may be missed; this is not real robot-fault recall.</p>",
                     table(report["benchmark"]["splits"]["test"]["any_flag"])]
    sections += ["<h2>Scope</h2>", "<ul>" + "".join("<li>" + html.escape(item) + "</li>" for item in report["limitations"]) + "</ul>"]
    path.write_text("<!doctype html><html lang='en'><meta charset='utf-8'><meta name='viewport' content='width=device-width'>"
                    "<title>Episode quality report</title><style>body{font:16px system-ui;max-width:980px;margin:40px auto;padding:0 20px;color:#172437;background:#f7f9fc}"
                    "table{border-collapse:collapse;width:100%;background:white;margin:16px 0}th,td{border:1px solid #ccd5e0;padding:9px;text-align:left}"
                    "h1,h2{color:#173f66}li{margin:8px 0}</style><body>" + "".join(sections) + "</body></html>", encoding="utf-8", newline="\n")


def run(mode: str, output: Path, config_path: Path, data_dir: Path | None = None) -> dict:
    output = output.resolve()
    if output.exists():
        raise ValueError("output exists; choose a new directory to preserve previous evidence")
    if mode == "source" and not output.is_relative_to((ROOT / "data/processed").resolve()):
        raise ValueError("source frame-level output must stay under this repository's ignored data/processed")
    raw_config = read_json(config_path)
    if not isinstance(raw_config, dict) or set(raw_config) != {"gap_factor", "alignment_tolerance_s"}:
        raise ValueError("configuration has missing or unexpected keys")
    config = QCConfig(**raw_config)
    config_sha = hashlib.sha256(config_path.read_bytes()).hexdigest()
    source_audit, benchmark, manifests = None, None, None
    if mode == "synthetic":
        if data_dir is not None:
            raise ValueError("synthetic mode uses only the versioned original fixture")
        fixture = ROOT / "data/samples/episodes.json"
        parents = read_json(fixture)
        input_hashes = {"data/samples/episodes.json": hashlib.sha256(fixture.read_bytes()).hexdigest()}
        episodes, manifests, predictions, benchmark = run_benchmark(parents, config)
    else:
        from embodied_data.lerobot_adapter import load_episodes, verify_dataset_files
        data_dir = (data_dir or ROOT / "data/raw/aloha-v21").resolve()
        input_hashes = verify_dataset_files(data_dir)
        episodes, source_audit = load_episodes(data_dir)
        source_audit["source_integrity"] = "all_ten_files_verified_against_pinned_official_hashes"
        verify_split_isolation(episodes)
        predictions = [audit_episode(episode, config) for episode in episodes]
    output.mkdir(parents=True, exist_ok=False)
    normalized = output / "episodes"
    normalized.mkdir()
    for number, episode in enumerate(episodes):
        write_json(normalized / f"episode_{number:04d}.json", episode)
    write_jsonl(output / "predictions.jsonl", predictions)
    if manifests is not None:
        for manifest in manifests:
            manifest["injector_source_path"] = "src/embodied_data/benchmark.py"
            manifest["injector_source_sha256"] = hashlib.sha256((ROOT / "src/embodied_data/benchmark.py").read_bytes()).hexdigest()
        write_jsonl(output / "injection_manifest.jsonl", manifests)
    checks = Counter(f"{name}/{value['status']}" for row in predictions for name, value in row["checks"].items())
    alerts = Counter(alert["code"] for row in predictions for alert in row["alerts"])
    parent_ids = {e["original_episode_id"] for e in episodes}
    split_counts = Counter(e["split"] for e in episodes)
    report = {"schema_version": 1, "mode": mode, "source_type": "synthetic" if mode == "synthetic" else "simulation",
              "config": asdict(config), "config_sha256": config_sha, "input_sha256": input_hashes,
              "episode_count": len(episodes), "original_episode_count": len(parent_ids),
              "frame_count": sum(len(e["frames"]) for e in episodes),
              "status_counts": dict(sorted(Counter(row["status"] for row in predictions).items())),
              "alert_counts": dict(sorted(alerts.items())), "check_status_counts": dict(sorted(checks.items())),
              "coverage": {"split_case_counts": {split: split_counts[split] for split in ("development", "validation", "test")},
                           "task_counts": dict(sorted(Counter(e["task"] or "unknown" for e in episodes).items())),
                           "material_unknown": len(episodes), "lighting_unknown": len(episodes),
                           "occlusion_unknown": len(episodes), "original_groups": len({e["group_id"] for e in episodes})},
              "source_audit": source_audit, "benchmark": benchmark,
              "ground_truth_for_original_source": None,
              "limitations": ["Field/time pass does not establish task success, physical plausibility or safety.",
                              "Simulation, original synthetic fixtures and real robot data are distinct origins.",
                              "State/action units may be unknown; no physical speed, acceleration, jerk or XYZ is computed.",
                              "No segmentation, depth inference, calibration, contact or 6D pose module was run.",
                              "A frame-index or timestamp gap is evidence of a sequence inconsistency, not proof of sensor frame loss.",
                              "Source episodes have no independently reviewed anomaly truth; no real-anomaly recall is reported."]}
    if config_sha != hashlib.sha256(config_path.read_bytes()).hexdigest():
        raise ValueError("configuration changed during processing")
    if mode == "synthetic":
        unchanged = input_hashes["data/samples/episodes.json"] == hashlib.sha256(fixture.read_bytes()).hexdigest()
    else:
        unchanged = input_hashes == verify_dataset_files(data_dir)
    if not unchanged:
        raise ValueError("input files changed during processing")
    report["input_unchanged_during_run"] = True
    write_json(output / "summary.json", report)
    write_html(output / "report.html", report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("synthetic", "source"), default="synthetic")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/day2.json")
    parser.add_argument("--data-dir", type=Path)
    args = parser.parse_args()
    try:
        report = run(args.mode, args.output, args.config, args.data_dir)
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    except Exception as exc:
        print(f"pipeline failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
