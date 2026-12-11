"""CLI and file-binding checks; fixtures are synthetic, never human review."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
spec = importlib.util.spec_from_file_location("day4_review_cli", ROOT / "scripts/run_review.py")
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)
from embodied_data.mask_quality import encode_mask
from embodied_data.review import build_review_bundle, make_synthetic_review_benchmark, evaluate_review_bundle


class ReviewPipelineTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.processed = self.root / "data/processed"
        self.processed.mkdir(parents=True)
        self.config = ROOT / "configs/day4.json"

    def json_file(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, allow_nan=False), encoding="utf-8")
        return path

    def prompt_fixture(self):
        value = json.loads((ROOT / "configs/day3_source_prompts.json").read_text(encoding="utf-8"))
        first = value["episodes"][0]
        value["episodes"] = [{**deepcopy(first), "episode_index": i, "rgb_sha256": "a" * 64} for i in range(10)]
        return value

    def source_bundle(self, name="bundle"):
        from PIL import Image
        directory = self.processed / name
        directory.mkdir()
        image = Image.new("RGB", (2, 2), (180, 20, 10))
        original = directory / "original.png"
        overlay = directory / "overlay.png"
        image.save(original)
        Image.new("RGB", (2, 2), (0, 255, 0)).save(overlay)
        rgb_sha = hashlib.sha256(image.tobytes()).hexdigest()
        record = {"record_id": "test-only-source:f0:o1", "episode_id": "test-only-source",
            "original_episode_id": "test-only-source", "group_id": "test-only-source",
            "split": "development", "source_type": "simulation", "frame_index": 0,
            "timestamp": 0.0, "width": 2, "height": 2, "object_id": 1,
            "image_sha256": rgb_sha, "candidate_mask": encode_mask([[True, False], [False, False]]),
            "candidate_origin": "sam2"}
        bundle = build_review_bundle([record])
        bundle_path = self.json_file(directory / "review_bundle.json", bundle)
        asset = {"episode_id": record["episode_id"], "frame_index": 0, "timestamp": 0.0,
            "width": 2, "height": 2, "rgb_sha256": rgb_sha,
            "original_png": "original.png", "original_png_sha256": cli.file_hash(original),
            "overlay_png": "overlay.png", "overlay_png_sha256": cli.file_hash(overlay),
            "record_ids": [record["record_id"]]}
        provenance = {"schema_version": 1, "mode": "source",
            "bundle_sha256": cli.file_hash(bundle_path), "images": [asset]}
        self.json_file(directory / "bundle_provenance.json", provenance)
        return directory, bundle, asset

    def test_fixed_configuration_rejects_bool_and_reordered_or_missing_episode(self):
        settings, _ = cli.load_settings(self.config)
        self.assertEqual(settings["frame_indices"], [0, 120, 240, 360, 480])
        for key, value in (("episode_indices", [False, *range(1, 10)]),
                ("episode_indices", list(range(9))), ("episode_indices", list(reversed(range(10)))),
                ("frame_indices", [0, 40, 80, 120, 160])):
            with self.subTest(key=key, value=value):
                changed = deepcopy(settings)
                changed[key] = value
                path = self.json_file(self.root / "config.json", changed)
                with self.assertRaises(ValueError):
                    cli.load_settings(path)

    def test_prompt_manifest_binding_and_exact_coverage(self):
        prompt = self.prompt_fixture()
        path = self.json_file(self.root / "prompts.json", prompt)
        self.assertEqual(len(cli.load_prompts(path)["episodes"]), 10)
        cases = []
        bad = deepcopy(prompt); bad["episodes"][-1]["episode_index"] = 8; cases.append(bad)
        bad = deepcopy(prompt); bad["episodes"][0]["rgb_sha256"] = "x" * 64; cases.append(bad)
        bad = deepcopy(prompt); bad["episodes"][0]["prompts"][0]["points"] = [[640, 10]]; cases.append(bad)
        bad = deepcopy(prompt); bad["episodes"][0]["prompts"][0]["labels"] = [True]; cases.append(bad)
        bad = deepcopy(prompt); bad["human_review_status"] = "completed"; cases.append(bad)
        bad = deepcopy(prompt); bad["episodes"][0]["unexpected"] = 1; cases.append(bad)
        for number, bad in enumerate(cases):
            with self.subTest(case=number):
                self.json_file(path, bad)
                with self.assertRaises(ValueError):
                    cli.load_prompts(path)

    def test_records_use_original_frame_and_rgb_hash(self):
        import numpy as np
        mask = np.zeros((480, 640), dtype=np.bool_)
        mask[12, 15] = True
        mapping = [{"frame_index": 120, "timestamp": 2.4, "rgb_sha256": "b" * 64}]
        predicted = [{"sample_index": 0, "objects": [
            {"object_id": 1, "mask": mask}, {"object_id": 2, "mask": mask.copy()}]}]
        frames, records = cli.records_for_episode(3, mapping, predicted)
        self.assertEqual(frames[0]["frame_index"], 120)
        self.assertEqual(records[0]["image_sha256"], "b" * 64)
        self.assertEqual(records[0]["timestamp"], 2.4)
        self.assertEqual(records[0]["record_id"], "aloha-000003:f000120:o1")
        self.assertEqual(records[0]["group_id"], records[0]["original_episode_id"])
        self.assertEqual(len(build_review_bundle(records)["annotations"]), 2)

    def test_model_omissions_wrong_ids_and_nonboolean_masks_are_rejected(self):
        import numpy as np
        mapping = [{"frame_index": 0, "timestamp": 0.0, "rgb_sha256": "c" * 64}]
        mask = np.zeros((480, 640), dtype=np.bool_)
        good = {"sample_index": 0, "objects": [{"object_id": 1, "mask": mask}, {"object_id": 2, "mask": mask}]}
        variants = [[], [{**good, "sample_index": 1}], [{**good, "sample_index": False}],
            [{**good, "objects": list(reversed(good["objects"]))}],
            [{**good, "objects": [{"object_id": 1, "mask": mask.astype("uint8")}, good["objects"][1]]}]]
        for case in variants:
            with self.subTest(case=repr(case)[:80]):
                with self.assertRaises(ValueError):
                    cli.records_for_episode(0, mapping, case)

    def test_synthetic_cli_runs_from_other_cwd_and_refuses_overwrite(self):
        output = self.root / "synthetic"
        command = [sys.executable, str(ROOT / "scripts/run_review.py"), "--mode", "synthetic", "--output", str(output)]
        first = subprocess.run(command, cwd=self.root, capture_output=True, text=True, encoding="utf-8", timeout=30)
        self.assertEqual(first.returncode, 0, first.stderr)
        summary = json.loads(first.stdout)
        self.assertFalse(summary["model_inference_performed"])
        self.assertEqual(summary["evaluation"]["record_count"], 33)
        self.assertTrue(summary["benchmark_matches_expected"])
        before = cli.file_hash(output / "review_bundle.json")
        second = subprocess.run(command, cwd=self.root, capture_output=True, text=True, encoding="utf-8", timeout=30)
        self.assertEqual(second.returncode, 2)
        self.assertEqual(before, cli.file_hash(output / "review_bundle.json"))

    def test_synthetic_arithmetic_cannot_silently_change(self):
        benchmark = make_synthetic_review_benchmark()
        evaluation = evaluate_review_bundle(benchmark["bundle"])
        cli.verify_synthetic_expectations(benchmark, evaluation)
        evaluation["summary"]["by_split"]["test"]["pixel_counts"]["tp"] += 1
        with self.assertRaises(ValueError):
            cli.verify_synthetic_expectations(benchmark, evaluation)

    def test_source_output_outside_ignored_directory_is_rejected_before_loading(self):
        with patch.object(cli, "ROOT", self.root):
            with self.assertRaisesRegex(ValueError, "ignored"):
                cli.run("source", self.root / "public", self.config, self.root / "missing", self.root / "model", self.root / "raw")
        self.assertFalse((self.root / "public").exists())

    def test_pending_source_evaluation_preserves_inputs_and_has_null_accuracy(self):
        directory, bundle, _ = self.source_bundle()
        before = {p.name: cli.file_hash(p) for p in directory.iterdir()}
        with patch.object(cli, "ROOT", self.root):
            summary = cli.evaluate_saved(directory / "review_bundle.json", self.processed / "evaluation")
        metrics = summary["evaluation"]["evaluation"]
        self.assertEqual(metrics["scored_records"], 0)
        self.assertIsNone(metrics["micro_iou"]["value"])
        self.assertEqual(summary["evaluation"]["review_counts"]["pending"], 1)
        self.assertFalse(summary["model_inference_performed"])
        self.assertEqual(before, {p.name: cli.file_hash(p) for p in directory.iterdir()})
        used = json.loads((self.processed / "evaluation/annotations.used.json").read_text(encoding="utf-8"))
        self.assertEqual(used, bundle["annotations"])

    def test_supplied_review_does_not_promote_pixels_and_omitted_annotation_is_retained(self):
        directory, bundle, _ = self.source_bundle()
        reviews = deepcopy(bundle["reviews"])
        reviews[0].update(status="completed", reviewer_id="synthetic-test-ai", reviewer_kind="ai",
            verdict="accepted", reviewed_at="2026-12-07T00:00:00+08:00", notes="Unit-test fixture, not actual review.")
        path = self.json_file(self.processed / "review.json", reviews)
        with patch.object(cli, "ROOT", self.root):
            result = cli.evaluate_saved(directory / "review_bundle.json", self.processed / "evaluation", path)
        self.assertEqual(result["evaluation"]["review_counts"]["ai_completed"], 1)
        self.assertEqual(result["evaluation"]["evaluation"]["scored_records"], 0)
        self.assertEqual(bundle["reviews"][0]["status"], "pending")
        self.assertEqual(path.read_bytes(), (self.processed / "evaluation/reviews.submitted.json").read_bytes())

    def test_bundle_and_original_image_tampering_are_rejected(self):
        directory, bundle, _ = self.source_bundle()
        path = directory / "review_bundle.json"
        self.json_file(path, {**bundle, "schema_version": 2})
        with patch.object(cli, "ROOT", self.root):
            with self.assertRaisesRegex(ValueError, "provenance"):
                cli.evaluate_saved(path, self.processed / "bad-bundle")
        other, _, _ = self.source_bundle("other")
        with (other / "original.png").open("ab") as stream:
            stream.write(b"changed")
        with patch.object(cli, "ROOT", self.root):
            with self.assertRaisesRegex(ValueError, "changed"):
                cli.evaluate_saved(other / "review_bundle.json", self.processed / "bad-image")
        self.assertFalse((self.processed / "bad-image").exists())

    def test_false_synthetic_provenance_cannot_bypass_source_image_validation(self):
        directory, _, _ = self.source_bundle()
        path = directory / "bundle_provenance.json"
        provenance = json.loads(path.read_text(encoding="utf-8"))
        provenance["mode"] = "synthetic"
        provenance["images"] = []
        self.json_file(path, provenance)
        with patch.object(cli, "ROOT", self.root):
            with self.assertRaisesRegex(ValueError, "cannot bypass"):
                cli.evaluate_saved(directory / "review_bundle.json", self.processed / "forged")
        self.assertFalse((self.processed / "forged").exists())

    def test_self_consistent_bundle_with_wrong_image_dimensions_is_rejected(self):
        directory, bundle, _ = self.source_bundle()
        record = {key: value for key, value in bundle["records"][0].items()
            if key not in ("candidate_mask_sha256", "binding_sha256")}
        record.update(width=1, height=4, candidate_mask=encode_mask([[True], [False], [False], [False]]))
        changed = build_review_bundle([record])
        path = self.json_file(directory / "review_bundle.json", changed)
        provenance_path = directory / "bundle_provenance.json"
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
        provenance["bundle_sha256"] = cli.file_hash(path)
        self.json_file(provenance_path, provenance)
        with patch.object(cli, "ROOT", self.root):
            with self.assertRaisesRegex(ValueError, "different source image"):
                cli.evaluate_saved(path, self.processed / "wrong-dimensions")
        self.assertFalse((self.processed / "wrong-dimensions").exists())

    def test_review_binding_mismatch_is_rejected_without_output(self):
        directory, bundle, _ = self.source_bundle()
        reviews = deepcopy(bundle["reviews"])
        reviews[0]["binding_sha256"] = "0" * 64
        path = self.json_file(self.processed / "wrong.json", reviews)
        with patch.object(cli, "ROOT", self.root):
            with self.assertRaises(ValueError):
                cli.evaluate_saved(directory / "review_bundle.json", self.processed / "bad", path)
        self.assertFalse((self.processed / "bad").exists())

    def test_evaluation_inputs_and_output_are_local_and_do_not_overwrite(self):
        directory, _, _ = self.source_bundle()
        with patch.object(cli, "ROOT", self.root):
            with self.assertRaises(ValueError):
                cli.evaluate_saved(directory / "review_bundle.json", self.root / "public")
            with self.assertRaises(ValueError):
                cli.evaluate_saved(self.root / "outside.json", self.processed / "new")
            with self.assertRaises(ValueError):
                cli.evaluate_saved(directory / "review_bundle.json", directory)

    def test_blind_page_never_contains_candidate_image_or_pixel_mask(self):
        import base64
        directory, bundle, asset = self.source_bundle()
        cli.write_review_pages(directory, [asset], bundle, [{"object_id": 1, "description": "test <object>"}])
        blind = (directory / "blind-annotation.html").read_text(encoding="utf-8")
        review = (directory / "local-review.html").read_text(encoding="utf-8")
        raw64 = base64.b64encode((directory / "original.png").read_bytes()).decode("ascii")
        overlay64 = base64.b64encode((directory / "overlay.png").read_bytes()).decode("ascii")
        self.assertIn(raw64, blind)
        self.assertNotIn(overlay64, blind)
        self.assertNotIn('candidate_mask', blind)
        self.assertNotIn('&quot;counts&quot;', blind)
        self.assertIn(overlay64, review)
        self.assertIn("test &lt;object&gt;", blind)
        self.assertNotIn("<object>", blind)

    def test_cli_argument_failure_is_nonzero(self):
        command = [sys.executable, str(ROOT / "scripts/run_review.py"), "--mode", "evaluate",
            "--output", str(self.processed / "invalid")]
        result = subprocess.run(command, cwd=self.root, capture_output=True, text=True, encoding="utf-8", timeout=30)
        self.assertEqual(result.returncode, 2)
        self.assertIn("requires --bundle", result.stderr)
        self.assertFalse((self.processed / "invalid").exists())


if __name__ == "__main__":
    unittest.main()
