"""Offline contract tests. Fakes never claim to measure real model quality."""
from __future__ import annotations
import copy
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import ssl
import sys
import tempfile
import types
import unittest
from unittest.mock import patch, Mock

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from embodied_data import depth_backend as depth

SPEC = importlib.util.spec_from_file_location("day5_fetch_depth_model", ROOT / "scripts/fetch_depth_model.py")
fetch = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fetch)


def entry_for(data=b"test asset"):
    return {"path": "config.json", "size_bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
            "git_blob_sha1": hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()}


class FakeModel(torch.nn.Module):
    def __init__(self, prediction=None):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1), requires_grad=False)
        self.config = types.SimpleNamespace(_attn_implementation="eager", depth_estimation_type="relative")
        self.prediction = torch.full((1, 2, 2), 17.5) if prediction is None else prediction
        self.calls = 0
        self.eval()

    def forward(self, **kwargs):
        self.calls += 1
        self.last_pixels = kwargs["pixel_values"].clone()
        return types.SimpleNamespace(predicted_depth=self.prediction)


def fake_estimator(prediction=None, processor=None):
    estimator = depth.DepthEstimator.__new__(depth.DepthEstimator)
    estimator.model = FakeModel(prediction)
    estimator.processor = processor or (lambda **kwargs: {"pixel_values": torch.zeros((1, 3, 2, 2))})
    estimator._metadata = {"metric_scale_available": False, "files": [{"path": "fixture"}]}
    estimator._model_dir = ROOT / "checkpoints" / "offline-test-fixture"
    estimator.files = [{"path": "fixture"}]
    return estimator


class ManifestTests(unittest.TestCase):
    def test_pinned_manifest_has_four_files_and_no_metric_claim(self):
        manifest = depth.model_manifest()
        self.assertEqual(manifest["model_id"], "depth-anything/Depth-Anything-V2-Small-hf")
        self.assertEqual(manifest["revision"], "5426e4f0f36572d16453bbda7a8389317b1bef99")
        self.assertEqual({row["path"] for row in manifest["files"]}, depth.FILES)
        self.assertIs(manifest["metric_scale_available"], False)
        self.assertEqual(manifest["output_kind"], "relative_depth")
        self.assertEqual(manifest["output_unit"], "arbitrary_model_units_not_meters")

    def test_strict_manifest_rejects_bad_identity_schema_duplicates_nan(self):
        original = depth.model_manifest()
        variants = []
        for key, value in (("schema_version", True), ("revision", "main"),
                           ("metric_scale_available", True), ("output_kind", "metric_z")):
            altered = copy.deepcopy(original)
            altered[key] = value
            variants.append(json.dumps(altered))
        altered = copy.deepcopy(original)
        altered["files"][0] = copy.deepcopy(altered["files"][1])
        variants.extend([json.dumps(altered), '{"schema_version":1,"schema_version":1}',
                         json.dumps(original)[:-1] + ',"extra":NaN}'])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "manifest.json"
            for text in variants:
                with self.subTest(text=text[:90]):
                    path.write_text(text, encoding="utf-8")
                    with patch.object(depth, "MANIFEST_PATH", path), self.assertRaises(ValueError):
                        depth.model_manifest()

    def test_hashes_verify_exact_bytes_and_detect_same_size_tampering(self):
        payload = b"test asset"
        entry = entry_for(payload)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "config.json"
            path.write_bytes(payload)
            self.assertEqual(depth.verify_model_file(path, entry), entry)
            for altered in (b"best asset", b"test asset\n"):
                path.write_bytes(altered)
                with self.assertRaises(ValueError):
                    depth.verify_model_file(path, entry)
            path.write_bytes(payload)
            wrong = dict(entry, git_blob_sha1="0" * 40)
            with self.assertRaises(ValueError):
                depth.verify_model_file(path, wrong)

    def test_manifest_entry_types_and_paths_are_strict(self):
        for key, value in (("path", "../config.json"), ("path", []), ("size_bytes", True),
                           ("size_bytes", 0), ("size_bytes", 2 ** 40),
                           ("sha256", "x" * 64), ("git_blob_sha1", True)):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                depth.verify_model_file("not-read", dict(entry_for(), **{key: value}))

    def test_verify_all_uses_manifest_order(self):
        entries = [entry_for(b"second"), dict(entry_for(b"first"), path="README.md")]
        with patch.object(depth, "model_manifest", return_value={"files": entries}), \
             patch.object(depth, "verify_model_file", side_effect=lambda path, entry: entry) as verifier:
            result = depth.verify_model_files(Path("fixture"))
        self.assertEqual(result, entries)
        self.assertEqual(verifier.call_args_list[0].args[0], Path("fixture/config.json"))


class InferenceContractTests(unittest.TestCase):
    def test_original_size_float32_raw_scale_and_independent_storage(self):
        estimator = fake_estimator()
        rgb = np.full((6, 8, 3), 127, dtype=np.uint8)
        before = rgb.copy()
        result = estimator.infer(rgb)
        self.assertEqual(result.shape, (6, 8))
        self.assertEqual(result.dtype, np.float32)
        np.testing.assert_allclose(result, 17.5, atol=1e-5, rtol=0)
        np.testing.assert_array_equal(rgb, before)
        result[:] = -999
        self.assertTrue(torch.all(estimator.model.prediction == 17.5))

    def test_processor_cannot_mutate_caller_or_noncontiguous_rgb(self):
        def processor(**kwargs):
            self.assertTrue(kwargs["images"].flags.c_contiguous)
            kwargs["images"][:] = 0
            return {"pixel_values": torch.zeros((1, 3, 2, 2), dtype=torch.float64)}
        estimator = fake_estimator(processor=processor)
        rgb = np.full((8, 8, 3), 10, dtype=np.uint8)[:, ::2]
        before = rgb.copy()
        estimator.infer(rgb)
        np.testing.assert_array_equal(rgb, before)
        self.assertEqual(estimator.model.last_pixels.dtype, torch.float32)

    def test_bicubic_signed_values_are_preserved_not_clamped(self):
        estimator = fake_estimator(torch.tensor([[[0., 1.], [0., 1.]]]))
        result = estimator.infer(np.zeros((6, 6, 3), np.uint8))
        self.assertLess(float(result.min()), 0.)
        self.assertGreater(float(result.max()), 1.)
        self.assertTrue(np.isfinite(result).all())

    def test_rejects_bad_rgb_before_model_call(self):
        bad = [[], np.zeros((2, 2, 3), bool), np.zeros((2, 2, 3), np.float32),
               np.zeros((2, 2), np.uint8), np.zeros((2, 2, 4), np.uint8),
               np.zeros((0, 2, 3), np.uint8), np.zeros((2049, 2, 3), np.uint8),
               np.zeros((2, 9, 3), np.uint8)]
        for rgb in bad:
            estimator = fake_estimator()
            with self.subTest(shape=getattr(rgb, "shape", None)), self.assertRaises(ValueError):
                estimator.infer(rgb)
            self.assertEqual(estimator.model.calls, 0)

    def test_aspect_ratio_boundary_is_admitted(self):
        self.assertEqual(fake_estimator().infer(np.zeros((2, 8, 3), np.uint8)).shape, (2, 8))

    def test_invalid_processor_tensor_rejected(self):
        tensors = [None, torch.zeros((1, 2, 2, 2)), torch.zeros((2, 3, 2, 2)),
                   torch.zeros((1, 3, 0, 2)), torch.full((1, 3, 2, 2), float("nan")),
                   torch.zeros((1, 3, 1101, 1000))]
        for tensor in tensors:
            with self.subTest(shape=getattr(tensor, "shape", None)):
                estimator = fake_estimator(processor=lambda **kwargs: {"pixel_values": tensor})
                with self.assertRaises(RuntimeError):
                    estimator.infer(np.zeros((2, 2, 3), np.uint8))
                self.assertEqual(estimator.model.calls, 0)

    def test_invalid_model_output_rejected(self):
        tensors = [torch.zeros((2, 2)), torch.zeros((2, 2, 2)), torch.zeros((1, 0, 2)),
                   torch.full((1, 2, 2), float("inf")), torch.full((1, 2, 2), float("nan")),
                   torch.zeros((1, 1101, 1000))]
        for tensor in tensors:
            with self.subTest(shape=tensor.shape), self.assertRaises(RuntimeError):
                fake_estimator(tensor).infer(np.zeros((2, 2, 3), np.uint8))

    def test_mutable_train_mode_and_gradient_reenable_are_rejected(self):
        for change in (lambda model: model.train(), lambda model: model.requires_grad_(True)):
            estimator = fake_estimator()
            change(estimator.model)
            with self.assertRaises(RuntimeError):
                estimator.infer(np.zeros((2, 2, 3), np.uint8))

    def test_metadata_is_deep_copy_and_file_change_is_not_silently_accepted(self):
        estimator = fake_estimator()
        result = estimator.metadata()
        result["files"][0]["path"] = "changed"
        self.assertEqual(estimator.metadata()["files"][0]["path"], "fixture")
        with patch.object(depth, "verify_model_files", return_value=copy.deepcopy(estimator.files)):
            self.assertTrue(estimator.verify_unchanged())
        with patch.object(depth, "verify_model_files", return_value=[]), self.assertRaises(RuntimeError):
            estimator.verify_unchanged()


class LoaderContractTests(unittest.TestCase):
    def load_fake(self, *, info=None, model=None):
        from transformers import AutoConfig, AutoImageProcessor, AutoModelForDepthEstimation
        info = {key: [] for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")} if info is None else info
        model = FakeModel() if model is None else model
        with patch.object(depth, "verify_model_files", return_value=[]), \
             patch.object(AutoConfig, "from_pretrained", return_value=types.SimpleNamespace(backbone_config=types.SimpleNamespace())), \
             patch.object(AutoImageProcessor, "from_pretrained", return_value=Mock()) as processor, \
             patch.object(AutoModelForDepthEstimation, "from_pretrained", return_value=(model, info)) as loader:
            estimator = depth.DepthEstimator(ROOT / "checkpoints/fixture-not-a-real-model")
        return estimator, processor, loader

    def test_loader_requires_local_safe_complete_frozen_cpu_weights(self):
        estimator, processor, loader = self.load_fake()
        for call in (processor.call_args, loader.call_args):
            self.assertIs(call.kwargs["local_files_only"], True)
            self.assertIs(call.kwargs["trust_remote_code"], False)
        self.assertIs(loader.call_args.kwargs["use_safetensors"], True)
        self.assertEqual(loader.call_args.kwargs["attn_implementation"], "eager")
        self.assertEqual(loader.call_args.kwargs["config"].backbone_config._attn_implementation, "eager")
        self.assertEqual(loader.call_args.kwargs["dtype"], torch.float32)
        self.assertFalse(estimator.model.training)
        self.assertTrue(all(not p.requires_grad and p.device.type == "cpu" for p in estimator.model.parameters()))
        self.assertIs(estimator.metadata()["metric_scale_available"], False)

    def test_partial_or_unreported_weight_loading_fails(self):
        complete = {key: [] for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")}
        for key in complete:
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                self.load_fake(info=dict(complete, **{key: ["fixture"]}))
        with self.assertRaises(RuntimeError):
            self.load_fake(info={})

    def test_metric_model_or_non_eager_backend_is_rejected(self):
        for key, value in (("depth_estimation_type", "metric"), ("_attn_implementation", "sdpa")):
            model = FakeModel()
            setattr(model.config, key, value)
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                self.load_fake(model=model)


class DownloadContractTests(unittest.TestCase):
    def test_only_official_tls_hosts_and_no_embedded_credentials(self):
        for url in ("https://huggingface.co/a", "https://cdn-lfs.hf.co/a", "https://cas-bridge.xethub.hf.co/a"):
            self.assertTrue(fetch.official(url))
        for url in ("http://huggingface.co/a", "https://huggingface.co.evil.test/a",
                    "https://user:secret@huggingface.co/a", "https://hf.co:80/a", "https://hf.co:bad/a"):
            self.assertFalse(fetch.official(url))
        with self.assertRaises(ValueError):
            fetch.Redirects().redirect_request(None, None, 302, "", {}, "https://untrusted.test/a")

    def run_fixture(self, *, payload=b"test asset", existing=None, open_error=None):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        root = Path(self.folder.name)
        model_dir = root / "checkpoints/model"
        model_dir.mkdir(parents=True)
        if existing is not None:
            (model_dir / "config.json").write_bytes(existing)
        manifest_path = root / "manifest.json"
        manifest_path.write_text("{}", encoding="utf-8")
        ca = root / "ca.pem"
        ca.write_bytes(b"offline TLS fixture; not used for a network request")
        response = io.BytesIO(payload)
        self.addCleanup(response.close)
        response.status = 200
        response.url = "https://huggingface.co/fixture"
        opener = Mock()
        opener.open.return_value = response
        opener.open.side_effect = open_error
        context = types.SimpleNamespace(verify_mode=ssl.CERT_REQUIRED, check_hostname=True)
        output = root / "attempt"
        argv = ["fetch_depth_model.py", "--model-dir", str(model_dir), "--output", str(output), "--ca-bundle", str(ca)]
        with patch.object(fetch, "ROOT", root), patch.object(fetch, "MANIFEST_PATH", manifest_path), \
             patch.object(fetch, "model_manifest", return_value={"files": [entry_for()]}), \
             patch.object(fetch.ssl, "create_default_context", return_value=context), \
             patch.object(fetch.urllib.request, "build_opener", return_value=opener), \
             patch.object(sys, "argv", argv), patch("sys.stdout", new_callable=io.StringIO):
            code = fetch.main()
        return code, model_dir, output, opener

    def test_download_promotes_only_verified_bytes(self):
        code, model_dir, output, opener = self.run_fixture()
        self.assertEqual(code, 0)
        self.assertEqual((model_dir / "config.json").read_bytes(), b"test asset")
        record = json.loads((output / "run.json").read_text())
        self.assertEqual(record["files"][0]["action"], "downloaded_verified")
        self.assertEqual(record["automatic_retry_count"], 0)
        self.assertEqual(opener.open.call_count, 1)

    def test_failed_download_preserves_evidence_without_promoting_final(self):
        for failure in ("wrong_sha256", 404, 503):
            with self.subTest(failure=failure):
                error = None
                if isinstance(failure, int):
                    error = fetch.urllib.error.HTTPError("https://huggingface.co/fixture", failure,
                        "synthetic failure", {}, io.BytesIO(b"private server response body"))
                    self.addCleanup(error.close)
                code, model_dir, output, opener = self.run_fixture(payload=b"best asset", open_error=error)
                self.assertEqual(code, 1)
                self.assertFalse((model_dir / "config.json").exists())
                self.assertEqual(len(list(model_dir.glob("*.partial-*"))), 1 if error is None else 0)
                record = json.loads((output / "run.json").read_text())
                self.assertEqual(record["status"], "failed")
                self.assertEqual(record["files"], [])
                self.assertEqual(record["automatic_retry_count"], 0)
                self.assertEqual(opener.open.call_count, 1)
                error_log = (output / "stderr.txt").read_text()
                self.assertTrue(error_log)
                self.assertNotIn("private server response body", error_log)
                if error is not None:
                    self.assertTrue(error.closed)
                    self.assertEqual(record["error_type"], "HTTPError")

    def test_existing_verified_is_reused_and_corrupt_file_is_not_overwritten(self):
        code, model_dir, output, opener = self.run_fixture(existing=b"test asset")
        self.assertEqual(code, 0)
        self.assertEqual(opener.open.call_count, 0)
        self.assertEqual(json.loads((output / "run.json").read_text())["files"][0]["action"], "reused_verified")
        code, model_dir, output, opener = self.run_fixture(existing=b"best asset")
        self.assertEqual(code, 1)
        self.assertEqual(opener.open.call_count, 0)
        self.assertEqual((model_dir / "config.json").read_bytes(), b"best asset")


if __name__ == "__main__":
    unittest.main()
