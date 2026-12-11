"""Pinned real relative-depth inference; no metric scale or implicit geometry.

Input is original uint8 RGB. Output is a detached float32 map in the original
pixel dimensions, without per-image min/max normalization or conversion to m.
"""
from __future__ import annotations
import copy
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"
REVISION = "5426e4f0f36572d16453bbda7a8389317b1bef99"
MANIFEST_PATH = ROOT / "data/manifests/depth_model.json"
DEFAULT_MODEL_DIR = ROOT / "checkpoints/depth-anything-v2-small"
FILES = {"README.md", "config.json", "preprocessor_config.json", "model.safetensors"}
MAX_IMAGE_SIDE = 2048
MAX_IMAGE_PIXELS = 4_194_304
MAX_PROCESSED_PIXELS = 1_100_000
SEED = 20261211


def _pairs(values):
    result = {}
    for key, value in values:
        if key in result:
            raise ValueError("duplicate model manifest key")
        result[key] = value
    return result


def _entry(entry):
    if (type(entry) is not dict or type(entry.get("path")) is not str or entry["path"] not in FILES
            or type(entry.get("size_bytes")) is not int
            or not 0 < entry["size_bytes"] <= 128 * 1024 * 1024
            or type(entry.get("sha256")) is not str
            or re.fullmatch("[0-9a-f]{64}", entry["sha256"]) is None):
        raise ValueError("invalid pinned model file entry")
    if "git_blob_sha1" in entry and (type(entry["git_blob_sha1"]) is not str
                                    or re.fullmatch("[0-9a-f]{40}", entry["git_blob_sha1"]) is None):
        raise ValueError("invalid official Git blob identity")


def model_manifest():
    def invalid_constant(_):
        raise ValueError("model manifest must contain finite JSON")
    value = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"), object_pairs_hook=_pairs,
                       parse_constant=invalid_constant)
    if (type(value) is not dict or type(value.get("schema_version")) is not int
            or value["schema_version"] != 1 or value.get("model_id") != MODEL_ID
            or value.get("revision") != REVISION or value.get("output_kind") != "relative_depth"
            or value.get("metric_scale_available") is not False
            or type(value.get("files")) is not list or len(value["files"]) != len(FILES)):
        raise ValueError("manifest is not the pinned relative-depth model")
    for entry in value["files"]:
        _entry(entry)
    if {entry["path"] for entry in value["files"]} != FILES:
        raise ValueError("model manifest must contain every fixed file exactly once")
    return value


def verify_model_file(path, entry):
    _entry(entry)
    path = Path(path)
    size = entry["size_bytes"]
    if path.stat().st_size != size:
        raise ValueError("depth model file size mismatch: " + entry["path"])
    sha = hashlib.sha256()
    blob = hashlib.sha1(f"blob {size}\0".encode("ascii"))
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            sha.update(chunk)
            blob.update(chunk)
    if sha.hexdigest() != entry["sha256"] or entry.get("git_blob_sha1", blob.hexdigest()) != blob.hexdigest():
        raise ValueError("depth model file hash mismatch: " + entry["path"])
    result = {"path": entry["path"], "size_bytes": size, "sha256": sha.hexdigest()}
    if "git_blob_sha1" in entry:
        result["git_blob_sha1"] = blob.hexdigest()
    return result


def verify_model_files(model_dir):
    return [verify_model_file(Path(model_dir) / entry["path"], entry) for entry in model_manifest()["files"]]


class DepthEstimator:
    def __init__(self, model_dir=DEFAULT_MODEL_DIR):
        import numpy as np
        import torch
        import transformers
        from transformers import AutoConfig, AutoImageProcessor, AutoModelForDepthEstimation
        if torch.__version__ != "2.14.1+cpu" or transformers.__version__ != "4.57.6":
            raise RuntimeError("depth backend requires the pinned CPU torch/Transformers versions")
        self._model_dir = Path(model_dir).resolve()
        self.files = verify_model_files(self._model_dir)
        torch.set_num_threads(1)
        if torch.get_num_interop_threads() != 1:
            torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True)
        self.processor = AutoImageProcessor.from_pretrained(str(self._model_dir), local_files_only=True,
                                                            trust_remote_code=False, use_fast=False)
        config = AutoConfig.from_pretrained(str(self._model_dir), local_files_only=True, trust_remote_code=False)
        # In Transformers 4.57.6 the DPT wrapper's eager argument does not
        # propagate into AutoBackbone.from_config; explicitly configure both.
        config._attn_implementation = "eager"
        config.backbone_config._attn_implementation = "eager"
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(SEED)
            self.model, info = AutoModelForDepthEstimation.from_pretrained(str(self._model_dir),
                local_files_only=True, trust_remote_code=False, use_safetensors=True,
                config=config, dtype=torch.float32, attn_implementation="eager", output_loading_info=True)
        keys = ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
        if type(info) is not dict or any(type(info.get(key)) is not list or info[key] for key in keys):
            raise RuntimeError("pretrained relative-depth checkpoint did not fully load")
        self.model = self.model.to(device="cpu", dtype=torch.float32).eval()
        self.model.requires_grad_(False)
        attention = sorted({module.config._attn_implementation for module in self.model.modules()
                            if hasattr(module, "config") and getattr(module.config, "_attn_implementation", None)})
        if attention != ["eager"]:
            raise RuntimeError("depth attention implementation was not fully set to eager")
        if getattr(self.model.config, "depth_estimation_type", None) != "relative":
            raise RuntimeError("checkpoint must produce relative, not metric, depth")
        self._metadata = {"model_id": MODEL_ID, "revision": REVISION, "files": copy.deepcopy(self.files),
            "implementation": type(self.model).__name__, "processor": type(self.processor).__name__,
            "torch": torch.__version__, "transformers": transformers.__version__, "numpy": np.__version__,
            "device": "cpu", "dtype": "float32", "threads": torch.get_num_threads(),
            "interop_threads": torch.get_num_interop_threads(), "seed": SEED,
            "attention": attention, "model_frozen": True, "parameter_count": sum(p.numel() for p in self.model.parameters()),
            "pretrained_loading_info": {key: len(info.get(key, [])) for key in keys},
            "output_kind": "relative_depth", "output_unit": "arbitrary_model_units_not_meters",
            "metric_scale_available": False, "pixel_coordinate_frame": "original_RGB_image",
            "postprocess": "bicubic_interpolate_to_original_H_W_align_corners_false",
            "normalization_of_output": "none; preserve raw relative values",
            "calibration_or_metric_accuracy_established": False,
            "limits": {"max_image_side": MAX_IMAGE_SIDE, "max_pixels": MAX_IMAGE_PIXELS,
                       "max_aspect_ratio": 4, "max_processed_pixels": MAX_PROCESSED_PIXELS}}
        self.verify_unchanged()

    def metadata(self):
        return copy.deepcopy(self._metadata)

    def verify_unchanged(self):
        if verify_model_files(self._model_dir) != self.files:
            raise RuntimeError("ignored depth-model files changed after loading")
        return True

    def infer(self, rgb):
        import numpy as np
        import torch
        if (not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3
                or rgb.shape[2] != 3 or not 1 <= rgb.shape[0] <= MAX_IMAGE_SIDE
                or not 1 <= rgb.shape[1] <= MAX_IMAGE_SIDE
                or rgb.shape[0] * rgb.shape[1] > MAX_IMAGE_PIXELS
                or max(rgb.shape[:2]) > 4 * min(rgb.shape[:2])):
            raise ValueError("expected bounded uint8 HWC RGB, with aspect ratio at most four")
        if self.model.training or any(p.requires_grad for p in self.model.parameters()):
            raise RuntimeError("relative depth must remain frozen in eval mode")
        height, width = rgb.shape[:2]
        # Detach storage: processor behavior cannot modify caller's original RGB.
        image = np.array(rgb, dtype=np.uint8, order="C", copy=True)
        inputs = self.processor(images=image, return_tensors="pt")
        pixels = inputs.get("pixel_values")
        if (not isinstance(pixels, torch.Tensor) or pixels.ndim != 4 or tuple(pixels.shape[:2]) != (1, 3)
                or pixels.shape[2] * pixels.shape[3] > MAX_PROCESSED_PIXELS
                or min(pixels.shape[2:]) < 1 or not bool(torch.isfinite(pixels).all())):
            raise RuntimeError("depth processor returned invalid or excessive pixel tensors")
        inputs = {name: value.to(device="cpu", dtype=torch.float32) for name, value in inputs.items()}
        with torch.inference_mode():
            outputs = self.model(**inputs)
            predicted = outputs.predicted_depth
            if (not isinstance(predicted, torch.Tensor) or predicted.ndim != 3
                    or predicted.shape[0] != 1 or min(predicted.shape[1:]) < 1
                    or predicted.numel() > MAX_PROCESSED_PIXELS
                    or not bool(torch.isfinite(predicted).all())):
                raise RuntimeError("depth model returned invalid, incomplete or nonfinite output")
            restored = torch.nn.functional.interpolate(predicted.unsqueeze(1), size=(height, width),
                                                        mode="bicubic", align_corners=False)[0, 0]
            if tuple(restored.shape) != (height, width) or not bool(torch.isfinite(restored).all()):
                raise RuntimeError("depth postprocessing returned invalid values")
            return restored.cpu().numpy().astype(np.float32, copy=True)
