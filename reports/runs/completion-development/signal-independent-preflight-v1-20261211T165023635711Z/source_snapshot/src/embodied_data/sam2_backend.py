"""Pinned real SAM 2.1 video inference using the official Transformers port.

Every track() call creates an independent memory session. The output is sampled
2D segmentation, not object semantics, ground truth, physical pose or task success.
"""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL_ID = "facebook/sam2.1-hiera-tiny"
REVISION = "de431c4043854a71d8101e17995dfe596bf101a5"
FILES = {"config.json", "preprocessor_config.json", "processor_config.json", "video_preprocessor_config.json", "model.safetensors"}
SEED = 20261207

def model_manifest():
    value = json.loads((ROOT / "data/manifests/sam2_model.json").read_text(encoding="utf-8"))
    if (value.get("model_id") != MODEL_ID or value.get("revision") != REVISION
            or len(value.get("files", [])) != len(FILES) or {e["path"] for e in value["files"]} != FILES):
        raise ValueError("model manifest is not the pinned five-file model")
    return value

def verify_model_file(path, entry):
    path = Path(path)
    size = entry["size_bytes"]
    if type(size) is not int or not 0 < size <= 256 * 1024 * 1024 or path.stat().st_size != size:
        raise ValueError("model file size mismatch: " + entry["path"])
    sha = hashlib.sha256()
    blob = hashlib.sha1(f"blob {size}\0".encode("ascii"))
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            sha.update(chunk)
            blob.update(chunk)
    if "sha256" not in entry and "git_blob_sha1" not in entry:
        raise ValueError("model file has no official hash")
    if (entry.get("sha256", sha.hexdigest()) != sha.hexdigest()
            or entry.get("git_blob_sha1", blob.hexdigest()) != blob.hexdigest()):
        raise ValueError("model file hash mismatch: " + entry["path"])
    return {"path": entry["path"], "size_bytes": size, "sha256": sha.hexdigest(), "git_blob_sha1": blob.hexdigest()}

def verify_model_files(model_dir):
    return [verify_model_file(Path(model_dir) / entry["path"], entry) for entry in model_manifest()["files"]]

class Sam2Tracker:
    def __init__(self, model_dir):
        import numpy as np
        import torch
        import torchvision
        import transformers
        from transformers import Sam2VideoModel, Sam2VideoProcessor
        if (torch.__version__ != "2.14.1+cpu" or torchvision.__version__ != "0.29.1+cpu"
                or transformers.__version__ != "4.57.6"):
            raise RuntimeError("backend requires the pinned Day 3 CPU torch/vision/transformers versions")
        self._model_dir = Path(model_dir).resolve()
        self.files = verify_model_files(self._model_dir)
        torch.set_num_threads(1)
        if torch.get_num_interop_threads() != 1:
            torch.set_num_interop_threads(1)
        torch.manual_seed(SEED)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        self.processor = Sam2VideoProcessor.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=False)
        self.model, info = Sam2VideoModel.from_pretrained(str(model_dir), local_files_only=True,
            trust_remote_code=False, use_safetensors=True, dtype=torch.float32,
            attn_implementation="eager", output_loading_info=True)
        if any(info.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
            raise RuntimeError("pretrained checkpoint did not fully load: " + json.dumps(info))
        self.model = self.model.to(device="cpu", dtype=torch.float32).eval()
        implementations = sorted({module.config._attn_implementation for module in self.model.modules()
                                  if hasattr(module, "config") and getattr(module.config, "_attn_implementation", None)})
        if implementations != ["eager"]:
            raise RuntimeError("attention implementation was not fully set to eager")
        self._metadata = {"model_id": MODEL_ID, "revision": REVISION, "files": self.files,
            "implementation": "official Hugging Face Transformers Sam2VideoModel port; not the native facebookresearch/sam2 runtime",
            "torch": torch.__version__, "torchvision": torchvision.__version__, "transformers": transformers.__version__,
            "numpy": np.__version__, "device": "cpu", "dtype": "float32", "seed": SEED,
            "threads": torch.get_num_threads(), "interop_threads": torch.get_num_interop_threads(),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(), "attention": implementations,
            "flash_sdp_enabled": torch.backends.cuda.flash_sdp_enabled(),
            "pretrained_loading_info": {key: len(info.get(key, [])) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")},
            "session_scope": "new independent video session for each track call", "mask_rule": "postprocessed logit > 0"}
        self.verify_unchanged()

    def metadata(self):
        return json.loads(json.dumps(self._metadata))

    def verify_unchanged(self):
        if verify_model_files(self._model_dir) != self.files:
            raise RuntimeError("ignored model files changed after model loading")
        return True

    def track(self, frames_rgb, prompts):
        import numpy as np
        import torch
        if type(frames_rgb) is not list or not 1 <= len(frames_rgb) <= 128:
            raise ValueError("frames_rgb must contain 1..128 sampled frames")
        shape = None
        for frame in frames_rgb:
            if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or frame.ndim != 3
                    or frame.shape[2] != 3 or not 1 <= frame.shape[0] <= 4096 or not 1 <= frame.shape[1] <= 4096):
                raise ValueError("frames must be uint8 HWC RGB arrays")
            if shape is None:
                shape = frame.shape
            if frame.shape != shape:
                raise ValueError("all sampled frames must have identical dimensions")
        if type(prompts) is not list or not 1 <= len(prompts) <= 8:
            raise ValueError("prompts must contain 1..8 objects")
        height, width = shape[:2]
        ids = []
        for prompt in prompts:
            if type(prompt) is not dict or set(prompt) != {"object_id", "points", "labels"}:
                raise ValueError("invalid prompt fields")
            oid, points, labels = prompt["object_id"], prompt["points"], prompt["labels"]
            if type(oid) is not int or not 1 <= oid <= 2**31 - 1 or oid in ids:
                raise ValueError("object IDs must be unique positive integers")
            if (type(points) is not list or type(labels) is not list or not 1 <= len(points) <= 32
                    or len(points) != len(labels) or any(type(label) is not int or label not in (0, 1) for label in labels)
                    or 1 not in labels):
                raise ValueError("each object needs bounded labeled points including a positive point")
            for point in points:
                if (type(point) is not list or len(point) != 2 or any(type(v) not in (int, float) or not math.isfinite(v) for v in point)
                        or not 0 <= point[0] < width or not 0 <= point[1] < height):
                    raise ValueError("prompt point outside frame or not finite")
            ids.append(oid)
        with torch.inference_mode():
            session = self.processor.init_video_session(video=[np.ascontiguousarray(f) for f in frames_rgb],
                inference_device="cpu", inference_state_device="cpu", processing_device="cpu", video_storage_device="cpu",
                max_vision_features_cache_size=1, dtype=torch.float32)
            # Transformers 4.57.6 stores and consumes this list as pending object IDs.
            # Keep our validated output-order contract separate from its mutable list.
            self.processor.add_inputs_to_inference_session(inference_session=session, frame_idx=0, obj_ids=list(ids),
                input_points=[[p["points"] for p in prompts]], input_labels=[[p["labels"] for p in prompts]])
            self.model(inference_session=session, frame_idx=0)
            results = []
            for output in self.model.propagate_in_video_iterator(session):
                index = int(output.frame_idx)
                if index != len(results) or index >= len(frames_rgb):
                    raise RuntimeError("model returned an unexpected sampled frame index")
                masks = self.processor.post_process_masks([output.pred_masks.cpu()], original_sizes=[[height, width]], binarize=False)[0]
                actual_ids = list(session.obj_ids)
                if actual_ids != ids or tuple(masks.shape) != (len(ids), 1, height, width) or not bool(torch.isfinite(masks).all()):
                    raise RuntimeError("model output validation failed: " + json.dumps({"actual_ids": actual_ids,
                        "expected_ids": ids, "mask_shape": list(masks.shape), "expected_shape": [len(ids), 1, height, width],
                        "finite": bool(torch.isfinite(masks).all()), "sample_index": index}))
                results.append({"sample_index": index, "objects": [
                    {"object_id": oid, "mask": (masks[position, 0] > 0).numpy().astype(np.bool_, copy=True)}
                    for position, oid in enumerate(ids)]})
            if len(results) != len(frames_rgb):
                raise RuntimeError("video propagation did not return every sampled frame")
            self.verify_unchanged()
            return results
