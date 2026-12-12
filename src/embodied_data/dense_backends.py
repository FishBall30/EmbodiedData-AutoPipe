"""Explicit new CUDA-capable backends; earlier CPU experiments stay unchanged."""
from __future__ import annotations
import copy
from pathlib import Path
import numpy as np
from .completion_assets import ROOT, resource_info, verify_resource
from .sam2_backend import verify_model_files, MODEL_ID, REVISION
from .vision_backends import image_check
from .interview_algorithms import nms


def configure(device):
    import torch
    import transformers
    if device not in ('cuda', 'cpu') or transformers.__version__ != '4.57.6':
        raise ValueError('explicit CPU/CUDA and Transformers 4.57.6 required')
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    torch.set_num_threads(2)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.manual_seed(20261212)
    if device == 'cuda':
        torch.cuda.manual_seed_all(20261212)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    return torch, transformers


def checked_load(model_class, directory, dtype):
    model, info = model_class.from_pretrained(str(directory), local_files_only=True,
        trust_remote_code=False, use_safetensors=True, dtype=dtype,
        attn_implementation='eager', output_loading_info=True)
    if any(info.get(key) for key in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')):
        raise RuntimeError('frozen dense checkpoint did not completely load')
    return model


class DenseGroundingDetector:
    def __init__(self, device='cuda'):
        torch, transformers = configure(device)
        from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
        self.device = device
        self.directory = ROOT / resource_info('grounding')['directory']
        self.assets = verify_resource('grounding', self.directory)
        self.processor = AutoProcessor.from_pretrained(str(self.directory), local_files_only=True, trust_remote_code=False)
        self.model = checked_load(AutoModelForZeroShotObjectDetection, self.directory, torch.float32).to(device).eval().requires_grad_(False)
        self._metadata = {'assets': self.assets, 'transformers': transformers.__version__, 'torch': torch.__version__,
            'device': device, 'dtype': 'float32', 'attention': 'eager', 'seed': 20261212,
            'cuda_runtime': torch.version.cuda, 'gpu_name': torch.cuda.get_device_name(0) if device == 'cuda' else None,
            'implementation': 'Hugging Face Transformers GroundingDINO, explicit dense-run CUDA/CPU override'}

    def metadata(self): return copy.deepcopy(self._metadata)

    def verify_unchanged(self):
        if verify_resource('grounding', self.directory) != self.assets:
            raise RuntimeError('grounding assets changed')

    def detect(self, frame, *, text, threshold=.3, text_threshold=.25, nms_threshold=.5):
        import torch
        from PIL import Image
        image_check(frame)
        if type(text) is not str or not 1 <= len(text) <= 1000 or any(type(v) not in (int, float) or not np.isfinite(v) or not 0 <= v <= 1 for v in (threshold, text_threshold, nms_threshold)):
            raise ValueError('bounded grounding configuration required')
        inputs = self.processor(images=Image.fromarray(frame), text=text, return_tensors='pt').to(self.device)
        with torch.inference_mode():
            output = self.model(**inputs)
            result = self.processor.post_process_grounded_object_detection(output, inputs.input_ids,
                threshold=threshold, text_threshold=text_threshold, target_sizes=[frame.shape[:2]])[0]
        labels = result.get('text_labels', result.get('labels'))
        candidates = []
        for box, score, label in zip(result['boxes'].tolist(), result['scores'].tolist(), labels, strict=True):
            if type(label) is not str or not np.isfinite([*box, score]).all():
                raise RuntimeError('invalid GroundingDINO output')
            name = 'coffee capsule' if 'capsule' in label.lower() else 'robot gripper' if 'gripper' in label.lower() else 'cup' if 'cup' in label.lower() else 'unknown'
            x1, y1, x2, y2 = box
            bounded = [max(0., min(frame.shape[1], x1)), max(0., min(frame.shape[0], y1)), max(0., min(frame.shape[1], x2)), max(0., min(frame.shape[0], y2))]
            if name != 'unknown' and bounded[2] > bounded[0] and bounded[3] > bounded[1]:
                candidates.append({'label': name, 'raw_label': label, 'score': float(score), 'box_xyxy': bounded})
        selected = []
        for label in ('cup', 'robot gripper', 'coffee capsule'):
            group = [c for c in candidates if c['label'] == label]
            if group:
                selected.extend(group[i] for i in nms([c['box_xyxy'] for c in group], [c['score'] for c in group], nms_threshold))
        return selected


class DenseSam2Tracker:
    def __init__(self, device='cuda'):
        torch, transformers = configure(device)
        from transformers import Sam2VideoModel, Sam2VideoProcessor
        self.device = device
        self.dtype = torch.bfloat16 if device == 'cuda' else torch.float32
        self.directory = ROOT / 'checkpoints/sam2-tiny'
        self.assets = verify_model_files(self.directory)
        self.processor = Sam2VideoProcessor.from_pretrained(str(self.directory), local_files_only=True, trust_remote_code=False)
        self.model = checked_load(Sam2VideoModel, self.directory, self.dtype).to(device).eval().requires_grad_(False)
        self._metadata = {'model_id': MODEL_ID, 'revision': REVISION, 'files': self.assets,
            'implementation': 'Hugging Face Transformers Sam2VideoModel; not native facebookresearch/sam2 runtime',
            'transformers': transformers.__version__, 'torch': torch.__version__, 'device': device, 'dtype': str(self.dtype),
            'cuda_runtime': torch.version.cuda, 'gpu_name': torch.cuda.get_device_name(0) if device == 'cuda' else None,
            'attention': 'eager', 'seed': 20261212, 'threads': 2, 'maximum_block_frames': 64,
            'inference_state_device': 'cpu', 'video_storage_device': 'cpu', 'processing_device': 'cpu',
            'max_vision_features_cache_size': 1, 'session_scope': 'fresh session for each contiguous block and direction',
            'mask_rule': 'postprocessed logit > 0'}

    def metadata(self): return copy.deepcopy(self._metadata)

    def verify_unchanged(self):
        if verify_model_files(self.directory) != self.assets:
            raise RuntimeError('SAM2 assets changed')

    def track_boxes(self, frames, boxes):
        import torch
        from .dense_tracking import select_boxes
        if type(frames) is not list or not 1 <= len(frames) <= 64:
            raise ValueError('bounded contiguous frames required')
        for frame in frames:
            image_check(frame)
        shape = frames[0].shape
        if any(f.shape != shape for f in frames) or type(boxes) is not list or not 1 <= len(boxes) <= 3:
            raise ValueError('equal frames and 1..3 prompt boxes required')
        for box in boxes:
            select_boxes([{'label': 'cup', 'score': 1., 'box_xyxy': box}], shape)
        ids = list(range(1, len(boxes) + 1))
        with torch.inference_mode():
            session = self.processor.init_video_session(video=[np.ascontiguousarray(f) for f in frames],
                inference_device=self.device, inference_state_device='cpu', processing_device='cpu', video_storage_device='cpu',
                max_vision_features_cache_size=1, dtype=self.dtype)
            self.processor.add_inputs_to_inference_session(inference_session=session, frame_idx=0, obj_ids=list(ids), input_boxes=[boxes])
            self.model(inference_session=session, frame_idx=0)
            results = []
            for output in self.model.propagate_in_video_iterator(session):
                index = int(output.frame_idx)
                masks = self.processor.post_process_masks([output.pred_masks.float().cpu()], original_sizes=[shape[:2]], binarize=False)[0]
                if index != len(results) or list(session.obj_ids) != ids or tuple(masks.shape) != (len(ids), 1, *shape[:2]) or not bool(torch.isfinite(masks).all()):
                    raise RuntimeError('dense SAM2 output contract failed')
                results.append({'sample_index': index, 'objects': [{'object_id': oid, 'mask': (masks[position, 0] > 0).numpy().astype(bool, copy=True)} for position, oid in enumerate(ids)]})
            if len(results) != len(frames):
                raise RuntimeError('dense SAM2 omitted a source frame')
        return results
