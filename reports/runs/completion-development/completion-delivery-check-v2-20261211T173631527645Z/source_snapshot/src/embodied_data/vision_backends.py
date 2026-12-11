"""Actual frozen local GroundingDINO, SAM2 box propagation and DINOv2 CLS.

The classes produce model candidates, not independent labels or human review.
"""
from __future__ import annotations
import copy
from pathlib import Path
import numpy as np
from .completion_assets import ROOT, verify_resource, resource_info
from .interview_algorithms import nms
from .sam2_backend import Sam2Tracker
from .depth_backend import DepthEstimator

CPU_THREADS=4


def image_check(frame):
    if not isinstance(frame,np.ndarray) or frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3 or min(frame.shape[:2]) < 1 or max(frame.shape[:2]) > 4096:
        raise ValueError("expected bounded uint8 RGB HWC")


def _configure():
    import torch
    torch.set_num_threads(CPU_THREADS)
    if torch.get_num_interop_threads() != 1: torch.set_num_interop_threads(1)
    torch.manual_seed(20261211)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)


class FrozenVision:
    def __init__(self,name,model_class):
        import torch
        import transformers
        from transformers import AutoProcessor,AutoImageProcessor
        _configure()
        self.name=name
        self.directory=ROOT/resource_info(name)["directory"]
        self.assets=verify_resource(name,self.directory)
        processor_class=AutoProcessor if name=="grounding" else AutoImageProcessor
        self.processor=processor_class.from_pretrained(str(self.directory),local_files_only=True,trust_remote_code=False)
        self.model,info=model_class.from_pretrained(str(self.directory),local_files_only=True,trust_remote_code=False,
            use_safetensors=True,dtype=torch.float32,attn_implementation="eager",output_loading_info=True)
        if any(info.get(k) for k in ("missing_keys","unexpected_keys","mismatched_keys","error_msgs")):
            raise RuntimeError("checkpoint did not completely load")
        self.model.to(device="cpu",dtype=torch.float32).eval().requires_grad_(False)
        self._metadata={"assets":self.assets,"implementation":"Hugging Face Transformers", "transformers":transformers.__version__,
            "torch":torch.__version__,"device":"cpu","dtype":"float32","threads":CPU_THREADS,"seed":20261211,"attention":"eager",
            "load_info_counts":{key:len(info.get(key,[])) for key in ("missing_keys","unexpected_keys","mismatched_keys","error_msgs")}}
    def metadata(self):return copy.deepcopy(self._metadata)
    def verify_unchanged(self):
        if verify_resource(self.name,self.directory)!=self.assets: raise RuntimeError("model assets changed")
        return True


class GroundingDetector(FrozenVision):
    def __init__(self):
        from transformers import AutoModelForZeroShotObjectDetection
        super().__init__("grounding",AutoModelForZeroShotObjectDetection)

    def detect(self,frame,*,text,threshold=.3,text_threshold=.25,nms_threshold=.5):
        import torch
        from PIL import Image
        image_check(frame)
        if type(text) is not str or not 1 <= len(text) <= 1000: raise ValueError("invalid text prompt")
        if any(type(v) not in (int,float) or not np.isfinite(v) or not 0<=v<=1 for v in (threshold,text_threshold,nms_threshold)): raise ValueError("invalid detection threshold")
        inputs=self.processor(images=Image.fromarray(frame),text=text,return_tensors="pt")
        with torch.inference_mode():
            outputs=self.model(**inputs)
            result=self.processor.post_process_grounded_object_detection(outputs,inputs.input_ids,threshold=threshold,
                text_threshold=text_threshold,target_sizes=[frame.shape[:2]])[0]
        labels=result.get("text_labels",result.get("labels"))
        candidates=[]
        for box,score,label in zip(result["boxes"].tolist(),result["scores"].tolist(),labels,strict=True):
            if type(label) is not str or not np.isfinite([*box,score]).all(): raise RuntimeError("invalid grounded output")
            name = "coffee capsule" if "capsule" in label.lower() else "robot gripper" if "gripper" in label.lower() else "cup" if "cup" in label.lower() else "unknown"
            x1,y1,x2,y2=box
            box=[max(0.,min(frame.shape[1],x1)),max(0.,min(frame.shape[0],y1)),max(0.,min(frame.shape[1],x2)),max(0.,min(frame.shape[0],y2))]
            if name=="unknown" or box[2]<=box[0] or box[3]<=box[1]:continue
            candidates.append({"label":name,"raw_label":label,"box_xyxy":box,"score":float(score)})
        selected=[]
        for label in ("cup","robot gripper","coffee capsule"):
            group=[c for c in candidates if c["label"]==label]
            if group:
                keep=nms([c["box_xyxy"] for c in group],[c["score"] for c in group],nms_threshold)
                selected.extend(group[i] for i in keep)
        return selected


class DinoEncoder(FrozenVision):
    def __init__(self):
        from transformers import AutoModel
        super().__init__("dinov2",AutoModel)
    def encode(self,frames):
        import torch
        from PIL import Image
        if type(frames) is not list or not 1<=len(frames)<=16:raise ValueError("DINO batch 1..16 required")
        for frame in frames:image_check(frame)
        inputs=self.processor(images=[Image.fromarray(f) for f in frames],return_tensors="pt")
        with torch.inference_mode():
            # Explicit CLS from last hidden state, not image classifier output.
            vector=self.model(**inputs).last_hidden_state[:,0,:]
            if tuple(vector.shape)!=(len(frames),384) or not bool(torch.isfinite(vector).all()):raise RuntimeError("DINO feature contract")
            norms=vector.norm(dim=1,keepdim=True)
            if bool((norms<=0).any()):raise RuntimeError("zero DINO vector")
            return (vector/norms).cpu().numpy().astype(np.float32,copy=True)


class BoxSam2Tracker(Sam2Tracker):
    def __init__(self,model_dir):
        super().__init__(model_dir)
        _configure()
        self._metadata.update(threads=CPU_THREADS,seed=20261211,completion_execution_override='four CPU threads; legacy Day3 implementation and evidence unchanged')

    def track_boxes(self,frames,boxes):
        """A fresh video memory session for every sampled interval; boxes at frame0."""
        import torch
        if type(frames) is not list or not 1<=len(frames)<=128:raise ValueError("invalid frame sequence")
        for frame in frames:image_check(frame)
        shape=frames[0].shape
        if any(f.shape!=shape for f in frames):raise ValueError("inconsistent video frame shape")
        if type(boxes) is not list or not 1<=len(boxes)<=8:raise ValueError("1..8 boxes required")
        parsed=[]
        for box in boxes:
            if type(box) is not list or len(box)!=4 or any(type(x) not in (float,int) or not np.isfinite(x) for x in box):raise ValueError("invalid prompt box")
            x1,y1,x2,y2=box
            if not 0<=x1<x2<=shape[1] or not 0<=y1<y2<=shape[0]:raise ValueError("box outside RGB")
            parsed.append(list(box))
        ids=list(range(1,len(boxes)+1))
        with torch.inference_mode():
            session=self.processor.init_video_session(video=[np.ascontiguousarray(f) for f in frames],inference_device="cpu",inference_state_device="cpu",processing_device="cpu",video_storage_device="cpu",max_vision_features_cache_size=1,dtype=torch.float32)
            self.processor.add_inputs_to_inference_session(inference_session=session,frame_idx=0,obj_ids=list(ids),input_boxes=[parsed])
            self.model(inference_session=session,frame_idx=0)
            results=[]
            for output in self.model.propagate_in_video_iterator(session):
                index=int(output.frame_idx)
                masks=self.processor.post_process_masks([output.pred_masks.cpu()],original_sizes=[shape[:2]],binarize=False)[0]
                if index!=len(results) or list(session.obj_ids)!=ids or tuple(masks.shape)!=(len(ids),1,*shape[:2]) or not bool(torch.isfinite(masks).all()):raise RuntimeError("SAM box output contract")
                results.append({"sample_index":index,"objects":[{"object_id":oid,"mask":(masks[pos,0]>0).numpy().astype(np.bool_,copy=True)} for pos,oid in enumerate(ids)]})
        if len(results)!=len(frames):raise RuntimeError("SAM frame count mismatch")
        self.verify_unchanged()
        return results


class CompletionDepthEstimator(DepthEstimator):
    """Same pinned network, explicit new execution setting; old backend unchanged."""
    def __init__(self):
        super().__init__()
        _configure()
        self._metadata.update(threads=CPU_THREADS,seed=20261211,completion_execution_override='four CPU threads; legacy Day5 implementation and evidence unchanged')
