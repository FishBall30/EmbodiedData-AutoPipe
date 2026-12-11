"""Real local Qwen2.5-VL, preserving raw generation and strict schema failures."""
from __future__ import annotations
import copy
import hashlib
import json
import os
import time
import numpy as np
from .completion_assets import ROOT,resource_info,verify_resource
from .semantic_quality import parse_semantics

SYSTEM = '''You annotate sparse robot keyframes for noncommercial research. Output exactly one JSON object, no markdown. These images are sparse samples, not full video. Do not infer precise unseen transition times, task success, forces, contact certainty, or physical units. Use unknown if unsupported. Visible object names must be used consistently. All frame indices are zero-based sampled-frame indices.
Required schema (all keys mandatory):
{"scene":{"task":"brief observed task","lighting":"bright|dim|mixed|unknown","occlusion":"low|medium|high|unknown"},"objects":[{"name":"short unique name","material":"unknown|plastic|metal|ceramic|other","position":"left|center|right|unknown","evidence_frames":[0]}],"segments":[{"start_frame":0,"end_frame":1,"action":"approach|grasp|move|place|press|recover|idle|unknown","object":"exact object name or unknown","gripper":"open|closed|changing|unknown","description":"brief visual evidence"}],"relations":[{"subject":"exact object name","relation":"near|touching_candidate|above|inside_candidate|unknown","object":"exact object name","frame":0}]}
Use no more than 4 objects, 4 segments and 4 relations. Segments must be ordered, start<=end, and next start>=previous end. Materials and relations are visual candidates, not verified labels.'''

class QwenVisualAnnotator:
    def __init__(self,*,device='cuda',max_new_tokens=640,max_pixels=200704):
        # Set before any CUDA context creation; no credentials or remote execution.
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
        import torch
        import transformers
        from transformers import AutoProcessor,Qwen2_5_VLForConditionalGeneration
        if device not in ('cuda','cpu')or type(max_new_tokens)is not int or not 1<=max_new_tokens<=2048 or type(max_pixels)is not int or not 3136<=max_pixels<=802816:raise ValueError('invalid VLM resource configuration')
        if device=='cuda'and not torch.cuda.is_available():raise RuntimeError('CUDA explicitly requested but unavailable')
        self.directory=ROOT/resource_info('qwen_vl')['directory'];self.assets=verify_resource('qwen_vl',self.directory)
        self.device=device;self.max_new_tokens=max_new_tokens
        torch.set_num_threads(1)
        if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)
        torch.manual_seed(20261211);torch.use_deterministic_algorithms(True)
        if device=='cuda':torch.cuda.manual_seed_all(20261211)
        torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False);torch.backends.cuda.enable_math_sdp(True)
        dtype=torch.bfloat16 if device=='cuda'else torch.float32
        self.processor=AutoProcessor.from_pretrained(str(self.directory),local_files_only=True,trust_remote_code=False,min_pixels=3136,max_pixels=max_pixels)
        self.model,info=Qwen2_5_VLForConditionalGeneration.from_pretrained(str(self.directory),local_files_only=True,trust_remote_code=False,use_safetensors=True,dtype=dtype,attn_implementation='eager',output_loading_info=True)
        if any(info.get(k)for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')):raise RuntimeError('VLM checkpoint did not completely load')
        self.model.to(device).eval().requires_grad_(False)
        attention=sorted({module.config._attn_implementation for module in self.model.modules()if hasattr(module,'config')and getattr(module.config,'_attn_implementation',None)})
        if attention!=['eager']:raise RuntimeError('VLM attention not fully eager')
        self._metadata={'assets':self.assets,'torch':torch.__version__,'transformers':transformers.__version__,'device':device,'dtype':str(dtype),'attention':attention,
            'threads':1,'seed':20261211,'deterministic_algorithms':True,'max_new_tokens':max_new_tokens,'max_pixels_per_frame':max_pixels,'do_sample':False,
            'gpu_name':torch.cuda.get_device_name(0)if device=='cuda'else None,'load_info_counts':{k:len(info.get(k,[]))for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')},
            'input_protocol':'five independent image tokens with actual timestamp text; not pretending original-FPS video','license_scope':'noncommercial research and evaluation'}
        self.verify_unchanged()
    def metadata(self):return copy.deepcopy(self._metadata)
    def verify_unchanged(self):
        if verify_resource('qwen_vl',self.directory)!=self.assets:raise RuntimeError('VLM assets changed')
        return True
    def annotate(self,frames,timestamps):
        import torch
        from PIL import Image
        if type(frames)is not list or not 1<=len(frames)<=5 or len(timestamps)!=len(frames):raise ValueError('VLM needs 1..5 aligned frames/timestamps')
        if any(type(t)not in (int,float)or not np.isfinite(t)for t in timestamps)or any(b<=a for a,b in zip(timestamps,timestamps[1:])):raise ValueError('invalid VLM timestamps')
        content=[];images=[];hashes=[]
        for index,(frame,timestamp)in enumerate(zip(frames,timestamps,strict=True)):
            if type(frame)is not np.ndarray or frame.dtype!=np.uint8 or frame.shape!=(480,640,3):raise ValueError('VLM RGB contract')
            content.extend([{'type':'text','text':f'Frame {index}, episode timestamp {timestamp:.6f} seconds:'},{'type':'image'}])
            images.append(Image.fromarray(frame));hashes.append(hashlib.sha256(frame.tobytes(order='C')).hexdigest())
        content.append({'type':'text','text':f'Annotate only visible evidence in these {len(frames)} frames. Return the required JSON object directly. The first character of your response must be {{ and the last must be }}. Never use a markdown code fence (including ```json), headings, explanations, or any text before or after the JSON. Keep the exact required keys and enum values; use unknown for unsupported observations.'})
        messages=[{'role':'system','content':SYSTEM},{'role':'user','content':content}]
        rendered=self.processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
        inputs=self.processor(text=[rendered],images=images,padding=True,return_tensors='pt').to(self.device)
        input_length=int(inputs['input_ids'].shape[1])
        if input_length>8192:raise ValueError('VLM input exceeds frozen token bound')
        if self.device=='cuda':torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        started=time.perf_counter()
        with torch.inference_mode():generated=self.model.generate(**inputs,max_new_tokens=self.max_new_tokens,do_sample=False,use_cache=True,temperature=None,top_p=None,top_k=None)
        if self.device=='cuda':torch.cuda.synchronize()
        elapsed=time.perf_counter()-started
        tokens=generated[0,input_length:].detach().cpu().tolist()
        text=self.processor.decode(tokens,skip_special_tokens=True,clean_up_tokenization_spaces=False)
        eos=self.model.generation_config.eos_token_id
        eos=[eos]if type(eos)is int else eos
        stopped=bool(tokens and tokens[-1]in eos)
        record={'input_rgb_sha256':hashes,'timestamps_s':timestamps,'rendered_prompt':rendered,'input_tokens':input_length,'output_tokens':len(tokens),
                'generated_token_ids':tokens,'raw_text':text,'elapsed_seconds':elapsed,'finish_reason':'eos'if stopped else'length',
                'peak_gpu_allocated_bytes':torch.cuda.max_memory_allocated()if self.device=='cuda'else None,'parsed':None,'parse_error':None}
        if not stopped:record['parse_error']='generation_length_limit'
        else:
            try:record['parsed']=parse_semantics(text,len(frames))
            except (ValueError,TypeError)as error:record['parse_error']=type(error).__name__
        return record
