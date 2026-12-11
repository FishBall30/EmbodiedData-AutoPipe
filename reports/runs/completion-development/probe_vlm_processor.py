"""Real CPU processor contract check only; no model is instantiated or run."""
from pathlib import Path
import hashlib
import json
import sys
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'src'))
from embodied_data.completion_io import read_frames
from embodied_data.vlm_backend import SYSTEM
from transformers import AutoProcessor
from PIL import Image
samples,frames=read_frames(ROOT/'data/processed/completion-coffee-samples-dev-v1',1)
processor=AutoProcessor.from_pretrained(str(ROOT/'checkpoints/qwen2.5-vl-3b'),local_files_only=True,trust_remote_code=False,min_pixels=3136,max_pixels=200704)
content=[]
for index,sample in enumerate(samples):
    content.extend([{'type':'text','text':f"Frame {index}, episode timestamp {sample['episode_timestamp_s']:.6f} seconds:"},{'type':'image'}])
content.append({'type':'text','text':'Annotate only visible evidence in these 5 frames. Return the required JSON.'})
messages=[{'role':'system','content':SYSTEM},{'role':'user','content':content}]
rendered=processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
result=processor(text=[rendered],images=[Image.fromarray(frame)for frame in frames],padding=True,return_tensors='pt')
assert all(value.device.type=='cpu'for value in result.values())
assert result['input_ids'].shape[1]<=8192
print(json.dumps({'purpose':'development CPU processor check, not VLM inference','model_instantiated':False,'GPU_forward_executed':False,
    'episode_id':1,'images':len(frames),'rendered_prompt_sha256':hashlib.sha256(rendered.encode()).hexdigest(),
    'tensor_shapes':{key:list(value.shape)for key,value in result.items()},'image_grid_thw':result['image_grid_thw'].tolist(),
    'input_tokens':int(result['input_ids'].shape[1]),'max_new_tokens_planned':640,'input_hashes':[row['rgb_sha256']for row in samples]}),flush=True)
