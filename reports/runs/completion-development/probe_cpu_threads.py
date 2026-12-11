"""Development-only CPU throughput probe; explicit runtime override, no GT score."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'scripts'))
from embodied_data.completion_io import read_frames
from embodied_data.vision_backends import BoxSam2Tracker
from run_coffee_vision import best,LABELS
parser=argparse.ArgumentParser();parser.add_argument('--threads',type=int,choices=(1,2,4),required=True);args=parser.parse_args()
samples,frames=read_frames(ROOT/'data/processed/completion-coffee-samples-dev-v1',1)
detections=json.loads((ROOT/'data/processed/completion-perception-smoke-v1/episode-001/perception.json').read_text())['detections']
labels=[label for label in LABELS if best(detections['0'],label)]
boxes=[best(detections['0'],label)['box_xyxy']for label in labels]
model=BoxSam2Tracker(ROOT/'checkpoints/sam2-tiny')
import torch
torch.set_num_threads(args.threads)
started=time.perf_counter();result=model.track_boxes(frames[:3],boxes);elapsed=time.perf_counter()-started
comparisons=[]
for index,label in enumerate(labels):
    predicted=result[1]['objects'][index]['mask']
    old=np.load(ROOT/f'data/processed/completion-tracking-smoke-v1/episode-001/forward-{LABELS.index(label)}-1.npy',allow_pickle=False)
    comparisons.append({'label':label,'equal_mask_pixels':bool(np.array_equal(predicted,old)),
        'disagreeing_pixels':int(np.count_nonzero(predicted!=old)),'mask_sha256':hashlib.sha256(predicted.tobytes()).hexdigest()})
print(json.dumps({'scope':'development episode1 first3 frames, CPU throughput probe only','effective_torch_threads':torch.get_num_threads(),
    'explicit_runtime_override_of_legacy_backend_thread_default':True,'frames':3,'objects':len(labels),'elapsed_seconds':elapsed,
    'comparison_with_single_thread_sample1':comparisons,'heldout_evaluation':False,'model_files_unchanged':model.verify_unchanged()}),flush=True)
