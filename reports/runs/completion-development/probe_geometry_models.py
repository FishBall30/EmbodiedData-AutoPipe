"""Development smoke on the first calibration frame, not a test metric run."""
from pathlib import Path
import json
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'src'))
from embodied_data.bop_source import BopReader
from embodied_data.depth_backend import DepthEstimator
from embodied_data.vision_backends import BoxSam2Tracker
output=ROOT/'data/processed/completion-geometry-smoke-v1';output.mkdir(exist_ok=False)
with BopReader()as reader:
    frame=reader.load(reader.selection()[0]);obj=frame['objects'][0]
    depth=DepthEstimator();relative=depth.infer(frame['rgb'])
    tracker=BoxSam2Tracker(ROOT/'checkpoints/sam2-tiny')
    prediction=tracker.track_boxes([frame['rgb']],[obj['visible_box_xyxy']])[0]['objects'][0]['mask']
    np.save(output/'relative.npy',relative,allow_pickle=False);np.save(output/'mask.npy',prediction,allow_pickle=False)
    record={'purpose':'calibration frame API smoke only; no heldout accuracy claim','scene':frame['scene'],'image_id':frame['image_id'],
        'relative_shape':list(relative.shape),'relative_finite':bool(np.isfinite(relative).all()),'mask_shape':list(prediction.shape),
        'foreground_pixels':int(prediction.sum()),'annotation_rotation_normalization':obj['rotation_annotation_normalization'],
        'depth':depth.metadata(),'sam':tracker.metadata()}
    depth.verify_unchanged();tracker.verify_unchanged();reader.verify_unchanged()
    (output/'summary.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'status':'completed','relative_shape':list(relative.shape),'mask_foreground_pixels':int(prediction.sum()),'heldout_evaluation':False}),flush=True)
