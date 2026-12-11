"""Reproduce first real BOP adapter rejection before correcting numeric handling."""
from pathlib import Path
import json
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'src'))
from embodied_data.bop_source import BopReader
with BopReader()as reader:
    chosen=reader.selection();first=chosen[0]
    raw=reader.json(first['scene']+'/scene_gt.json')[str(first['image_id'])][0]
    R=np.asarray(raw['cam_R_m2c']).reshape(3,3)
    print(json.dumps({'scene_count':len(reader.scenes),'selected_frames':len(chosen),'first_scene':first['scene'],'first_image_id':first['image_id'],
        'orthogonality_max_abs':float(np.abs(R.T@R-np.eye(3)).max()),'determinant':float(np.linalg.det(R))}),flush=True)
    frame=reader.load(first)
    print(json.dumps({'loaded':True,'shape':list(frame['rgb'].shape),'gt_masks':sum(o['visible_mask']is not None for o in frame['objects'])}),flush=True)
