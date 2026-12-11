"""Read-only numeric diagnosis of fixed 18 original BOP pose annotations."""
import hashlib
import json
from pathlib import Path
import sys
import zipfile
import numpy as np
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'src'))
from embodied_data.bop_source import BopReader

records=[]
with BopReader()as reader:
    for item in reader.selection(6):
        raw=reader.read(item['scene']+'/scene_gt.json')
        objects=json.loads(raw)[str(item['image_id'])]
        for index,obj in enumerate(objects):
            R=np.asarray(obj['cam_R_m2c'],dtype=float).reshape(3,3)
            determinant=float(np.linalg.det(R));defect=float(np.max(np.abs(R.T@R-np.eye(3))))
            u,_,vt=np.linalg.svd(R);projection=float(np.linalg.norm(u@vt-R))
            records.append({'scene':item['scene'],'image_id':item['image_id'],'split':item['split'],'object_id':obj['obj_id'],
                            'annotation_member_sha256':hashlib.sha256(raw).hexdigest(),'determinant':determinant,'orthogonality_max_abs':defect,
                            'nearest_orthogonal_projection_frobenius':projection,'passes_original_1e_3':defect<=1e-3 and determinant>0 and abs(determinant-1)<=1e-3})
print(json.dumps({'scope':'original annotation metadata only; no model inference; unchanged tolerance','records':records,'valid':sum(r['passes_original_1e_3']for r in records),'total':len(records)},indent=2),flush=True)
