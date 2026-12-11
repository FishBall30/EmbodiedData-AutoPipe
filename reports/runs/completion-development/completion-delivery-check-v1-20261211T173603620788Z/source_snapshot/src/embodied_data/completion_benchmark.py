"""Counterfactual edit-detection benchmark; original trajectories are not fault GT."""
from __future__ import annotations
import copy
import hashlib
import json
import numpy as np
from .coffee_source import episode_splits

TYPES=('frame_drop','position_jump','mask_drift','long_idle','text_mismatch')

def bundle_hash(bundle):
    result=hashlib.sha256()
    for name in sorted(bundle):
        value=bundle[name];result.update(name.encode()+b'\0')
        if isinstance(value,np.ndarray):
            result.update(str(value.dtype).encode());result.update(str(value.shape).encode());result.update(value.tobytes(order='C'))
        else:result.update(json.dumps(value,sort_keys=True,allow_nan=False).encode())
    return result.hexdigest()

def selected_test_episodes():
    # episode_splits preserves the frozen hash order.
    test=[eid for eid,split in episode_splits().items()if split=='test']
    return test[:2]

def inject(bundle,kind):
    if kind not in TYPES:raise ValueError('unknown independent edit type')
    before=bundle_hash(bundle);output=copy.deepcopy(bundle);edits=[]
    if kind=='frame_drop':
        index=len(output['timestamps_s'])//2
        output['timestamps_s']=np.delete(output['timestamps_s'],index)
        output['state']=np.delete(output['state'],index,axis=0)
        edits=[{'operation':'delete_time_and_state_row','index':index}]
    elif kind=='position_jump':
        index=len(output['state'])//2;output['state'][index,0]+=10.
        edits=[{'operation':'add_native_state_value','row':index,'column':0,'delta':10.,'physical_unit':'unknown'}]
    elif kind=='mask_drift':
        if output['masks']is None:raise ValueError('mask modality unavailable; do not fabricate a baseline')
        old=output['masks'][2].copy();shift=160;new=np.zeros_like(old)
        new[:,shift:]=old[:,:-shift]
        if np.array_equal(old,new):raise ValueError('mask edit has no observable effect')
        output['masks'][2]=new;edits=[{'operation':'translate_mask_no_wrap','sample_index':2,'delta_x_pixels':shift,'delta_y_pixels':0}]
    elif kind=='long_idle':
        start=len(output['state'])//4;end=3*len(output['state'])//4
        output['state'][start:end]=output['state'][start]
        edits=[{'operation':'repeat_state','start_row':start,'end_row_exclusive':end,'time_unchanged':True}]
    else:
        output['task']='Fold a blue towel on the table.'
        edits=[{'operation':'replace_declared_task','new_value':output['task']}]
    after=bundle_hash(output)
    if before==after:raise ValueError('injection did not change bytes')
    return output,{'type':kind,'expected_edit_labels':[kind],'input_sha256':before,'output_sha256':after,'edits':edits,'truth_scope':'known edit occurrence, not a physical fault annotation'}

def detect(bundle,*,jump_threshold_native=.5,idle_duration_s=2.,mask_iou_threshold=.3):
    """Frozen edit-sensitive rules. They may also fire on unedited real behavior."""
    times=np.asarray(bundle['timestamps_s'],dtype=float);state=np.asarray(bundle['state'],dtype=float)
    if times.ndim!=1 or state.ndim!=2 or len(times)!=len(state)or len(times)<2 or not np.isfinite(times).all()or not np.isfinite(state).all()or np.any(np.diff(times)<=0):raise ValueError('invalid time/state bundle')
    labels=[];unknown=[]
    dt=np.diff(times)
    if np.any(dt>1.5/50+1e-6):labels.append('frame_drop')
    step=np.linalg.norm(np.diff(state,axis=0),axis=1)
    if np.any(step>jump_threshold_native):labels.append('position_jump')
    start=None
    for i,static in enumerate([*(step<1e-8),False]):
        if static and start is None:start=i
        if not static and start is not None:
            if times[i]-times[start]>=idle_duration_s:labels.append('long_idle');break
            start=None
    if bundle['task']!=bundle['expected_task']:labels.append('text_mismatch')
    if bundle['masks']is None or bundle['reverse_masks']is None:unknown.append('mask_drift')
    else:
        a,b=np.asarray(bundle['masks']),np.asarray(bundle['reverse_masks'])
        if a.dtype!=np.bool_ or b.dtype!=np.bool_ or a.shape!=b.shape or a.ndim!=3:raise ValueError('invalid boolean masks')
        for first,second in zip(a,b,strict=True):
            union=int((first|second).sum())
            if union and int((first&second).sum())/union<mask_iou_threshold:labels.append('mask_drift');break
    return {'labels':sorted(set(labels)),'not_evaluable':unknown,'real_fault_truth':None}

def confusion(cases):
    result={}
    for kind in TYPES:
        tp=fp=fn=tn=excluded=0
        for case in cases:
            if kind in case['predicted']['not_evaluable']:excluded+=1;continue
            actual=kind in case['expected_edit_labels'];predicted=kind in case['predicted']['labels']
            tp+=actual and predicted;fp+=not actual and predicted;fn+=actual and not predicted;tn+=not actual and not predicted
        result[kind]={'tp':tp,'fp':fp,'fn':fn,'tn':tn,'excluded':excluded,'precision':tp/(tp+fp)if tp+fp else None,'recall':tp/(tp+fn)if tp+fn else None}
    return {'by_type':result,'case_count':len(cases),'truth_scope':'controlled edit presence, including unedited paired controls; not real physical-fault accuracy',
            'baseline_warning':'a source cue on an unedited control counts as edit-detection FP; source fault truth remains unknown'}
