"""Independent arithmetic/path audit of saved completion artifacts.

This script imports no project model, detector, geometry, QA or metric code.
It never executes model inference. Raw source arrays remain local/ignored.
"""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime,timezone
import hashlib
import importlib.metadata
import io
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import time
import zipfile
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[3]


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb')as stream:
        while block:=stream.read(1024*1024):h.update(block)
    return h.hexdigest()


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def require(condition,message):
    if not condition:raise AssertionError(message)
def near(actual,expected,label,atol=1e-9):
    if actual is None or expected is None:require(actual is expected,label+' null mismatch')
    else:require(bool(np.allclose(actual,expected,atol=atol,rtol=1e-8,equal_nan=False)),label+' numeric mismatch')
def inventory(path):return {p.relative_to(path).as_posix():sha(p)for p in sorted(path.rglob('*'))if p.is_file()}
def git_blob(commit,path):return subprocess.check_output(['git','show',commit+':'+path],cwd=ROOT)
def local_output(info):
    target=(ROOT/info['path']).resolve();require(target.is_relative_to((ROOT/'data/processed').resolve()),'output escaped ignored local tree');return target


def audit_run(path):
    value=read(path);require(value['status']=='completed'and value['exit_code']==0,'run not completed')
    require(value['working_tree_clean']is True and value['source_unchanged_during_run']is True,'not clean unchanged code evidence')
    source=read(path.parent/'source_manifest.json')
    for name,digest in source.items():require(hashlib.sha256(git_blob(value['code_commit'],name)).hexdigest()==digest,'Git A source mismatch: '+name)
    tests=0
    for step in value['steps']:
        require(step['exit_code']==0 and step['passed'],'failed step')
        for stream in ('stdout','stderr'):require(sha(path.parent/step[stream+'_path'])==step[stream+'_sha256'],'raw stream hash changed')
        ownership=step['process_ownership'];require(ownership['cleanup_success']and not ownership['timed_out']and not ownership['pids_after_cleanup'],'owned process cleanup failed')
        if step['name']=='tests':
            log=(path.parent/step['stderr_path']).read_text(encoding='utf-8',errors='replace')
            match=re.search(r'Ran (\d+) tests? in',log);require(bool(match),'test count missing')
            tests=int(match.group(1));require(tests==step['tests_run']and log.rstrip().endswith('OK'),'actual tests differ')
    count=0
    for info in value['outputs'].values():
        actual=inventory(local_output(info));require(actual==info['artifacts_sha256'],'artifact SHA mismatch');count+=len(actual)
    return value,{'run_id':value['run_id'],'run_sha256':sha(path),'code_commit':value['code_commit'],'source_files':len(source),'steps':len(value['steps']),'tests':tests,'artifacts':count}


def audit_cpu_recovery(cpu):
    require(cpu['phase']=='cpu_resume','expected explicit geometry-only recovery')
    receipt=cpu['cpu_resume_input'];parent_path=ROOT/'reports/runs'/receipt['parent_run_id']/'run.json';parent=read(parent_path)
    require(parent['status']=='failed'and parent['exit_code']==1 and parent['phase']=='cpu','original failed parent was rewritten')
    require(parent['code_commit']==receipt['parent_code_commit']and sha(parent_path)==receipt['parent_run_sha256'],'parent identity differs')
    require(parent['working_tree_clean']and parent['source_unchanged_during_run'],'parent completed stages have dirty/changed source')
    require(sha(parent_path.parent/'source_manifest.json')==receipt['parent_source_manifest_sha256'],'parent source manifest identity')
    source=read(parent_path.parent/'source_manifest.json')
    for name,digest in source.items():require(hashlib.sha256(git_blob(parent['code_commit'],name)).hexdigest()==digest,'parent Git source bytes differ')
    expected=['tests','scaffold','prepare','perception','tracking','geometry']
    require([s['name']for s in parent['steps']]==expected,'original stage sequence changed')
    for index,step in enumerate(parent['steps']):
        require((step['exit_code']==0 and step['passed'])if index<5 else(step['exit_code']!=0 and not step['passed']),'original failure-stage identity differs')
        for stream in ('stdout','stderr'):require(sha(parent_path.parent/step[stream+'_path'])==step[stream+'_sha256'],'parent actual stream differs')
    require([s['name']for s in cpu['steps']]==['tests','geometry'],'recovery silently reran an inherited model stage')
    inherited=('samples','perception','tracking');require(set(parent['outputs'])==set(inherited),'parent completed output set differs')
    for name in inherited:
        before=parent['outputs'][name];after=cpu['outputs'][name]
        require(after['path']==before['path']and after['artifacts_sha256']==before['artifacts_sha256'],'inherited artifact identity changed')
        require(after['inherited_from']=={'run_id':parent['run_id'],'code_commit':parent['code_commit'],'not_regenerated_by_this_run':True},'inherited provenance not explicit')
        require(inventory(local_output(after))==before['artifacts_sha256'],'inherited actual bytes differ')
    require(receipt['inherited_steps']=={s['name']:s for s in parent['steps']if s['name']in('prepare','perception','tracking')},'inherited step timing/log references differ')
    require(receipt['protocol']==parent['protocol']==cpu['protocol'],'protocol changed across recovery')
    matches=[p for p in (ROOT/'reports/runs').glob('completion-clean-*/run.json')if read(p).get('formal_run')==cpu['run_id']]
    require(len(matches)==1,'recovery wrapper not unique');folder=matches[0].parent
    require(sha(folder/'cpu-resume-input.json')==receipt['receipt_sha256'],'recovery receipt bytes differ')
    require(inventory(folder/'failed-parent-run')==inventory(parent_path.parent),'archived failed report copy differs')
    return {'failed_parent_run':parent['run_id'],'failed_parent_code':parent['code_commit'],'failed_parent_status_retained':'failed',
        'parent_source_files':len(source),'parent_original_streams':12,'inherited_stages':list(inherited),'newly_executed_steps':['tests','geometry'],'no_repeated_visual_inference':True}


def audit_assets(commit,names):
    manifest=json.loads(git_blob(commit,'data/manifests/completion_assets.json'));total=0;byte_count=0
    for name in names:
        resource=manifest['resources'][name]
        for entry in resource['files']:
            path=ROOT/resource['directory']/entry['path'];size=path.stat().st_size
            require(size==entry['size_bytes'],'asset length differs')
            content=hashlib.sha256();blob_hash=hashlib.sha1(b'blob '+str(size).encode()+b'\0')
            with path.open('rb')as stream:
                while block:=stream.read(1024*1024):content.update(block);blob_hash.update(block)
            require(entry.get('sha256',content.hexdigest())==content.hexdigest(),'LFS/actual SHA differs')
            blob=blob_hash.hexdigest()
            require(entry.get('git_blob_sha1',blob)==blob,'official small-file blob differs')
            total+=1;byte_count+=size
    return {'official_resources':list(names),'files':total,'bytes':byte_count}


def splits():
    order=sorted(range(50),key=lambda i:hashlib.sha256(f'20261211:{i}'.encode()).hexdigest())
    return {eid:'development'if i<30 else'validation'if i<40 else'test'for i,eid in enumerate(order)}


def audit_legacy_models(cpu):
    count=0
    for name,folder in (('sam2_model.json','sam2-tiny'),('depth_model.json','depth-anything-v2-small')):
        fixed=json.loads(git_blob(cpu['code_commit'],'data/manifests/'+name))
        for entry in fixed['files']:
            path=ROOT/'checkpoints'/folder/entry['path'];require(path.stat().st_size==entry['size_bytes']and sha(path)==entry['sha256'],'SAM/depth asset differs');count+=1
    return {'unchanged_legacy_model_files':count,'new_model_forward_calls':0}


def audit_samples(cpu):
    import av
    directory=local_output(cpu['outputs']['samples']);record=read(directory/'samples.json');items=record['samples'];split=splits()
    require(len(items)==250 and record['decoded_frames']==55000,'sample denominator differs')
    expected={(eid,frame)for eid in range(50)for frame in (0,274,549,824,1099)}
    require({(r['episode_id'],r['frame_id'])for r in items}==expected,'sample coverage differs')
    selected={r['global_frame_index']:r for r in items};require(len(selected)==250,'duplicate sample index')
    for row in items:
        require(row['global_frame_index']==row['episode_id']*1100+row['frame_id'],'source event identity differs')
        require(row['split']==split[row['episode_id']],'group split differs')
        image=np.array(Image.open(directory/row['image']).convert('RGB'))
        require(image.shape==(480,640,3)and hashlib.sha256(image.tobytes()).hexdigest()==row['rgb_sha256'],'saved RGB bytes differ')
    source=ROOT/'data/raw/aloha-coffee-v3/videos/observation.images.cam_high/chunk-000/file-000.mp4'
    decoded=0;previous=None;matched=0
    with av.open(str(source))as container:
        for index,frame in enumerate(container.decode(video=0)):
            decoded+=1;require(frame.pts is not None,'missing PTS');pts=float(frame.pts*frame.time_base)
            require(previous is None or pts>previous,'nonmonotonic real PTS');previous=pts
            if index in selected:
                row=selected[index];rgb=frame.to_ndarray(format='rgb24')
                require(hashlib.sha256(rgb.tobytes()).hexdigest()==row['rgb_sha256'],'decoded RGB differs')
                near(pts,row['video_pts_s'],'PTS',1e-12);matched+=1
    require(decoded==55000 and matched==250,'actual decoded counts differ')
    return {'actual_frames_decoded':decoded,'selected_RGB_hashes_verified':matched,'split_counts':dict(Counter(split.values()))}


def audit_tracking(cpu):
    perception=local_output(cpu['outputs']['perception']);tracking=local_output(cpu['outputs']['tracking'])
    labels=('cup','robot gripper','coffee capsule');masks=compared=low=prop_comp=prop_low=redetect_low=0
    for eid in range(50):
        folder=tracking/f'episode-{eid:03d}';record=read(folder/'tracking.json');actual_masks={}
        for path in folder.glob('*.npy'):
            value=np.load(path,allow_pickle=False);require(value.dtype==np.bool_ and value.shape==(480,640),'mask dtype/shape differs')
            actual_masks[path.stem]=value
        require(len(actual_masks)==record['saved_masks'],'mask count differs');masks+=len(actual_masks)
        for item in record['bidirectional_comparisons']:
            index=labels.index(item['label']);a=actual_masks.get(f"forward-{index}-{item['sample_index']}");b=actual_masks.get(f"backward-{index}-{item['sample_index']}")
            union=int(np.logical_or(a,b).sum())if a is not None and b is not None else 0
            iou=int(np.logical_and(a,b).sum())/union if union else None
            near(item['iou'],iou,'bidirectional IoU');expected_kind='prompt_anchor'if item['sample_index']in(0,2,4)else'propagation_only'
            require(item['comparison_kind']==expected_kind,'anchor/propagation classification differs')
            require(item['low_consistency_candidate']==(iou<.3 if iou is not None else None),'tracking threshold differs')
            compared+=iou is not None;low+=iou is not None and iou<.3
            prop_comp+=iou is not None and expected_kind=='propagation_only';prop_low+=iou is not None and iou<.3 and expected_kind=='propagation_only'
        for event in record['prompt_events']:
            x=event['redetection_vs_previous_iou'];require(event['redetection_low_iou_candidate']==(x<.1 if x is not None else None),'redetection flag differs');redetect_low+=x is not None and x<.1
        feature=np.load(perception/f'episode-{eid:03d}/dinov2.npy',allow_pickle=False)
        require(feature.shape==(5,384)and feature.dtype==np.float32 and np.isfinite(feature).all(),'DINO artifact contract')
        near(np.linalg.norm(feature,axis=1),np.ones(5),'DINO normalization',2e-6)
        for index in range(5):
            relative=np.load(perception/f'episode-{eid:03d}/frame-{index}.relative.npy',allow_pickle=False)
            require(relative.dtype==np.float32 and relative.shape==(480,640)and np.isfinite(relative).all(),'relative depth artifact contract')
    summary=read(tracking/'summary.json');require(summary['episodes']==50 and summary['sampled_frames']==250,'tracking scope differs')
    require(sum(c['masks']for c in summary['counts'])==masks,'summary mask count')
    for field,total in (('comparable',compared),('low_consistency',low),('propagation_only_comparable',prop_comp),('propagation_only_low',prop_low),('redetection_low_iou',redetect_low)):
        require(sum(c[field]for c in summary['counts'])==total,'tracking aggregate differs: '+field)
    require(summary['human_review']=='pending'and summary['source_mask_accuracy']is None,'candidate promoted to GT')
    return {'episodes':50,'masks':masks,'bidirectional_comparable':compared,'low_candidates':low,'propagation_only_comparable':prop_comp,'propagation_only_low':prop_low,'redetection_low':redetect_low,
        'redetection_audit_limit':'threshold flags of saved IoUs verified; pre-reprompt masks were overwritten at anchors, so those underlying redetection IoUs cannot be independently reconstructed from final masks'}


def audit_geometry(cpu):
    folder=local_output(cpu['outputs']['geometry']);records=read(folder/'frames.json');summary=read(folder/'summary.json');fits=read(folder/'calibration.json')
    require(len(records)==18 and sum(r['split']=='heldout'for r in records)==12,'BOP frame denominators differ')
    depth_sums=np.zeros(3);valid_count=target_count=0;pixel_counts=np.zeros(4,dtype=np.int64);instances=0;pose_lookup={};cloud_lookup={};pose_available=0;expected_pairs=[]
    with zipfile.ZipFile(ROOT/'data/raw/tudl-archives/tudl_test_bop19.zip')as archive:
        def arr(name):return np.array(Image.open(io.BytesIO(archive.read(name))))
        for fit in fits:
            scene=fit['scene'];camera=json.loads(archive.read(scene+'/scene_camera.json'));gt=json.loads(archive.read(scene+'/scene_gt.json'))
            group=[r for r in records if r['scene']==scene];xs=[];ys=[]
            require(len(group)==6,'fixed six BOP frames per scene')
            for position,row in enumerate(group):
                if row['split']=='heldout':
                    require(position>=1,'heldout frame lacks predecessor')
                    for obj in row['objects']:
                        expected_pairs.append((scene,group[position-1]['image_id'],row['image_id'],obj['object_id'],group[position-1]['split']))
            require([r['image_id']for r in group[:2]]==fit['calibration_image_ids'],'calibration frame identity')
            for row in group[:2]:
                image=row['image_id'];stem=f'scene-{Path(scene).name}-image-{image:06d}'
                z=arr(f'{scene}/depth/{image:06d}.png').astype(float)*camera[str(image)]['depth_scale']/1000.
                raw=np.load(folder/(stem+'.relative.npy'),allow_pickle=False);indices=np.flatnonzero(z.ravel()>0)[::20]
                xs.extend(raw.ravel()[indices]);ys.extend(1/z.ravel()[indices])
            coefficient=np.linalg.lstsq(np.column_stack([xs,np.ones(len(xs))]),np.asarray(ys),rcond=None)[0]
            near([fit['a'],fit['b']],coefficient,'calibration coefficients');require(fit['fit_pixels']==len(xs),'calibration pixel denominator')
            for row in group:
                image=row['image_id'];stem=f'scene-{Path(scene).name}-image-{image:06d}';cam=camera[str(image)]
                z=arr(f'{scene}/depth/{image:06d}.png').astype(float)*cam['depth_scale']/1000.
                raw=np.load(folder/(stem+'.relative.npy'),allow_pickle=False);pred=np.load(folder/(stem+'.calibrated.npy'),allow_pickle=False)
                inverse=coefficient[0]*raw.astype(float)+coefficient[1];expected=np.zeros_like(raw,dtype=float);ok=np.isfinite(inverse)&(inverse>1e-8);expected[ok]=1/inverse[ok]
                near(pred,expected,'frozen calibration transfer',2e-5)
                valid=(pred>0)&(z>0);errors=np.abs(pred[valid]-z[valid]);count=int(valid.sum())
                require(row['depth_metrics']['count']==count,'depth pixel count')
                near(row['depth_metrics']['mae_m'],float(errors.mean())if count else None,'per-frame MAE')
                if row['split']=='heldout':
                    valid_count+=count;target_count+=int((z>0).sum());depth_sums+=np.array([errors.sum(),np.square(errors).sum(),(errors/z[valid]).sum()])
                for obj in row['objects']:
                    index=obj['instance_index'];oid=obj['object_id'];pose=gt[str(image)][index];require(pose['obj_id']==oid,'BOP instance identity')
                    mask=arr(f'{scene}/mask_visib/{image:06d}_{index:06d}.png')>0
                    predicted_path=folder/(stem+f'.object-{oid}.sam.npy')
                    if predicted_path.exists():
                        candidate=np.load(predicted_path,allow_pickle=False);counts=np.array([(mask&candidate).sum(),(~mask&candidate).sum(),(mask&~candidate).sum(),(~mask&~candidate).sum()],dtype=np.int64)
                        require([obj['mask_metrics'][k]for k in ('tp','fp','fn','tn')]==counts.tolist(),'SAM per-instance confusion differs')
                        if row['split']=='heldout':pixel_counts+=counts;instances+=1
                    yy,xx=np.nonzero(mask&(z>0));K=np.asarray(cam['cam_K']).reshape(3,3);zz=z[yy,xx]
                    expected_cloud=np.column_stack([(xx-K[0,2])*zz/K[0,0],(yy-K[1,2])*zz/K[1,1],zz])
                    if len(expected_cloud)>1000:expected_cloud=expected_cloud[np.linspace(0,len(expected_cloud)-1,1000,dtype=int)]
                    cloud=np.load(folder/(stem+f'.object-{oid}.cloud.npy'),allow_pickle=False);near(cloud,expected_cloud,'sensor oracle-mask pointcloud',1e-12)
                    rawR=np.asarray(pose['cam_R_m2c']).reshape(3,3)
                    defect=float(np.max(np.abs(rawR.T@rawR-np.eye(3))));determinant=float(np.linalg.det(rawR))
                    available=defect<=1e-3 and determinant>0 and abs(determinant-1)<=1e-3
                    normalization=obj['rotation_annotation_normalization'];near(normalization['orthogonality_max_abs_raw'],defect,'raw annotation defect');near(normalization['determinant_raw'],determinant,'raw annotation determinant')
                    require(normalization['maximum_allowed_orthogonality_and_determinant_defect']==1e-3,'original pose gate changed')
                    require(obj['pose_ground_truth_status']==('available'if available else'not_evaluable'),'pose availability differs from independent raw gate')
                    require(normalization['normalization_applied']is available,'invalid annotation was silently projected')
                    if available:
                        u,_,vt=np.linalg.svd(rawR);R=u@vt;pose_available+=1
                        near(normalization['projection_frobenius_norm'],float(np.linalg.norm(R-rawR)),'annotation correction size')
                    else:
                        R=None;require(normalization['projection_frobenius_norm']is None,'excluded annotation correction is not null')
                    pose_lookup[(scene,image,oid)]=(R,np.asarray(pose['cam_t_m2c'])/1000.)
                    cloud_lookup[(scene,image,oid)]=cloud
    metric=summary['depth'];require(metric['counts_and_sums']['count']==valid_count and metric['counts_and_sums']['target_count']==target_count,'pooled depth counts')
    near(metric['mae_m'],depth_sums[0]/valid_count,'pooled MAE');near(metric['rmse_m'],math.sqrt(depth_sums[1]/valid_count),'pooled RMSE');near(metric['absrel'],depth_sums[2]/valid_count,'pooled AbsRel');near(metric['valid_gt_coverage'],valid_count/target_count,'GT coverage')
    mask_metric=summary['sam_conditional_segmentation'];require([mask_metric[k]for k in ('tp','fp','fn','tn')]==pixel_counts.tolist()and mask_metric['instances']==instances,'pooled SAM confusion')
    near(mask_metric['micro_iou'],pixel_counts[0]/sum(pixel_counts[:3]),'pooled SAM IoU')
    pose_rows=read(folder/'pose.json');errors=[];calibration_references=0;excluded=0;total_calibration_references=0
    require([(p['scene'],p['previous_image_id'],p['image_id'],p['object_id'],p['previous_split'])for p in pose_rows]==expected_pairs,'fixed adjacent pair identities/order changed or bridged invalid endpoint')
    for pair in pose_rows:
        key=(pair['scene'],pair['image_id'],pair['object_id']);oldkey=(pair['scene'],pair['previous_image_id'],pair['object_id'])
        R,t=pose_lookup[key];oldR,oldt=pose_lookup[oldkey];total_calibration_references+=pair['previous_split']=='calibration'
        if R is None or oldR is None:
            require(pair['status']=='not_evaluable'and pair['alignment']is None and pair['errors']is None,'invalid endpoint has a pose score')
            require(pair['reason']=='one_or_both_adjacent_pose_annotations_fail_original_1e_3_gate','incorrect pose exclusion reason');excluded+=1;continue
        require(pair['status']=='evaluated','valid fixed pair unexpectedly excluded')
        truthR=R@oldR.T;trutht=t-truthR@oldt
        estimate=np.asarray(pair['alignment']['rotation']);translation=np.asarray(pair['alignment']['translation_m'])
        angle=math.degrees(math.acos(float(np.clip((np.trace(estimate@truthR.T)-1)/2,-1,1))));distance=float(np.linalg.norm(translation-trutht))
        near(pair['errors']['rotation_error_deg'],angle,'pose rotation error',1e-6);near(pair['errors']['translation_error_m'],distance,'pose translation error')
        cloud=cloud_lookup[oldkey]@estimate.T+translation;target=cloud_lookup[key]
        distances=[]
        for batch in np.array_split(cloud,10):distances.extend(np.sqrt(np.min(np.sum((batch[:,None]-target[None])**2,axis=2),axis=1)))
        distances=np.asarray(distances);keep=distances<=.08
        require(int(keep.sum())==pair['alignment']['inliers'],'ICP final inlier denominator')
        near(pair['alignment']['inlier_rmse_m'],float(np.sqrt(np.mean(distances[keep]**2)))if keep.any()else None,'ICP final residual')
        errors.append((angle,distance));calibration_references+=pair['previous_split']=='calibration'
    near(summary['relative_pose']['mean_rotation_error_deg'],float(np.mean([e[0]for e in errors]))if errors else None,'pose mean rotation',1e-6)
    near(summary['relative_pose']['mean_translation_error_m'],float(np.mean([e[1]for e in errors]))if errors else None,'pose mean translation')
    require(summary['relative_pose']['pairs']==len(pose_rows)and summary['relative_pose']['evaluated_pairs']==len(errors)and summary['relative_pose']['excluded_pairs']==excluded,'pose denominators changed')
    availability=summary['pose_annotation_availability'];require(availability['objects']==len(pose_lookup)and availability['available']==pose_available and availability['not_evaluable']==len(pose_lookup)-pose_available,'pose source availability counts differ')
    return {'calibration_frames':6,'heldout_frames':12,'heldout_SAM_instances':instances,'heldout_valid_depth_pixels':valid_count,
        'depth_mae_m':metric['mae_m'],'depth_rmse_m':metric['rmse_m'],'sam_conditional_micro_iou':mask_metric['micro_iou'],
        'pose_pairs':len(pose_rows),'evaluated_pairs':len(errors),'excluded_pairs':excluded,'pose_annotations_available':pose_available,'pose_annotations_not_evaluable':len(pose_lookup)-pose_available,
        'fixed_pairs_using_calibration_previous_frame':total_calibration_references,'evaluated_pairs_using_calibration_previous_frame':calibration_references,'conditional_pose_errors_recomputed':True}


def independent_semantic_failure(text):
    """Validate the recorded public contract without importing its parser."""
    def pairs(items):
        result={}
        for key,value in items:
            if key in result:raise ValueError('duplicate key')
            result[key]=value
        return result
    def no_constant(value):raise ValueError('nonfinite number')
    def keys(value,expected):return type(value)is dict and set(value)==set(expected)
    def string(value,limit):return type(value)is str and 1<=len(value)<=limit
    def index(value):return type(value)is int and 0<=value<5
    if type(text)is not str or not 1<=len(text)<=50000:return 'response_size'
    try:data=json.loads(text,object_pairs_hook=pairs,parse_constant=no_constant)
    except (ValueError,TypeError):return 'strict_JSON_syntax'
    if not keys(data,('scene','objects','segments','relations')):return 'root_fields'
    scene=data['scene']
    if not keys(scene,('task','lighting','occlusion'))or not string(scene['task'],500):return 'scene_fields'
    if scene['lighting']not in ('bright','dim','mixed','unknown')or scene['occlusion']not in ('low','medium','high','unknown'):return 'scene_category'
    for name,limit in (('objects',12),('segments',12),('relations',16)):
        if type(data[name])is not list or len(data[name])>limit:return 'list_bounds'
    names=[]
    for obj in data['objects']:
        if not keys(obj,('name','material','position','evidence_frames'))or not string(obj['name'],80):return 'object_fields'
        if obj['name']in names:return 'duplicate_object_name'
        names.append(obj['name'])
        if obj['material']not in ('unknown','plastic','metal','ceramic','other')or obj['position']not in ('left','center','right','unknown'):return 'object_category'
        values=obj['evidence_frames']
        if type(values)is not list or not 1<=len(values)<=5 or not all(index(i)for i in values)or len(set(values))!=len(values):return 'object_evidence_frames'
    previous=0
    for segment in data['segments']:
        if not keys(segment,('start_frame','end_frame','action','object','gripper','description')):return 'segment_fields'
        a,b=segment['start_frame'],segment['end_frame']
        if not index(a)or not index(b):return 'segment_frame_bounds'
        if a>b or a<previous:return 'segment_temporal_order'
        previous=b
        if type(segment['action'])is not str or segment['action']not in ('approach','grasp','move','place','press','recover','idle','unknown')or segment['gripper']not in ('open','closed','changing','unknown'):return 'action_gripper_category'
        if type(segment['object'])is not str or segment['object']not in names+['unknown']:return 'ungrounded_segment_object'
        if not string(segment['description'],400):return 'segment_description'
    for relation in data['relations']:
        if not keys(relation,('subject','relation','object','frame')):return 'relation_fields'
        if not index(relation['frame']):return 'relation_frame_bounds'
        if any(type(relation[k])is not str for k in ('subject','object','relation'))or relation['subject']not in names or relation['object']not in names:return 'ungrounded_relation_object'
        if relation['relation']not in ('near','touching_candidate','above','inside_candidate','unknown'):return 'relation_category'
    return None


def audit_vlm(vlm,cpu):
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(str(ROOT/'checkpoints/qwen2.5-vl-3b'),local_files_only=True,trust_remote_code=False)
    samples=read(local_output(cpu['outputs']['samples'])/'samples.json')['samples']
    folder=local_output(vlm['outputs']['vlm']);summary=read(folder/'summary.json');valid=inputs=outputs=0;failures=Counter()
    require(summary['episodes']==50 and len(summary['calls'])==50,'VLM call denominator')
    for eid,call in enumerate(summary['calls']):
        record=read(folder/f'episode-{eid:03d}.json');require(call['episode_id']==eid,'VLM episode order')
        require(len(record['generated_token_ids'])==record['output_tokens'],'generated token count')
        require(tokenizer.decode(record['generated_token_ids'],skip_special_tokens=True,clean_up_tokenization_spaces=False)==record['raw_text'],'raw text differs from actual token IDs')
        expected_images=[s['rgb_sha256']for s in samples if s['episode_id']==eid]
        require(record['input_rgb_sha256']==expected_images,'VLM input RGB hash differs from source')
        require(len(record['input_rgb_sha256'])==5 and len(record['timestamps_s'])==5,'VLM actual input image count')
        failure='generation_length_limit'if record['finish_reason']!='eos'else independent_semantic_failure(record['raw_text'])
        require((failure is None)==(record['parsed']is not None),'independent schema outcome differs')
        if failure is not None:failures[failure]+=1
        if record['parsed']is not None:
            require(record['finish_reason']=='eos'and record['parse_error']is None,'invalid parsed status')
            require(json.loads(record['raw_text'])==record['parsed'],'parsed content does not equal original JSON');valid+=1
        require(call['parsed']==(record['parsed']is not None),'VLM summary format status')
        inputs+=record['input_tokens'];outputs+=record['output_tokens']
    require(valid==summary['valid_json']and 50-valid==summary['invalid_json_or_length'],'VLM aggregate differs')
    require(summary['human_review']=='pending'and summary['semantic_truth_accuracy']is None,'VLM candidates promoted to truth')
    return {'actual_calls':50,'valid_schema_outputs':valid,'invalid_or_length':50-valid,'independent_rejection_reasons':dict(failures),'input_tokens':inputs,'output_tokens':outputs,'semantic_accuracy':None}


def audit_actual_edits(cpu,folder,predictions,edits):
    """Rebuild unedited inputs from source data, then verify exact edited arrays."""
    import pyarrow.parquet as pq
    data=pq.read_table(ROOT/'data/raw/aloha-coffee-v3/data/chunk-000/file-000.parquet',columns=['episode_index','frame_index','timestamp','observation.state']).to_pylist()
    episodes=pq.read_table(ROOT/'data/raw/aloha-coffee-v3/meta/episodes/chunk-000/file-000.parquet').to_pylist()
    tracking=local_output(cpu['outputs']['tracking']);labels=('cup','robot gripper','coffee capsule')
    parents=sorted({row['episode_id']for row in predictions});baselines={}
    def content_hash(bundle):
        digest=hashlib.sha256()
        for key in sorted(bundle):
            value=bundle[key];digest.update(key.encode()+b'\0')
            if isinstance(value,np.ndarray):digest.update(str(value.dtype).encode());digest.update(str(value.shape).encode());digest.update(value.tobytes())
            else:digest.update(json.dumps(value,sort_keys=True,allow_nan=False).encode())
        return digest.hexdigest()
    def predicted_labels(bundle):
        time_values,state=bundle['timestamps_s'],bundle['state'];result=[]
        if np.any(np.diff(time_values)>.030001):result.append('frame_drop')
        movement=np.sqrt(np.sum(np.diff(state,axis=0)**2,axis=1))
        if np.any(movement>.5):result.append('position_jump')
        static=movement<1e-8;boundaries=np.flatnonzero(np.diff(np.r_[False,static,False].astype(int)))
        if any(time_values[right]-time_values[left]>=2 for left,right in zip(boundaries[::2],boundaries[1::2])):result.append('long_idle')
        if bundle['task']!=bundle['expected_task']:result.append('text_mismatch')
        unknown=[]
        if bundle['masks']is None:unknown=['mask_drift']
        else:
            for a,b in zip(bundle['masks'],bundle['reverse_masks']):
                union=np.count_nonzero(a|b)
                if union and np.count_nonzero(a&b)/union<.3:result.append('mask_drift');break
        return sorted(result),unknown
    for eid in parents:
        original=sorted((r for r in data if r['episode_index']==eid),key=lambda r:r['frame_index'])
        require(len(original)==1100,'original edit source episode count')
        event=next(r for r in episodes if r['episode_index']==eid)
        base={'timestamps_s':np.asarray([r['timestamp']for r in original],dtype=float),'state':np.asarray([r['observation.state']for r in original],dtype=float),
            'task':event['tasks'][0],'expected_task':event['tasks'][0],'masks':None,'reverse_masks':None}
        for index,_ in enumerate(labels):
            paths=[tracking/f'episode-{eid:03d}'/f'{direction}-{index}-{i}.npy'for direction in ('forward','backward')for i in range(5)]
            if all(p.is_file()for p in paths):
                base['masks']=np.stack([np.load(p,allow_pickle=False)for p in paths[:5]])
                base['reverse_masks']=np.stack([np.load(p,allow_pickle=False)for p in paths[5:]])
                break
        baselines[eid]=base
    edits_by_case={r['case_id']:r for r in edits};verified=0
    for case in predictions:
        base=baselines[case['episode_id']];edited=edits_by_case.get(case['case_id'])
        if not edited:
            require(case['expected_edit_labels']==[]and case['bundle_sha256']==content_hash(base),'unedited input identity differs')
            bundle=base
        else:
            require(edited['input_sha256']==content_hash(base),'injection original bytes differ')
            location=folder/'injections'/case['case_id'].replace(':','-');text=read(location/'text.json')
            bundle={**text}
            for key in ('timestamps_s','state','masks','reverse_masks'):
                path=location/(key+'.npy');bundle[key]=np.load(path,allow_pickle=False)if path.exists()else None
            expected={key:value.copy()if isinstance(value,np.ndarray)else value for key,value in base.items()};kind=edited['type']
            if kind=='frame_drop':expected['timestamps_s']=np.delete(expected['timestamps_s'],550);expected['state']=np.delete(expected['state'],550,axis=0)
            elif kind=='position_jump':expected['state'][550,0]+=10
            elif kind=='long_idle':expected['state'][275:825]=expected['state'][275]
            elif kind=='text_mismatch':expected['task']='Fold a blue towel on the table.'
            elif kind=='mask_drift':
                old=expected['masks'][2].copy();expected['masks'][2]=False;expected['masks'][2,:,160:]=old[:,:-160]
            else:raise AssertionError('unknown edit type')
            for key,value in expected.items():
                if isinstance(value,np.ndarray):require(np.array_equal(bundle[key],value),'actual edited arrays differ from declared operation: '+kind+':'+key)
                else:require(bundle[key]==value,'actual text/modality edit differs')
            require(content_hash(bundle)==edited['output_sha256']==case['bundle_sha256'],'edited bundle hash differs')
            require(edited['expected_edit_labels']==[kind],'truth not independent operation label');verified+=1
        actual,unknown=predicted_labels(bundle)
        require(case['predicted']['labels']==actual and case['predicted']['not_evaluable']==unknown,'saved rule result differs from actual input arithmetic')
    return {'original_parents_reconstructed':len(parents),'actual_edit_array_operations_verified':verified,'rule_outputs_independently_recomputed':len(predictions)}


def audit_analysis(cpu,vlm,analysis):
    folder=local_output(analysis['outputs']['analysis']);summary=read(folder/'summary.json');rows=read(folder/'episodes.json')
    predictions=read(folder/'edit_predictions.json');edits=read(folder/'injection_manifest.json');types=('frame_drop','position_jump','mask_drift','long_idle','text_mismatch')
    lookup={r['case_id']:r for r in predictions};require(len(lookup)==len(predictions),'duplicate edit case')
    edit_integrity=audit_actual_edits(cpu,folder,predictions,edits)
    for edit in edits:
        require(edit['input_sha256']!=edit['output_sha256']and edit['expected_edit_labels']==[edit['type']],'edit truth not independently declared')
        require(lookup[edit['case_id']]['expected_edit_labels']==edit['expected_edit_labels'],'edit labels differ from manifest')
    metrics={}
    for kind in types:
        tp=fp=fn=tn=excluded=0
        for case in predictions:
            if kind in case['predicted']['not_evaluable']:excluded+=1;continue
            truth=kind in case['expected_edit_labels'];pred=kind in case['predicted']['labels']
            tp+=truth and pred;fp+=not truth and pred;fn+=truth and not pred;tn+=not truth and not pred
        metrics[kind]={'tp':tp,'fp':fp,'fn':fn,'tn':tn,'excluded':excluded,'precision':tp/(tp+fp)if tp+fp else None,'recall':tp/(tp+fn)if tp+fn else None}
    require(metrics==summary['edit_benchmark']['by_type'],'independent edit confusion differs')
    split=splits();test=[eid for eid,name in split.items()if name=='test'];require(summary['selected_injection_episode_ids']==test[:2],'20% test parent selection differs')
    perception=local_output(cpu['outputs']['perception']);feature={eid:np.load(perception/f'episode-{eid:03d}/dinov2.npy',allow_pickle=False).astype(float)for eid in range(50)}
    for eid in feature:feature[eid]/=np.linalg.norm(feature[eid],axis=1,keepdims=True)
    development=sorted(eid for eid,name in split.items()if name=='development');ref=np.concatenate([feature[eid]for eid in development]);groups=np.repeat(development,5);fit=[]
    for vector,group in zip(ref,groups):
        distance=np.clip(1-ref[groups!=group]@vector,0,2);fit.append(float(np.sort(distance)[:5].mean()))
    cutoff=float(np.quantile(fit,.95));near(summary['density_fit']['threshold'],cutoff,'development-only density threshold')
    require(summary['density_fit']['fit_frames']==150 and summary['density_fit']['fit_groups']==30,'density fit denominator')
    counts=0
    for row in rows:
        eid=row['episode_id'];require(row['split']==split[eid],'analysis split differs')
        if eid in development:expected=fit[development.index(eid)*5:development.index(eid)*5+5]
        else:expected=[float(np.sort(np.clip(1-ref@vector,0,2))[:5].mean())for vector in feature[eid]]
        for result,distance in zip(row['density'],expected,strict=True):
            near(result['knn_cosine_distance'],distance,'heldout density');require(result['low_density_candidate']==(distance>cutoff),'density decision differs');counts+=distance>cutoff
    require(counts==summary['totals']['low_density_frames'],'density aggregate')
    diversity=read(folder/'diversity.json');require(sum(cell['count']for cell in diversity['cells'])==250,'five-axis cell count')
    for axis,marginal in diversity['marginals'].items():
        require(sum(marginal.values())==250,'marginal count');require(sum(n for k,n in marginal.items()if 'unknown'in k)==diversity['unknown_counts'][axis],'unknown denominator')
    review=read(folder/'review.template.json');require(len(review)==250 and all(r['review_status']=='pending'and r['reviewer']is None for r in review),'human review falsely completed')
    require(summary['source_physical_fault_accuracy']is None and summary['coffee_metric_depth_or_pose_accuracy']is None and summary['original_data_deleted']==0,'unknown physical truth promoted')
    require(cpu['outputs']['samples']['artifacts_sha256']==vlm['sample_input']['artifacts_sha256'],'VLM/CPU RGB input identity differs')
    return {'edit_cases':len(predictions),'test_parents_edited':2,'test_parent_denominator':10,'edit_confusion':metrics,'edit_integrity':edit_integrity,'DINO_fit_groups':30,'low_density_frames':counts,
        'five_axis_rows':250,'human_reviews_completed':0,'source_physical_fault_accuracy':None}


def audit_signal(signal):
    """Independently derive channel quantiles and candidate indices from source."""
    import pyarrow.parquet as pq
    folder=local_output(signal['outputs']['signal']);summary=read(folder/'summary.json');fit=read(folder/'fit.json')
    source=pq.read_table(ROOT/'data/raw/aloha-coffee-v3/data/chunk-000/file-000.parquet',columns=['episode_index','timestamp','observation.state']).to_pylist()
    split=splits();groups={}
    for eid in range(50):
        rows=[r for r in source if r['episode_index']==eid]
        times=np.asarray([r['timestamp']for r in rows],dtype='<f8');state=np.asarray([r['observation.state']for r in rows],dtype='<f8')
        require(len(times)==1100 and state.shape==(1100,14),'signal source shape')
        groups[eid]=(times,state,np.abs(np.diff(state,axis=0)/np.diff(times)[:,None]))
    digest=hashlib.sha256();speeds=[]
    for eid in sorted(i for i in groups if split[i]=='development'):
        t,x,v=groups[eid];digest.update(str(eid).encode()+b'\0')
        for a in (t,x):digest.update(str(a.shape).encode()+b'\0'+a.tobytes())
        speeds.append(v)
    combined=np.concatenate(speeds);require(fit['fit_groups']==30 and fit['fit_intervals']==32970 and fit['fit_input_sha256']==digest.hexdigest(),'signal development fit provenance')
    protocol=signal['signal_protocol'];thresholds=[]
    for channel in range(14):
        positive=combined[:,channel][combined[:,channel]>1e-12]
        high=float(np.quantile(positive,protocol['speed_quantile']))if len(positive)else None
        low=high*protocol['hysteresis_low_ratio']if high is not None else None
        near(fit['channels'][channel]['high_native_per_s'],high,'signal high threshold');near(fit['channels'][channel]['low_native_per_s'],low,'signal low threshold')
        thresholds.append((high,low))
    counts={name:Counter(episodes=0,source_frames=0,candidates=0,boundaries=0,segments=0)for name in ('development','validation','test')};kinds=Counter()
    for eid,(t,x,v)in groups.items():
        row=read(folder/f'episode-{eid:03d}.json');actual=[]
        for channel,(high,low)in enumerate(thresholds):
            if high is None:continue
            values=v[:,channel]
            if channel in (6,13):
                active=False
                for index,value in enumerate(values):
                    if active and value<=low:actual.append((index,channel,'gripper_change_offset'));active=False
                    elif not active and value>=high:
                        actual.append((index,channel,'gripper_change_left_censored'if index==0 else'gripper_change_onset'));active=True
                if active:actual.append((1099,channel,'gripper_change_right_censored'))
            else:
                a,b,c=values[:-2],values[1:-1],values[2:]
                maxima=np.flatnonzero((b>a)&(b>=c)&(b>=high))+2
                minima=np.flatnonzero((b<a)&(b<=c)&(b<=low)&(np.maximum(a,c)>=high))+2
                actual.extend((int(i),channel,'joint_speed_local_maximum')for i in maxima)
                actual.extend((int(i),channel,'joint_speed_local_minimum')for i in minima)
        actual.sort();saved=[(c['frame_index'],c['channel'],c['kind'])for c in row['candidates']]
        require(saved==actual,'actual gripper/extremum candidate indices differ')
        for candidate in row['candidates']:
            near(candidate['timestamp_s'],float(t[candidate['frame_index']]),'boundary timestamp')
            require(candidate['physical_state']=='unknown','physical gripper state invented')
        kept=[0];membership=[[]]
        for i,(index,channel,kind)in enumerate(actual):
            if index==1099:continue
            if t[index]-t[kept[-1]]>=protocol['minimum_boundary_separation_s']:kept.append(index);membership.append([])
            membership[-1].append(i)
        kept.append(1099);membership.append([i for i,c in enumerate(actual)if c[0]==1099])
        require([b['frame_index']for b in row['boundaries']]==kept and[b['candidate_indices']for b in row['boundaries']]==membership,'boundary merge provenance differs')
        require([(s['start_frame'],s['end_frame'])for s in row['segments']]==list(zip(kept,kept[1:])),'segments do not partition original episode')
        require(all(s['atomic_action_label']=='unknown'and s['decision']=='retain_pending_review'for s in row['segments']),'automatic boundaries promoted to semantic labels')
        counts[split[eid]].update(episodes=1,source_frames=1100,candidates=len(actual),boundaries=len(kept),segments=len(kept)-1);kinds.update(c[2]for c in actual)
    require({k:dict(v)for k,v in counts.items()}==summary['by_split']and dict(kinds)==summary['candidate_kinds'],'signal aggregate differs')
    require(summary['atomic_action_boundary_accuracy']is None and summary['physical_open_closed_calibration']is None and summary['original_data_deleted']==0,'signal unknown truth falsely completed')
    return {'episodes':50,'source_frames':55000,'fit_groups':30,'fit_velocity_intervals':32970,'by_split':summary['by_split'],'candidate_kinds':summary['candidate_kinds'],'atomic_action_accuracy':None}


def audit_clone_wrappers(runs):
    results=[]
    wrappers=[(p,read(p))for p in (ROOT/'reports/runs').glob('completion-clean-*/run.json')]
    for key,run in runs.items():
        matching=[(p,w)for p,w in wrappers if w.get('formal_run')==run['run_id']]
        require(len(matching)==1,'formal run lacks unique clone receipt')
        path,wrapper=matching[0]
        require(wrapper['status']=='completed'and wrapper['exit_code']==0 and wrapper['code_commit']==run['code_commit'],'clone wrapper status/identity mismatch')
        require(wrapper['fresh_code_checkout']and wrapper['clean_before_formal_run']and wrapper['source_unchanged_after_run'],'clone source-state claim differs')
        require(not wrapper['fresh_environment']and not wrapper['fresh_data_download']and not wrapper['fresh_model_download'],'cache/environment policy differs from delivery description')
        require(sha(path.parent/'verify_completion_clone.executed.py')==wrapper['orchestrator_sha256'],'executed clone wrapper SHA differs')
        require(hashlib.sha256(git_blob(run['code_commit'],'scripts/verify_completion_clone.py')).hexdigest()==wrapper['orchestrator_sha256'],'clone orchestrator differs from stated code A')
        require((path.parent/'before_formal_git_status.txt').read_bytes()==b'','clone pre-run Git status was not empty')
        for step in wrapper['steps']:
            require(step['exit_code']==0 and step['process_ownership']['cleanup_success']and not step['process_ownership']['timed_out'],'clone wrapper step failed')
            for stream in ('stdout','stderr'):require(sha(path.parent/(step['name']+'.'+stream+'.txt'))==step[stream+'_sha256'],'wrapper raw stream hash differs')
        clone=Path(wrapper['clone_path']);require(clone.is_relative_to(ROOT/'artifacts'),'retained clone escaped local artifacts')
        require(subprocess.check_output(['git','rev-parse','HEAD'],cwd=clone,text=True).strip()==run['code_commit'],'retained clone HEAD differs')
        formal=clone/'reports/runs'/run['run_id'];copied=ROOT/'reports/runs'/run['run_id']
        require(inventory(formal)==inventory(copied),'formal report copy no longer byte-identical')
        for name,output in run['outputs'].items():
            require(inventory(clone/output['path'])==output['artifacts_sha256'],'retained clone output differs from recorded original')
            require(wrapper['output_copies'][name]['all_bytes_identical']and wrapper['output_copies'][name]['files']==len(output['artifacts_sha256']),'copy-count receipt differs')
        if key=='vlm':
            snapshot=path.parent/'cpu-parent-run.snapshot.json';receipt=read(path.parent/'sample-input.json')
            require(sha(snapshot)==receipt['parent_run_snapshot_sha256']and receipt['scope']=='completed_prepare_only','prepared-only mutable parent snapshot changed')
            require(read(snapshot)['status']==receipt['parent_status_at_snapshot'],'parent snapshot status misrepresented')
            require(sha(path.parent/'sample-input.json')==run['sample_input']['receipt_sha256'],'consumed sample receipt SHA differs')
        results.append({'phase':key,'wrapper':path.relative_to(ROOT).as_posix(),'wrapper_sha256':sha(path),'steps':len(wrapper['steps']),'fresh_code':True,'fresh_environment':False,'cache_reused':True,'retained_report_and_outputs_identical':True})
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--cpu-run',type=Path,required=True);parser.add_argument('--vlm-run',type=Path);parser.add_argument('--analysis-run',type=Path);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--signal-run',type=Path)
    args=parser.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    record={'started_at':datetime.now(timezone.utc).isoformat(),'script_sha256':sha(__file__),'command':[sys.executable,*sys.argv],
        'method':'independent saved-artifact arithmetic; no project implementations imported or models run','checks':[],
        'environment':{'python':sys.version,'numpy':np.__version__,'pillow':importlib.metadata.version('Pillow'),'av':importlib.metadata.version('av')}}
    (out/'audit.executed.py').write_bytes(Path(__file__).read_bytes());started=time.monotonic();values={}
    def check(name,function):
        try:details=function();record['checks'].append({'name':name,'passed':True,'details':details});print(json.dumps({'check':name,'passed':True}),flush=True)
        except Exception as error:record['checks'].append({'name':name,'passed':False,'error':{'type':type(error).__name__,'message':str(error)}});print(json.dumps({'check':name,'passed':False,'error_type':type(error).__name__}),flush=True)
        (out/'result.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    def run_identity(key,path):
        value,details=audit_run(path);values[key]=value;return details
    check('cpu_run_identity',lambda:run_identity('cpu',args.cpu_run))
    if 'cpu'in values:
        cpu=values['cpu']
        if cpu['phase']=='cpu_resume':check('failed_parent_and_inherited_stage_provenance',lambda:audit_cpu_recovery(cpu))
        check('official_cpu_asset_hashes',lambda:audit_assets(cpu['code_commit'],('coffee','tudl','grounding','dinov2')))
        check('legacy_model_asset_hashes',lambda:audit_legacy_models(cpu));check('actual_source_decode_and_groups',lambda:audit_samples(cpu));check('tracking_and_real_arrays',lambda:audit_tracking(cpu));check('conditional_BOP_depth_mask_pose',lambda:audit_geometry(cpu))
    if args.vlm_run:
        check('vlm_run_identity',lambda:run_identity('vlm',args.vlm_run))
        if 'vlm'in values:
            check('official_VLM_asset_hashes',lambda:audit_assets(values['vlm']['code_commit'],('qwen_vl',)));check('raw_VLM_tokens_and_format',lambda:audit_vlm(values['vlm'],values['cpu']))
    if args.analysis_run:
        check('analysis_run_identity',lambda:run_identity('analysis',args.analysis_run))
        if all(k in values for k in ('cpu','vlm','analysis')):check('edit_truth_density_and_pending_review',lambda:audit_analysis(values['cpu'],values['vlm'],values['analysis']))
        else:check('analysis_dependencies',lambda:require(False,'completed CPU and VLM identities required'))
    if args.signal_run:
        check('signal_run_identity',lambda:run_identity('signal',args.signal_run))
        if 'signal'in values:check('actual_native_signal_boundaries',lambda:audit_signal(values['signal']))
    if values:check('fresh_code_clone_wrapper_streams_and_copies',lambda:audit_clone_wrappers(values))
    record.update(finished_at=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-started,
        status='completed'if all(c['passed']for c in record['checks'])else'failed',exit_code=0 if all(c['passed']for c in record['checks'])else 1)
    (out/'result.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps({'status':record['status'],'checks':len(record['checks']),'passed':sum(c['passed']for c in record['checks'])}),flush=True);return record['exit_code']


if __name__=='__main__':raise SystemExit(main())
