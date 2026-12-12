"""Aggregate actual frozen visual candidates, edit tests and five-axis coverage."""
from __future__ import annotations
import argparse
import html
import json
from pathlib import Path
import sys
import textwrap
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from embodied_data.completion_io import local_directory,read_frames,write_json,verify,seal
from embodied_data.completion_assets import sha256,verify_resource
from embodied_data.coffee_source import load_coffee_tables,episode_splits
from embodied_data.trajectory_quality import FeatureDensity,kinematics,idle_candidates,trajectory_entropy
from embodied_data.semantic_quality import signal_consistency,value_priority,diversity_matrix
from embodied_data.completion_benchmark import TYPES,selected_test_episodes,inject,detect,confusion,bundle_hash

LABELS=('cup','robot gripper','coffee capsule')
def load_mask(directory,direction,label,index):
    path=directory/f'{direction}-{LABELS.index(label)}-{index}.npy'
    if not path.exists():return None
    value=np.load(path,allow_pickle=False)
    if value.dtype!=np.bool_ or value.shape!=(480,640):raise ValueError('mask artifact contract')
    return value
def make_panel(rgb,masks,relative,caption,path):
    from PIL import Image,ImageDraw
    h,w=rgb.shape[:2];overlay=rgb.copy()
    for i,mask in enumerate(masks):
        if mask is not None:overlay[mask]=(.6*overlay[mask]+.4*np.array(((255,60,60),(60,255,60),(60,60,255))[i])).astype(np.uint8)
    low,high=float(relative.min()),float(relative.max());scaled=(relative-low)/(high-low)if high>low else np.zeros_like(relative)
    depth=(np.stack((scaled,1-np.abs(2*scaled-1),1-scaled),axis=-1)*255).astype(np.uint8)
    canvas=Image.new('RGB',(w*2,h*2+60),'white')
    canvas.paste(Image.fromarray(rgb),(0,30));canvas.paste(Image.fromarray(overlay),(w,30));canvas.paste(Image.fromarray(depth),(0,h+60))
    draw=ImageDraw.Draw(canvas);draw.text((5,5),'Real coffee RGB | automatically prompted SAM candidates; human review pending',fill='black')
    draw.text((5,h+35),'Relative depth (NOT meters) | semantic/review candidates; 3D unavailable without K/scale',fill='black')
    for i,line in enumerate(textwrap.wrap(caption,width=75)[:28]):draw.text((w+8,h+68+i*15),line,fill='black')
    canvas.save(path)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('samples-dir','perception-dir','tracking-dir','output'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--vlm-dir',type=Path)
    args=parser.parse_args();out=local_directory(args.output,create=True)
    samples_dir,perception,tracking=map(local_directory,(args.samples_dir,args.perception_dir,args.tracking_dir))
    vlm=local_directory(args.vlm_dir)if args.vlm_dir else None
    before={name:verify(path)for name,path in (('perception',perception),('tracking',tracking))}
    if vlm:before['vlm']=verify(vlm)
    source_before=verify_resource('coffee');groups=load_coffee_tables();splits=episode_splits()
    feature_by_episode={}
    for eid in range(50):
        values=np.load(perception/f'episode-{eid:03d}/dinov2.npy',allow_pickle=False)
        if values.shape!=(5,384)or values.dtype!=np.float32 or not np.isfinite(values).all():raise ValueError('DINO features missing or malformed')
        feature_by_episode[eid]=values
    development=sorted(eid for eid,split in splits.items()if split=='development')
    fit=FeatureDensity(np.concatenate([feature_by_episode[eid]for eid in development]),[eid for eid in development for _ in range(5)],split='development',k=5,quantile=.95)
    fit_lookup={eid:fit.fit_distances[i*5:(i+1)*5]for i,eid in enumerate(development)}
    rows=[];diversity=[];review=[];cases=[];injection_records=[];excluded_injections=[];totals={'masks':0,'bidirectional_comparable':0,'bidirectional_low':0,'propagation_only_comparable':0,'propagation_only_low':0,'redetection_low_iou':0,'redetection_missing':0,'low_density_frames':0,'semantic_valid_episodes':0,'semantic_conflicts':0}
    panel_dir=out/'panels';panel_dir.mkdir()
    for eid,group in enumerate(groups):
        samples,frames=read_frames(samples_dir,eid);pdir=perception/f'episode-{eid:03d}';tdir=tracking/f'episode-{eid:03d}'
        pdata=json.loads((pdir/'perception.json').read_text());tdata=json.loads((tdir/'tracking.json').read_text())
        if pdata['samples']!=samples or tdata['samples']!=samples:raise ValueError('cross-stage source mismatch')
        semantic_record=json.loads((vlm/f'episode-{eid:03d}.json').read_text())if vlm else None
        semantics=semantic_record['parsed']if semantic_record else None
        if semantic_record and semantic_record['input_rgb_sha256']!=[s['rgb_sha256']for s in samples]:raise ValueError('VLM image binding mismatch')
        totals['semantic_valid_episodes']+=semantics is not None
        consistency=signal_consistency(semantics,group['state'],[s['frame_id']for s in samples])if semantics else []
        totals['semantic_conflicts']+=sum(c['status']=='candidate_conflict'for c in consistency)
        motion=kinematics(group['timestamps_s'],group['state'],unit='unknown')
        motion_summary={name:{key:value for key,value in motion[name].items()if key not in ('values','timestamps_s')}for name in ('velocity','acceleration','jerk')}
        idle=idle_candidates(group['timestamps_s'],group['state'],unit='unknown',step_norm_threshold=.01,minimum_duration_s=2.)
        entropy=trajectory_entropy(group['state'][:,:2])
        density=fit.score(feature_by_episode[eid])
        if eid in fit_lookup:
            density=[{'knn_cosine_distance':score,'low_density_candidate':score>fit.cutoff,'decision':'retain_pending_review'}for score in fit_lookup[eid]]
        recovery=bool(semantics and any(s['action']=='recover'for s in semantics['segments']))
        novelty=float(np.mean([np.mean(np.asarray(fit.fit_distances)<=r['knn_cosine_distance'])for r in density]))
        priority=value_priority(novelty,entropy['entropy_bits'],recovery_candidate=recovery)
        totals['masks']+=tdata['saved_masks'];totals['bidirectional_comparable']+=sum(c['status']=='comparable'for c in tdata['bidirectional_comparisons']);totals['bidirectional_low']+=sum(c['low_consistency_candidate']is True for c in tdata['bidirectional_comparisons']);totals['low_density_frames']+=sum(x['low_density_candidate']for x in density)
        totals['propagation_only_comparable']+=sum(c['status']=='comparable'and c['comparison_kind']=='propagation_only'for c in tdata['bidirectional_comparisons'])
        totals['propagation_only_low']+=sum(c['low_consistency_candidate']is True and c['comparison_kind']=='propagation_only'for c in tdata['bidirectional_comparisons'])
        totals['redetection_low_iou']+=sum(c['redetection_low_iou_candidate']is True for c in tdata['prompt_events'])
        totals['redetection_missing']+=sum(c['redetection_missing_candidate']for c in tdata['prompt_events'])
        for index,frame in enumerate(frames):
            masks=[load_mask(tdir,'forward',label,index)for label in LABELS]
            relative=np.load(pdir/f'frame-{index}.relative.npy',allow_pickle=False)
            if relative.shape!=(480,640)or not np.isfinite(relative).all():raise ValueError('relative map contract')
            stage='unknown';material='unknown';occlusion='unknown'
            if semantics:
                for segment in semantics['segments']:
                    if segment['start_frame']<=index<=segment['end_frame']:stage=segment['action'];break
                occlusion=semantics['scene']['occlusion']
                cup=next((obj for obj in semantics['objects']if 'cup'in obj['name'].lower()),None)
                if cup:material=cup['material']
            cup_mask=masks[0];position='unknown'
            if cup_mask is not None and cup_mask.any():
                center=float(np.nonzero(cup_mask)[1].mean())/640;position='left'if center<1/3 else'center'if center<2/3 else'right'
            mean=float(frame.mean());lighting='dim_pixel_proxy'if mean<85 else'bright_pixel_proxy'if mean>170 else'mid_pixel_proxy'
            diversity.append({'phase':stage,'object_material':'cup:'+material,'position':position,'occlusion':occlusion,'lighting':lighting})
            caption=f"episode={eid}, original frame={samples[index]['frame_id']}, PTS={samples[index]['video_pts_s']:.6f}s. Phase candidate={stage}. Material candidate={material}; occlusion candidate={occlusion}. DINO distance={density[index]['knn_cosine_distance']:.6f}. No K, metric depth or physical 6D. VLM schema={'valid'if semantics else'pending or failed'}. "
            if semantics:caption+='Observed-task candidate: '+semantics['scene']['task']
            make_panel(frame,masks,relative,caption,panel_dir/f'episode-{eid:03d}-sample-{index}.png')
            review.append({'episode_id':eid,'sample_index':index,'split':splits[eid],'rgb_sha256':samples[index]['rgb_sha256'],'candidate_masks':{label:sha256(tdir/f'forward-{i}-{index}.npy')if masks[i]is not None else None for i,label in enumerate(LABELS)},'review_status':'pending','reviewer':None,'reviewed_at':None,'rationale':None,'independent_ground_truth':None})
        rows.append({'episode_id':eid,'split':splits[eid],'kinematics_native_units':motion_summary,'physical_translation':False,'idle_candidates':idle,'entropy_of_first_two_native_state_channels':entropy,'density':density,'priority':priority,'recovery_candidate_available':semantics is not None,'signal_consistency':consistency})
        if eid in selected_test_episodes():
            label=next((label for label in LABELS if all(load_mask(tdir,direction,label,i)is not None for direction in ('forward','backward')for i in range(5))),None)
            base={'timestamps_s':group['timestamps_s'].copy(),'state':group['state'].copy(),'task':group['task'],'expected_task':group['task'],
                  'masks':np.stack([load_mask(tdir,'forward',label,i)for i in range(5)])if label else None,
                  'reverse_masks':np.stack([load_mask(tdir,'backward',label,i)for i in range(5)])if label else None}
            cases.append({'case_id':f'{eid}:unedited','episode_id':eid,'split':'test','expected_edit_labels':[],'predicted':detect(base),'bundle_sha256':bundle_hash(base)})
            for kind in TYPES:
                try:changed,record=inject(base,kind)
                except ValueError as error:
                    if kind!='mask_drift':raise
                    excluded_injections.append({'episode_id':eid,'type':kind,'reason':str(error)});continue
                case={'case_id':f'{eid}:{kind}','episode_id':eid,'split':'test','expected_edit_labels':record['expected_edit_labels'],'predicted':detect(changed),'bundle_sha256':bundle_hash(changed)}
                cases.append(case);injection_records.append({**record,'case_id':case['case_id'],'episode_id':eid,'split':'test'})
                folder=out/'injections'/case['case_id'].replace(':','-');folder.mkdir(parents=True)
                for key,value in changed.items():
                    if isinstance(value,np.ndarray):np.save(folder/(key+'.npy'),value,allow_pickle=False)
                write_json(folder/'text.json',{'task':changed['task'],'expected_task':changed['expected_task']})
    matrix=diversity_matrix(diversity);benchmark=confusion(cases)
    write_json(out/'episodes.json',rows);write_json(out/'diversity.json',matrix);write_json(out/'review.template.json',review)
    write_json(out/'injection_manifest.json',injection_records);write_json(out/'edit_predictions.json',cases)
    summary={'status':'completed','episodes':50,'source_frames':55000,'sampled_frames':250,'source_type':'real_robot','split_counts':{name:list(splits.values()).count(name)for name in ('development','validation','test')},
             'totals':totals,'density_fit':fit.metadata,'diversity':matrix,'edit_benchmark':benchmark,'selected_injection_episode_ids':selected_test_episodes(),'excluded_injections':excluded_injections,
             'vlm_stage':'completed'if vlm else'not_run','human_reviews_completed':0,'human_review':'pending','source_physical_fault_accuracy':None,'source_mask_accuracy':None,'coffee_metric_depth_or_pose_accuracy':None,
             'contact_and_floating_grasp':{'status':'not_evaluable','reason':'coffee lacks metric calibration and independent contact truth'},
             'units':'native state units unknown; derivatives descriptive, not XYZ m/s','original_data_deleted':0}
    write_json(out/'summary.json',summary)
    gallery='\n'.join(f'<figure><img loading="lazy" width="100%" src="panels/{path.name}"><figcaption>{html.escape(path.stem)}</figcaption></figure>'for path in sorted(panel_dir.glob('*.png')))
    (out/'report.html').write_text('<!doctype html><meta charset="utf-8"><title>Actual coffee candidate review</title><h1>Real source, sparse model candidates, human review pending</h1><pre>'+html.escape(json.dumps(summary,indent=2))+'</pre>'+gallery,encoding='utf-8')
    if verify(perception)!=before['perception']or verify(tracking)!=before['tracking']or vlm and verify(vlm)!=before['vlm']or verify_resource('coffee')!=source_before:raise RuntimeError('analysis inputs changed')
    seal(out);print(json.dumps({'status':'completed','episodes':50,'sampled_frames':250,'totals':totals,'injection_cases':len(cases),'human_review':'pending'}),flush=True);return 0
if __name__=='__main__':raise SystemExit(main())
