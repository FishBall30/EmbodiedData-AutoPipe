"""Actual real-coffee perception or bidirectional re-prompted SAM tracking."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from embodied_data.completion_assets import sha256,verify_resource
from embodied_data.completion_io import write_json,local_directory,read_frames,seal,verify
from embodied_data.vision_backends import GroundingDetector,DinoEncoder,BoxSam2Tracker,CompletionDepthEstimator,CPU_THREADS
from embodied_data.interview_algorithms import box_iou

LABELS=('cup','robot gripper','coffee capsule')
def mask_box(mask):
    row,column=np.nonzero(mask)
    return [float(column.min()),float(row.min()),float(column.max()+1),float(row.max()+1)]if len(row)else None
def best(detections,label):
    values=[d for d in detections if d['label']==label]
    return max(values,key=lambda x:x['score'])if values else None

def track_direction(tracker,frames,detections,labels,reverse=False):
    order=[4,3,2,1,0]if reverse else list(range(5))
    masks={label:{}for label in labels};events=[];last_boxes={}
    # A final one-frame anchor admits an object first detected at the endpoint.
    # Anchor comparisons are reported separately from truly propagated frames.
    for start in (0,2,4):
        indices=order[start:start+3]
        boxes=[];active=[]
        for label in labels:
            candidate=best(detections[str(indices[0])],label)
            previous=masks[label].get(indices[0])
            fallback=mask_box(previous)if previous is not None else None
            box=candidate['box_xyxy']if candidate else fallback or last_boxes.get(label)
            events.append({'direction':'backward'if reverse else'forward','sample_index':indices[0],'label':label,
                           'prompt_source':'redetected_box'if candidate else'tracked_mask_bbox'if fallback else'previous_prompt_box'if box else'missing',
                           'newly_initialized':candidate is not None and label not in last_boxes,
                           'redetection_missing_candidate':candidate is None and label in last_boxes,
                           'redetection_vs_previous_iou':box_iou(candidate['box_xyxy'],fallback)if candidate and fallback else None})
            if box is not None:boxes.append(box);active.append(label);last_boxes[label]=box
        if not boxes:continue
        predicted=tracker.track_boxes([frames[i]for i in indices],boxes)
        for item in predicted:
            index=indices[item['sample_index']]
            for label,obj in zip(active,item['objects'],strict=True):masks[label][index]=obj['mask']
    return masks,events

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=('perception','tracking'),required=True)
    parser.add_argument('--samples-dir',type=Path,required=True);parser.add_argument('--perception-dir',type=Path)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--episodes',type=int,nargs='+')
    args=parser.parse_args()
    episodes=list(range(50))if args.episodes is None else args.episodes
    if len(set(episodes))!=len(episodes)or any(not 0<=i<50 for i in episodes):parser.error('unique episode IDs 0..49 required')
    output=local_directory(args.output,create=True);samples_dir=local_directory(args.samples_dir)
    config_path=ROOT/'configs/completion.json';config=json.loads(config_path.read_text());config_hash=sha256(config_path)
    if config['cpu_threads']!=CPU_THREADS:raise ValueError('CPU thread protocol differs from backend')
    source_before=verify_resource('coffee');sample_hash=sha256(samples_dir/'samples.json')
    summaries=[]
    if args.stage=='perception':
        detector,encoder,depth=GroundingDetector(),DinoEncoder(),CompletionDepthEstimator()
        for eid in episodes:
            samples,frames=read_frames(samples_dir,eid);folder=output/f'episode-{eid:03d}';folder.mkdir()
            detections={str(i):detector.detect(frames[i],text=config['grounding_text'],threshold=config['grounding_box_threshold'],text_threshold=config['grounding_text_threshold'],nms_threshold=config['grounding_nms_iou'])for i in config['grounding_sample_indices']}
            np.save(folder/'dinov2.npy',encoder.encode(frames),allow_pickle=False)
            for i,frame in enumerate(frames):np.save(folder/f'frame-{i}.relative.npy',depth.infer(frame),allow_pickle=False)
            write_json(folder/'perception.json',{'episode_id':eid,'split':samples[0]['split'],'samples':samples,'detections':detections,'independent_labels':False})
            seal(folder)
            summaries.append({'episode_id':eid,'frames':len(frames),'detections':sum(len(x)for x in detections.values())})
            print(json.dumps({'stage':'perception','completed_episodes':len(summaries),'episode_id':eid}),flush=True)
        for model in (detector,encoder,depth):model.verify_unchanged()
        models={'grounding':detector.metadata(),'dinov2':encoder.metadata(),'depth':depth.metadata()}
    else:
        if args.perception_dir is None:parser.error('tracking requires perception-dir')
        perception=local_directory(args.perception_dir)
        tracker=BoxSam2Tracker(ROOT/'checkpoints/sam2-tiny')
        for eid in episodes:
            samples,frames=read_frames(samples_dir,eid);source=perception/f'episode-{eid:03d}';input_identity=verify(source)
            data=json.loads((source/'perception.json').read_text())
            if data['episode_id']!=eid or data['samples']!=samples:raise ValueError('perception/sample identity differs')
            detections=data['detections'];folder=output/f'episode-{eid:03d}';folder.mkdir()
            forward_labels=[label for label in LABELS if any(best(detections[str(i)],label)for i in (0,2,4))]
            backward_labels=list(forward_labels)
            forward,events=track_direction(tracker,frames,detections,forward_labels)
            backward,back_events=track_direction(tracker,frames,detections,backward_labels,reverse=True)
            for event in events+back_events:
                value=event['redetection_vs_previous_iou']
                event['redetection_low_iou_candidate']=value<config['redetection_iou_warning']if value is not None else None
            counts=0;comparisons=[]
            for direction,predictions in (('forward',forward),('backward',backward)):
                for label,sequence in predictions.items():
                    for index,mask in sequence.items():
                        np.save(folder/f'{direction}-{LABELS.index(label)}-{index}.npy',mask,allow_pickle=False);counts+=1
            for label in LABELS:
                for index in range(5):
                    a,b=forward.get(label,{}).get(index),backward.get(label,{}).get(index)
                    union=int((a|b).sum())if a is not None and b is not None else 0
                    value=int((a&b).sum())/union if union else None
                    comparisons.append({'label':label,'sample_index':index,'iou':value,'status':'comparable'if value is not None else'not_evaluable',
                                        'comparison_kind':'prompt_anchor'if index in (0,2,4)else'propagation_only',
                                        'low_consistency_candidate':value<config['tracking_bidirectional_iou_warning']if value is not None else None})
            record={'episode_id':eid,'split':samples[0]['split'],'samples':samples,'forward_labels':forward_labels,'backward_labels':backward_labels,
                    'prompt_events':events+back_events,'bidirectional_comparisons':comparisons,'saved_masks':counts,
                    'association':'per-class highest detector score, at most one per class; semantic instance identity is unverified',
                    'human_review':'pending','source_mask_accuracy':None,'perception_input':input_identity}
            write_json(folder/'tracking.json',record);seal(folder)
            if verify(source)!=input_identity:raise ValueError('perception changed during tracking')
            summaries.append({'episode_id':eid,'frames':5,'masks':counts,'comparable':sum(x['status']=='comparable'for x in comparisons),'low_consistency':sum(x['low_consistency_candidate']is True for x in comparisons),
                              'propagation_only_comparable':sum(x['status']=='comparable'and x['comparison_kind']=='propagation_only'for x in comparisons),
                              'propagation_only_low':sum(x['low_consistency_candidate']is True and x['comparison_kind']=='propagation_only'for x in comparisons),
                              'redetection_low_iou':sum(x['redetection_low_iou_candidate']is True for x in events+back_events)})
            print(json.dumps({'stage':'tracking','completed_episodes':len(summaries),'episode_id':eid}),flush=True)
        tracker.verify_unchanged();models={'sam':tracker.metadata()}
    if verify_resource('coffee')!=source_before or sha256(config_path)!=config_hash or sha256(samples_dir/'samples.json')!=sample_hash:raise RuntimeError('pipeline input changed')
    summary={'status':'completed','stage':args.stage,'source':source_before,'source_type':'real_robot','episodes':len(episodes),'sampled_frames':len(episodes)*5,
             'episode_ids':episodes,'config_sha256':config_hash,'samples_manifest_sha256':sample_hash,'models':models,'counts':summaries,
             'source_mask_accuracy':None,'human_review':'pending','metric_depth':None,'scope':'five sparse keyframes per episode, not original 50 FPS full video'}
    write_json(output/'summary.json',summary);seal(output)
    print(json.dumps({'status':'completed','stage':args.stage,'episodes':len(episodes),'frames':len(episodes)*5}),flush=True)
    return 0
if __name__=='__main__':raise SystemExit(main())
