"""Actual heldout BOP RGBD/pose, Depth Anything calibration and GT-box SAM evaluation."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from embodied_data.bop_source import BopReader,fit_inverse_depth,apply_inverse_depth
from embodied_data.vision_backends import BoxSam2Tracker,CompletionDepthEstimator,CPU_THREADS
from embodied_data.geometry import backproject,depth_metrics,project
from embodied_data.pose import icp,oriented_box,pose_error

def serial(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    raise TypeError(type(value).__name__)
def write(path,value):path.write_text(json.dumps(value,indent=2,allow_nan=False,default=serial)+'\n',encoding='utf-8',newline='\n')
def color(values):
    valid=np.isfinite(values)&(values>0)
    scaled=np.zeros(values.shape,dtype=float)
    if valid.any():
        lo,hi=np.quantile(values[valid],[.02,.98])
        if hi>lo:scaled=np.clip((values-lo)/(hi-lo),0,1)
    result=np.stack((scaled,1-np.abs(2*scaled-1),1-scaled),axis=-1)
    result[~valid]=0
    return (result*255).astype(np.uint8)
def panel(frame,sam,metric,box,output):
    from PIL import Image,ImageDraw
    rgb=frame['rgb'];h,w=rgb.shape[:2]
    overlay=rgb.copy()
    if sam is not None:overlay[sam]=(.55*overlay[sam]+.45*np.array([255,70,50])).astype(np.uint8)
    geometry=Image.fromarray(rgb.copy());draw=ImageDraw.Draw(geometry)
    if box is not None:
        center=np.asarray(box['center_m']);axes=np.asarray(box['axes']);extent=np.asarray(box['extent_m'])
        corners=np.array([center+axes@(np.array([x,y,z])*extent/2)for x in (-1,1)for y in (-1,1)for z in (-1,1)])
        if np.all(corners[:,2]>0):
            uv=project(corners,frame['calibration'],unit='m')['pixels_uv']
            for i in range(8):
                for bit in (1,2,4):
                    j=i^bit
                    if i<j:draw.line([tuple(uv[i]),tuple(uv[j])],fill=(255,220,0),width=2)
        ax=np.vstack([center,*[center+axes[:,i]*.05 for i in range(3)]])
        if np.all(ax[:,2]>0):
            uv=project(ax,frame['calibration'],unit='m')['pixels_uv']
            for i,c in enumerate(((255,0,0),(0,255,0),(0,100,255)),1):draw.line([tuple(uv[0]),tuple(uv[i])],fill=c,width=3)
    canvas=Image.new('RGB',(w*2,h*2+60),'white')
    for i,picture in enumerate((Image.fromarray(rgb),Image.fromarray(overlay),Image.fromarray(color(metric)),geometry)):
        canvas.paste(picture,((i%2)*w,30+(i//2)*(h+30)))
    painter=ImageDraw.Draw(canvas)
    painter.text((5,5),'BOP real RGB | GT-box prompted SAM candidate; human review pending',fill='black')
    painter.text((5,h+35),'Calibrated model depth (m, display scale) | sensor/oracle-mask PCA box; not semantic pose',fill='black')
    canvas.save(output)

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();output=args.output.resolve()
    if not output.is_relative_to((ROOT/'data/processed').resolve()):parser.error('real-source output must be ignored data/processed')
    output.mkdir(parents=True,exist_ok=False)
    protocol=json.loads((ROOT/'configs/completion.json').read_text())
    if protocol['cpu_threads']!=CPU_THREADS:raise ValueError('CPU thread protocol differs from backend')
    config=protocol['geometry']
    estimator=CompletionDepthEstimator();tracker=BoxSam2Tracker(ROOT/'checkpoints/sam2-tiny')
    records=[];pose_records=[];depth_totals={'count':0,'target_count':0,'absolute':0.,'squared':0.,'relative':0.};mask_totals={'tp':0,'fp':0,'fn':0,'tn':0,'instances':0}
    calibration_records=[]
    with BopReader()as reader:
        selection=reader.selection(6);write(output/'selection.json',selection)
        for scene in reader.scenes:
            entries=[entry for entry in selection if entry['scene']==scene]
            frames=[reader.load(entry,allow_invalid_pose=True)for entry in entries]
            relatives=[estimator.infer(frame['rgb'])for frame in frames]
            fit=fit_inverse_depth(relatives[:2],[f['metric_depth_m']for f in frames[:2]],split='calibration',pixel_stride=20)
            fit.update(scene=scene,calibration_image_ids=[f['image_id']for f in frames[:2]],heldout_image_ids=[f['image_id']for f in frames[2:]])
            calibration_records.append(fit)
            previous={}
            for frame,relative in zip(frames,relatives,strict=True):
                stem=f"scene-{Path(scene).name}-image-{frame['image_id']:06d}"
                predicted,coverage=apply_inverse_depth(relative,fit)
                np.save(output/(stem+'.relative.npy'),relative,allow_pickle=False)
                np.save(output/(stem+'.calibrated.npy'),predicted,allow_pickle=False)
                metric={'kind':'metric_depth','unit':'m','values':frame['metric_depth_m'],'provenance':{'independent':True,'method':'independent_sensor','identifier':'BOP-TUDL:'+scene+':'+str(frame['image_id'])}}
                measured=depth_metrics({'kind':'metric_depth','unit':'m','values':predicted},metric)
                if frame['split']=='heldout':
                    valid=(predicted>0)&(frame['metric_depth_m']>0)
                    error=np.abs(predicted[valid]-frame['metric_depth_m'][valid])
                    depth_totals['count']+=int(valid.sum());depth_totals['target_count']+=int((frame['metric_depth_m']>0).sum())
                    depth_totals['absolute']+=float(error.sum());depth_totals['squared']+=float(np.sum(error**2));depth_totals['relative']+=float(np.sum(error/frame['metric_depth_m'][valid]))
                frame_record={key:frame[key]for key in ('scene','image_id','split','depth_scale_mm','camera_frame','ground_truth_provenance')}
                frame_record.update(depth_metrics=measured,prediction_coverage=coverage,objects=[])
                first_mask,first_box=None,None
                for obj in frame['objects']:
                    box=np.asarray(obj['visible_box_xyxy'],dtype=float)
                    box[[0,2]]=np.clip(box[[0,2]],0,frame['rgb'].shape[1]);box[[1,3]]=np.clip(box[[1,3]],0,frame['rgb'].shape[0])
                    candidate=None
                    if box[2]>box[0]and box[3]>box[1]:candidate=tracker.track_boxes([frame['rgb']],[box.tolist()])[0]['objects'][0]['mask']
                    obj_record={'object_id':obj['object_id'],'instance_index':obj['instance_index'],'rotation_annotation_normalization':obj['rotation_annotation_normalization'],'pose_ground_truth_status':'available'if obj['rotation_m2c']is not None else'not_evaluable','sam_prompt':'dataset GT visible bbox; conditional segmentation, not automatic detection','visible_mask_available':obj['visible_mask']is not None,'mask_metrics':None,'point_count':0,'obb':None}
                    mask=obj['visible_mask']
                    if candidate is not None:
                        np.save(output/(stem+f".object-{obj['object_id']}.sam.npy"),candidate,allow_pickle=False)
                        if first_mask is None:first_mask=candidate
                    if mask is not None and candidate is not None:
                        tp=int((mask&candidate).sum());fp=int((~mask&candidate).sum());fn=int((mask&~candidate).sum());tn=int((~mask&~candidate).sum())
                        obj_record['mask_metrics']={'tp':tp,'fp':fp,'fn':fn,'tn':tn,'iou':tp/(tp+fp+fn)if tp+fp+fn else None,'dice':2*tp/(2*tp+fp+fn)if 2*tp+fp+fn else None}
                        if frame['split']=='heldout':
                            for key,value in zip(('tp','fp','fn','tn'),(tp,fp,fn,tn)):mask_totals[key]+=value
                            mask_totals['instances']+=1
                    if mask is not None:
                        cloud=backproject(metric,frame['calibration'],mask)['points_xyz_m']
                        if len(cloud)>config['maximum_cloud_points']:cloud=cloud[np.linspace(0,len(cloud)-1,config['maximum_cloud_points'],dtype=int)]
                        obj_record['point_count']=len(cloud)
                        np.save(output/(stem+f".object-{obj['object_id']}.cloud.npy"),cloud,allow_pickle=False)
                        if len(cloud)>=3:
                            pca=oriented_box(cloud,unit='m');obj_record['obb']=pca
                            if first_box is None:first_box=pca
                        oid=obj['object_id']
                        if oid in previous and frame['split']=='heldout':
                            old=previous[oid]
                            pair={'scene':scene,'object_id':oid,'previous_image_id':old['image_id'],'previous_split':old['split'],'image_id':frame['image_id'],'split':frame['split'],'condition':'sensor depth plus dataset visible mask; identity rotation/centroid initialization','alignment':None,'errors':None}
                            if obj['rotation_m2c']is None or old['R']is None:
                                pair.update(status='not_evaluable',reason='one_or_both_adjacent_pose_annotations_fail_original_1e_3_gate')
                            elif len(cloud)<3 or len(old['cloud'])<3:
                                pair.update(status='not_evaluable',reason='one_or_both_adjacent_clouds_have_fewer_than_three_points')
                            else:
                                alignment=icp(old['cloud'],cloud,unit='m',max_iterations=config['icp_max_iterations'],max_correspondence_m=config['icp_max_correspondence_m'],trim_fraction=config['icp_trim_fraction'],initial_translation=cloud.mean(axis=0)-old['cloud'].mean(axis=0))
                                Rgt=obj['rotation_m2c']@old['R'].T;tgt=obj['translation_m2c_m']-Rgt@old['t']
                                errors=pose_error(alignment['rotation'],alignment['translation_m'],Rgt,tgt,unit='m')
                                pair.update(status='evaluated',alignment=alignment,errors=errors)
                            pose_records.append(pair)
                        # Always advance to the actual adjacent frame, including
                        # invalid pose annotations. Never bridge to a nicer GT.
                        previous[oid]={'cloud':cloud,'R':obj['rotation_m2c'],'t':obj['translation_m2c_m'],'image_id':frame['image_id'],'split':frame['split']}
                    frame_record['objects'].append(obj_record)
                records.append(frame_record);panel(frame,first_mask,predicted,first_box,output/(stem+'.panel.png'))
                print(json.dumps({'scene':Path(scene).name,'image_id':frame['image_id'],'phase':frame['split'],'processed':len(records)}),flush=True)
        reader.verify_unchanged();source=reader.assets
    estimator.verify_unchanged();tracker.verify_unchanged()
    write(output/'frames.json',records);write(output/'pose.json',pose_records);write(output/'calibration.json',calibration_records)
    count=depth_totals['count'];union=mask_totals['tp']+mask_totals['fp']+mask_totals['fn'];evaluated=[p for p in pose_records if p['status']=='evaluated']
    summary={'status':'completed','source':source,'frame_count':len(records),'calibration_frames':sum(r['split']=='calibration'for r in records),'heldout_frames':sum(r['split']=='heldout'for r in records),
        'depth':{'counts_and_sums':depth_totals,'mae_m':depth_totals['absolute']/count if count else None,'rmse_m':float(np.sqrt(depth_totals['squared']/count))if count else None,'absrel':depth_totals['relative']/count if count else None,'valid_gt_coverage':count/depth_totals['target_count']if depth_totals['target_count']else None,'protocol':'scene-specific two-frame affine inverse-depth calibration; no heldout refit'},
        'sam_conditional_segmentation':{**mask_totals,'micro_iou':mask_totals['tp']/union if union else None,'condition':'GT visible-box prompts; dataset visible masks are independent target'},
        'relative_pose':{'pairs':len(pose_records),'evaluated_pairs':len(evaluated),'excluded_pairs':len(pose_records)-len(evaluated),'converged':sum(p['alignment']['converged']for p in evaluated),'mean_translation_error_m':float(np.mean([p['errors']['translation_error_m']for p in evaluated]))if evaluated else None,'mean_rotation_error_deg':float(np.mean([p['errors']['rotation_error_deg']for p in evaluated]))if evaluated else None,'symmetry_adjusted':False,'selection':'fixed adjacent pairs retained; failed original pose gate excludes scoring, no bridging'},
        'pose_annotation_availability':{'objects':sum(len(r['objects'])for r in records),'available':sum(o['pose_ground_truth_status']=='available'for r in records for o in r['objects']),'not_evaluable':sum(o['pose_ground_truth_status']=='not_evaluable'for r in records for o in r['objects']),'unchanged_original_rotation_gate':1e-3},
        'models':{'depth':estimator.metadata(),'sam':tracker.metadata()},'coffee_metric_claim':None,'human_review':'pending',
        'limitations':['small fixed subset, not official BOP benchmark','sensor/oracle-mask geometry is conditional','PCA axis ambiguity and ICP local minima remain','no scene timestamps or robot contact truth']}
    write(output/'summary.json',summary);print(json.dumps({'status':'completed','frames':len(records),'pose_pairs':len(pose_records)}),flush=True)
    return 0
if __name__=='__main__':raise SystemExit(main())
