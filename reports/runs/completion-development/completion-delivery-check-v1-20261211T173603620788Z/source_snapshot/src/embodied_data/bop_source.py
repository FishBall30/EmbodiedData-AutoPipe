"""Bounded direct ZIP reading of fixed BOP TUD-L RGBD/pose annotations."""
from __future__ import annotations
import io
import json
from pathlib import Path,PurePosixPath
import re
import zipfile
import numpy as np
from .completion_assets import ROOT,resource_info,verify_resource
from .geometry import COORDINATE_FRAME,validate_calibration
from .pose import rotation


def annotation_rotation(value):
    """Normalize only bounded serialization error in external BOP rotations.

    This is annotation preprocessing, never ICP initialization or a relaxed
    definition of a rotation. Preserve the raw defect and projection size.
    """
    raw=np.asarray(value)
    if raw.dtype.kind not in 'iuf' or raw.shape!=(3,3) or not np.isfinite(raw).all():raise ValueError('invalid BOP annotation rotation')
    raw=raw.astype(np.float64)
    defect=float(np.max(np.abs(raw.T@raw-np.eye(3))))
    determinant=float(np.linalg.det(raw))
    if defect>1e-3 or determinant<=0 or abs(determinant-1)>1e-3:raise ValueError('BOP annotation rotation exceeds fixed rounding tolerance')
    u,_,vt=np.linalg.svd(raw)
    normalized=rotation(u@vt)
    return normalized,{'method':'nearest_SO3_SVD_for_bounded_annotation_rounding','orthogonality_max_abs_raw':defect,
        'determinant_raw':determinant,'projection_frobenius_norm':float(np.linalg.norm(normalized-raw)),
        'maximum_allowed_orthogonality_and_determinant_defect':1e-3}


def optional_annotation_rotation(value):
    """Keep the unchanged gate; invalid pose must not block independent RGBD.

    This does not relax or silently project an out-of-contract annotation.
    Original members remain hash-bound; absence is explicitly not_evaluable.
    """
    try:
        result,record=annotation_rotation(value)
        return result,{**record,'status':'available','normalization_applied':True}
    except ValueError as error:
        raw=np.asarray(value)
        numeric=raw.dtype.kind in 'iuf'and raw.shape==(3,3)and np.isfinite(raw).all()
        return None,{'status':'not_evaluable','reason':str(error),'normalization_applied':False,
            'orthogonality_max_abs_raw':float(np.max(np.abs(raw.T@raw-np.eye(3))))if numeric else None,
            'determinant_raw':float(np.linalg.det(raw))if numeric else None,
            'projection_frobenius_norm':None,'maximum_allowed_orthogonality_and_determinant_defect':1e-3}


class BopReader:
    def __init__(self,directory=None):
        self.directory=Path(directory) if directory else ROOT/resource_info("tudl")["directory"]
        self.assets=verify_resource("tudl",self.directory)
        self.archive=zipfile.ZipFile(self.directory/"tudl_test_bop19.zip")
        names=self.archive.namelist()
        if len(names)!=len(set(names)):self.close();raise ValueError("duplicate archive member")
        self.names=set(names)
        for info in self.archive.infolist():
            path=PurePosixPath(info.filename)
            if path.is_absolute() or '..' in path.parts or info.file_size>32*1024*1024 or info.flag_bits&1:
                self.close();raise ValueError("unsupported or unsafe source ZIP member")
        self.scenes=sorted(name.rsplit('/',1)[0] for name in names if re.search(r"(?:^|/)\d{6}/scene_camera.json$",name))
        if not self.scenes:self.close();raise ValueError("no BOP scene camera metadata")
    def close(self):self.archive.close()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
    def read(self,name):
        if name not in self.names:raise ValueError("missing fixed BOP member")
        return self.archive.read(name)
    def json(self,name):return json.loads(self.read(name))
    def selection(self,count=6):
        if type(count)is not int or not 3<=count<=20:raise ValueError("bounded source selection required")
        result=[]
        for scene in self.scenes:
            camera=self.json(scene+'/scene_camera.json')
            poses=self.json(scene+'/scene_gt.json')
            selected=[]
            for image in sorted(map(int,camera)):
                rgb=next((f'{scene}/rgb/{image:06d}.{extension}' for extension in ('png','jpg') if f'{scene}/rgb/{image:06d}.{extension}' in self.names),None)
                depth=f'{scene}/depth/{image:06d}.png'
                if rgb and depth in self.names and str(image)in poses:
                    selected.append({'scene':scene,'image_id':image,'rgb_member':rgb,'depth_member':depth,'split':'calibration' if len(selected)<2 else 'heldout'})
                if len(selected)==count:break
            if len(selected)!=count:raise ValueError("insufficient available frames for frozen scene protocol")
            result.extend(selected)
        return result
    def load(self,item,*,allow_invalid_pose=False):
        if type(allow_invalid_pose)is not bool:raise ValueError('explicit boolean pose availability policy required')
        from PIL import Image
        scene,image=item['scene'],item['image_id']
        camera=self.json(scene+'/scene_camera.json')[str(image)]
        gt=self.json(scene+'/scene_gt.json')[str(image)]
        info=self.json(scene+'/scene_gt_info.json')[str(image)]
        if len({pose['obj_id']for pose in gt})!=len(gt):raise ValueError('this TUD-L registration protocol requires unique object_id per frame; no guessed instance association')
        with Image.open(io.BytesIO(self.read(item['rgb_member'])))as picture:rgb=np.array(picture.convert('RGB'))
        with Image.open(io.BytesIO(self.read(item['depth_member'])))as picture:depth=np.array(picture)
        scale=camera.get('depth_scale')
        if type(scale)not in (int,float) or not np.isfinite(scale) or scale<=0 or depth.shape!=rgb.shape[:2] or depth.dtype.kind not in 'iu':raise ValueError("invalid BOP depth and RGB alignment")
        metric=depth.astype(np.float64)*(scale/1000.)
        calibration=validate_calibration({'camera_model':'pinhole','width':rgb.shape[1],'height':rgb.shape[0],
            'K':np.asarray(camera['cam_K']).reshape(3,3).tolist(),'distortion_model':'none','pixel_convention':'integer_center','coordinate_frame':COORDINATE_FRAME})
        objects=[]
        for index,(pose,details)in enumerate(zip(gt,info,strict=True)):
            raw_rotation=np.asarray(pose['cam_R_m2c']).reshape(3,3)
            R,rotation_normalization=(optional_annotation_rotation(raw_rotation)if allow_invalid_pose else annotation_rotation(raw_rotation))
            t=np.asarray(pose['cam_t_m2c'],dtype=float)/1000.
            if t.shape!=(3,)or not np.isfinite(t).all():raise ValueError("BOP translation invalid")
            name=f'{scene}/mask_visib/{image:06d}_{index:06d}.png'
            mask=None
            if name in self.names:
                with Image.open(io.BytesIO(self.read(name)))as picture:mask=np.array(picture)>0
                if mask.shape!=metric.shape:raise ValueError("BOP visible mask shape")
            x,y,w,h=details['bbox_visib']
            objects.append({'object_id':pose['obj_id'],'instance_index':index,'rotation_m2c':R,'rotation_annotation_normalization':rotation_normalization,'translation_m2c_m':t,
                            'visible_mask':mask,'visible_box_xyxy':[x,y,x+w,y+h],'mask_member':name if mask is not None else None})
        return {**item,'rgb':rgb,'metric_depth_m':metric,'depth_scale_mm':scale,'calibration':calibration,'objects':objects,
                'time_seconds':None,'camera_frame':COORDINATE_FRAME,'ground_truth_provenance':'BOP TUD-L independent sensor/annotation; not generated by our models'}
    def verify_unchanged(self):
        if verify_resource('tudl',self.directory)!=self.assets:raise RuntimeError('BOP archive changed')
        return True


def fit_inverse_depth(relative_maps,metric_maps,*,split,pixel_stride=20):
    """Fit 1/Z=a*d+b on calibration frames only; no heldout per-image rescaling."""
    if split!='calibration' or type(pixel_stride)is not int or pixel_stride<1 or len(relative_maps)!=len(metric_maps)or not relative_maps:raise ValueError('calibration inputs required')
    xs,ys=[],[]
    for relative,metric in zip(relative_maps,metric_maps,strict=True):
        relative,metric=np.asarray(relative),np.asarray(metric)
        if relative.dtype.kind not in 'iuf' or metric.dtype.kind not in 'iuf' or relative.ndim!=2 or relative.shape!=metric.shape or not np.isfinite(relative).all()or not np.isfinite(metric).all()or np.any(metric<0):raise ValueError('invalid calibration map')
        valid=np.flatnonzero(metric.ravel()>0)[::pixel_stride]
        xs.extend(relative.ravel()[valid].tolist());ys.extend((1/metric.ravel()[valid]).tolist())
    x,y=np.asarray(xs,dtype=float),np.asarray(ys,dtype=float)
    if len(x)<3 or np.ptp(x)<1e-8:raise ValueError('insufficient calibration variation')
    matrix=np.column_stack((x,np.ones(len(x))))
    coefficients,_,rank,_=np.linalg.lstsq(matrix,y,rcond=None)
    if rank!=2 or not np.isfinite(coefficients).all():raise ValueError('degenerate inverse-depth fit')
    return {'a':float(coefficients[0]),'b':float(coefficients[1]),'fit_pixels':len(x),'fit_frames':len(relative_maps),
            'fit_split':split,'pixel_stride':pixel_stride,'mapping':'inverse_depth_per_m = a * relative + b','positive_slope':bool(coefficients[0]>0),
            'heldout_alignment':'none; reuse calibration coefficients exactly'}


def apply_inverse_depth(relative,calibration):
    array=np.asarray(relative,dtype=float)
    if array.ndim!=2 or not np.isfinite(array).all():raise ValueError('invalid relative map')
    a,b=calibration['a'],calibration['b']
    if type(a)not in (int,float)or type(b)not in (int,float)or not np.isfinite([a,b]).all():raise ValueError('invalid fit coefficients')
    inverse=a*array+b
    valid=np.isfinite(inverse)&(inverse>1e-8)
    output=np.zeros_like(array)
    output[valid]=1/inverse[valid]
    return output,{'valid_pixels':int(valid.sum()),'invalid_inverse_pixels':int((~valid).sum()),'metric_source':'calibration transfer prediction; not raw sensor GT'}
