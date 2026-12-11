"""Time/unit-aware descriptive kinematics and review cues, never fault truth."""
from __future__ import annotations
import math
import numpy as np


def numeric(value,ndim,name):
    a=np.asarray(value)
    def has_bool(v):
        return isinstance(v,(bool,np.bool_)) or isinstance(v,(list,tuple)) and any(has_bool(x) for x in v)
    if a.dtype.kind not in "iuf" or a.ndim!=ndim or not np.isfinite(a).all() or has_bool(value) or (a.size and np.max(np.abs(a))>1e100):raise ValueError(name+": invalid bounded finite numeric input")
    return a.astype(float)


def kinematics(timestamps,positions,*,unit):
    """Recursive divided differences at interval midpoints; irregular dt supported.

    Unknown/native joint vectors may be described, but do not become XYZ/m/s.
    No automatic denoising, wrap correction or coordinate conversion is applied.
    """
    times,values=numeric(timestamps,1,"time"),numeric(positions,2,"positions")
    if unit not in ("m","rad","normalized","unknown") or len(times)!=len(values) or len(times)<2 or values.shape[1]<1 or np.any(np.diff(times)<=0):raise ValueError("invalid time/coordinate contract")
    derivatives={}
    for order,name in enumerate(("velocity","acceleration","jerk"),1):
        if len(times)<2:
            derivatives[name]={"timestamps_s":[],"values":[],"norm_mean":None,"norm_max":None,"count":0};continue
        with np.errstate(over="ignore",divide="ignore",invalid="ignore"):
            values=np.diff(values,axis=0)/np.diff(times)[:,None]
            times=times[:-1]/2+times[1:]/2
            norms=np.linalg.norm(values,axis=1)
        if not np.isfinite(values).all() or not np.isfinite(norms).all():raise ValueError("derivative overflow")
        maximum=float(norms.max())
        average=float((norms/maximum).mean()*maximum) if maximum else 0.
        derivatives[name]={"timestamps_s":times.tolist(),"values":values.tolist(),"norm_mean":average,"norm_max":maximum,"count":len(values)}
    return {"coordinate_unit":unit,"physical_translation":unit=="m","derivative_unit_base":unit,
            "scheme":"recursive divided differences at interval midpoints",**derivatives}


def idle_candidates(timestamps,positions,*,unit,step_norm_threshold,minimum_duration_s=2.,recovery_segments=()):
    """Suggest long low-rate spans. They remain retained unless a human decides."""
    result=kinematics(timestamps,positions,unit=unit)
    for value in (step_norm_threshold,minimum_duration_s):
        if type(value) not in (int,float) or not math.isfinite(value) or value<0:raise ValueError("invalid idle threshold")
    times=numeric(timestamps,1,"time")
    velocity=np.asarray(result["velocity"]["values"])
    slow=np.linalg.norm(velocity,axis=1)<=step_norm_threshold
    segments=[]
    start=None
    for i,flag in enumerate([*slow,False]):
        if flag and start is None:start=i
        if not flag and start is not None:
            left,right=float(times[start]),float(times[i])
            if right-left>=minimum_duration_s:
                protected=any(max(left,a)<min(right,b) for a,b in recovery_segments)
                segments.append({"start_s":left,"end_s":right,"duration_s":right-left,"recovery_protected":protected,"decision":"retain_pending_review"})
            start=None
    return segments


def trajectory_entropy(positions,*,bins=8):
    """Entropy of 2D projected displacement directions, not a task quality score."""
    values=numeric(positions,2,"trajectory")
    if values.shape[1]<2 or len(values)<2 or type(bins) is not int or not 2<=bins<=64:raise ValueError("trajectory entropy contract")
    delta=np.diff(values[:,:2],axis=0)
    moving=np.linalg.norm(delta,axis=1)>1e-12
    if not moving.any():return {"entropy_bits":0.,"moving_intervals":0,"bins":bins,"interpretation":"static projected trajectory; not failure"}
    angles=np.arctan2(delta[moving,1],delta[moving,0])
    index=np.floor((angles+np.pi)/(2*np.pi)*bins).astype(int)%bins
    counts=np.bincount(index,minlength=bins)
    p=counts[counts>0]/counts.sum()
    return {"entropy_bits":float(-np.sum(p*np.log2(p))),"moving_intervals":int(moving.sum()),"bins":bins,"interpretation":"direction diversity only; recovery may increase entropy"}


def plane_contact_cues(points_m,plane_normal,plane_offset_m,*,tolerance_m=.005):
    """Signed distance to an explicitly calibrated plane, not collision detection."""
    cloud=numeric(points_m,2,"cloud");normal=numeric(plane_normal,1,"normal")
    if cloud.shape[1]!=3 or normal.shape!=(3,) or not np.isclose(np.linalg.norm(normal),1,atol=1e-8,rtol=0):raise ValueError("metric cloud and unit normal required")
    if type(plane_offset_m) not in (int,float) or not math.isfinite(plane_offset_m) or type(tolerance_m) not in (int,float) or not math.isfinite(tolerance_m) or tolerance_m<0:raise ValueError("invalid plane parameters")
    signed=cloud@normal+plane_offset_m
    return {"point_count":len(cloud),"near_plane_count":int((np.abs(signed)<=tolerance_m).sum()),
            "negative_side_beyond_tolerance_count":int((signed < -tolerance_m).sum()),
            "min_signed_distance_m":float(signed.min()) if len(cloud) else None,
            "physical_collision_confirmed":None,"interpretation":"occlusion/calibration/object thickness can explain a cue; requires review"}


class FeatureDensity:
    """Cosine kNN distance fitted only on development groups; leave-group-out fit."""
    def __init__(self,features,groups,*,split,k=5,quantile=.95):
        if split!="development":raise ValueError("density fit must use development split")
        self.features=numeric(features,2,"features")
        if len(self.features)!=len(groups) or len(set(groups))<2 or type(k) is not int or k<1 or type(quantile) not in (int,float) or not 0<quantile<1:raise ValueError("invalid density fit")
        norms=np.linalg.norm(self.features,axis=1)
        if np.any(norms<=0):raise ValueError("zero feature")
        self.features=self.features/norms[:,None]
        self.groups=list(groups);self.k=k
        distances=[]
        for feature,group in zip(self.features,self.groups,strict=True):
            reference=self.features[np.array([g!=group for g in self.groups])]
            distance=np.clip(1-reference@feature,0,2)
            distances.append(float(np.sort(distance)[:min(k,len(reference))].mean()))
        self.cutoff=float(np.quantile(distances,quantile))
        self.fit_distances=distances
        self.metadata={"fit_split":split,"fit_frames":len(groups),"fit_groups":len(set(groups)),"neighbors":k,"quantile":quantile,"threshold":self.cutoff,"fit_exclusion":"entire same episode group","automatic_deletion":False}
    def score(self,features):
        values=numeric(features,2,"features")
        if values.shape[1]!=self.features.shape[1]:raise ValueError("feature dimension mismatch")
        norms=np.linalg.norm(values,axis=1)
        if np.any(norms<=0):raise ValueError("zero feature")
        output=[]
        for feature in values/norms[:,None]:
            distance=np.clip(1-self.features@feature,0,2)
            score=float(np.sort(distance)[:min(self.k,len(distance))].mean())
            output.append({"knn_cosine_distance":score,"low_density_candidate":score>self.cutoff,"decision":"retain_pending_review"})
        return output
