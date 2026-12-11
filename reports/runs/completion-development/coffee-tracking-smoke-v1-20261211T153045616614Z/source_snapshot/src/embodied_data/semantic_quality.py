"""Bounded VLM candidate schema and explainable, non-destructive review scoring."""
from collections import Counter
import json
import math
import numpy as np

ACTIONS={"approach","grasp","move","place","press","recover","idle","unknown"}
RELATIONS={"near","touching_candidate","above","inside_candidate","unknown"}


def _pairs(pairs):
    output={}
    for key,value in pairs:
        if key in output:raise ValueError("duplicate JSON key")
        output[key]=value
    return output


def parse_semantics(text,frame_count=5):
    """Reject malformed output; no repair, label fabrication or hidden retry."""
    if type(text) is not str or not 1<=len(text)<=50000 or type(frame_count) is not int or not 1<=frame_count<=64:raise ValueError("invalid semantic response size")
    def invalid_constant(value):raise ValueError("nonfinite JSON number")
    data=json.loads(text,object_pairs_hook=_pairs,parse_constant=invalid_constant)
    def keys(value,expected):
        if type(value) is not dict or set(value)!=set(expected):raise ValueError("semantic fields mismatch")
    def string(value,limit=200):
        if type(value) is not str or not 1<=len(value)<=limit:raise ValueError("invalid semantic string")
    def index(value):
        if type(value) is not int or not 0<=value<frame_count:raise ValueError("semantic frame outside sampled interval")
    keys(data,("scene","objects","segments","relations"))
    keys(data["scene"],("task","lighting","occlusion"));string(data["scene"]["task"],500)
    if data["scene"]["lighting"] not in ("bright","dim","mixed","unknown") or data["scene"]["occlusion"] not in ("low","medium","high","unknown"):raise ValueError("unknown scene category")
    for name,limit in (("objects",12),("segments",12),("relations",16)):
        if type(data[name]) is not list or len(data[name])>limit:raise ValueError("semantic list bounds")
    names=set()
    for obj in data["objects"]:
        keys(obj,("name","material","position","evidence_frames"));string(obj["name"],80)
        if obj["name"] in names:raise ValueError("duplicate object name")
        names.add(obj["name"])
        if obj["material"] not in ("unknown","plastic","metal","ceramic","other") or obj["position"] not in ("left","center","right","unknown"):raise ValueError("invalid object category")
        if type(obj["evidence_frames"]) is not list or not 1<=len(obj["evidence_frames"])<=frame_count:raise ValueError("object needs observed evidence frame")
        for value in obj["evidence_frames"]:index(value)
        if len(set(obj["evidence_frames"]))!=len(obj["evidence_frames"]):raise ValueError("duplicate evidence frame")
    previous=0
    for segment in data["segments"]:
        keys(segment,("start_frame","end_frame","action","object","gripper","description"))
        index(segment["start_frame"]);index(segment["end_frame"])
        if segment["end_frame"]<segment["start_frame"] or segment["start_frame"]<previous:raise ValueError("segments out of temporal order")
        previous=segment["end_frame"]
        if type(segment['action'])is not str or segment["action"] not in ACTIONS or segment["gripper"] not in ("open","closed","changing","unknown"):raise ValueError("invalid action/gripper category")
        if type(segment['object'])is not str or segment["object"] not in names and segment["object"]!="unknown":raise ValueError("unknown segment object")
        string(segment["description"],400)
    for relation in data["relations"]:
        keys(relation,("subject","relation","object","frame"));index(relation["frame"])
        if any(type(relation[key])is not str for key in ('subject','object','relation'))or relation["subject"] not in names or relation["object"] not in names or relation["relation"] not in RELATIONS:raise ValueError("ungrounded relation names")
    return data


def signal_consistency(semantics,state,sampled_indices,*,change_threshold=.1):
    """Check a limited 'changing' claim against native gripper channels 6 and 13.

    Absolute open/closed/contact claims remain unknown without calibrated units.
    """
    array=np.asarray(state,dtype=float)
    if array.ndim!=2 or array.shape[1]!=14 or not np.isfinite(array).all():raise ValueError("14D finite state required")
    if type(sampled_indices) is not list or any(type(i) is not int or not 0<=i<len(array) for i in sampled_indices) or sampled_indices!=sorted(set(sampled_indices)):raise ValueError("invalid sample indices")
    if type(change_threshold) not in (int,float) or not math.isfinite(change_threshold) or change_threshold<=0:raise ValueError("invalid change threshold")
    result=[]
    for i,segment in enumerate(semantics["segments"]):
        start,end=sampled_indices[segment["start_frame"]],sampled_indices[segment["end_frame"]]
        if end==start or segment["gripper"]!="changing":
            result.append({"segment":i,"status":"not_evaluable","reason":"absolute gripper state/contact not calibrated or interval empty"});continue
        span=array[start:end+1][:,[6,13]]
        spread=float(np.max(np.ptp(span,axis=0)))
        result.append({"segment":i,"status":"candidate_consistent" if spread>=change_threshold else "candidate_conflict",
                       "native_gripper_range":spread,"threshold_native_units":change_threshold,"physical_grasp_truth":None})
    return result


def value_priority(novelty_percentile,direction_entropy_bits,*,recovery_candidate):
    for value in (novelty_percentile,direction_entropy_bits):
        if type(value) not in (int,float) or not math.isfinite(value):raise ValueError("finite priority components required")
    if not 0<=novelty_percentile<=1 or not 0<=direction_entropy_bits<=3+1e-12 or type(recovery_candidate) is not bool:raise ValueError("priority components out of bounds")
    score=.5*novelty_percentile+.3*direction_entropy_bits/3+.2*int(recovery_candidate)
    return {"review_priority":score,"components":{"novelty_percentile":novelty_percentile,"direction_entropy_bits":direction_entropy_bits,"recovery_candidate":recovery_candidate},
            "interpretation":"fixed heuristic for review order, not learned quality or success probability","decision":"retain_pending_review"}


def diversity_matrix(records):
    """Five candidate dimensions; unknowns count explicitly, no GT claims."""
    axes=("phase","object_material","position","occlusion","lighting")
    cells=Counter();marginals={axis:Counter() for axis in axes}
    for record in records:
        if set(record)!=set(axes) or any(type(record[key]) is not str or not record[key] or len(record[key])>120 for key in axes):raise ValueError("invalid diversity row")
        key=tuple(record[axis] for axis in axes);cells[key]+=1
        for axis in axes:marginals[axis][record[axis]]+=1
    return {"records":len(records),"dimensions":list(axes),"observed_cells":len(cells),
            "cells":[{"values":dict(zip(axes,key)),"count":value} for key,value in sorted(cells.items())],
            "marginals":{axis:dict(sorted(counts.items())) for axis,counts in marginals.items()},
            "unknown_counts":{axis:sum(count for label,count in counts.items() if "unknown" in label) for axis,counts in marginals.items()},
            "rare_cell_review_candidates":[dict(zip(axes,key)) for key,value in sorted(cells.items()) if value<2],
            "independent_human_labels":0,"interpretation":"model/proxy candidate coverage; material and occlusion are unverified",
            "collection_suggestions":["prioritize independently annotating unknown dimensions","collect different tasks and scenes; 50 same-task episodes are not broad coverage","review rare and recovery cases before any data removal"]}
