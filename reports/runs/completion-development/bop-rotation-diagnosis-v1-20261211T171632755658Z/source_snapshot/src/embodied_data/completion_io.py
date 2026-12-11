"""Deterministic local artifact identities and explicit source-output boundary."""
import hashlib
import json
from pathlib import Path
import numpy as np
from .completion_assets import ROOT,sha256

def write_json(path,value):
    def default(x):
        if isinstance(x,np.ndarray):return x.tolist()
        if isinstance(x,np.generic):return x.item()
        raise TypeError(type(x).__name__)
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False,default=default)+'\n',encoding='utf-8',newline='\n')

def local_directory(value,*,create=False):
    path=Path(value).resolve()
    if not path.is_relative_to((ROOT/'data/processed').resolve())or path==(ROOT/'data/processed').resolve():raise ValueError('real-source output/input must remain under ignored data/processed')
    if create:path.mkdir(parents=True,exist_ok=False)
    elif not path.is_dir():raise ValueError('missing local input directory')
    return path

def safe_member(base,relative):
    base=Path(base).resolve();path=(base/relative).resolve()
    if not path.is_relative_to(base)or path==base:raise ValueError('artifact escapes root')
    return path

def manifest(directory):
    directory=Path(directory)
    return [{'path':p.relative_to(directory).as_posix(),'sha256':sha256(p),'size_bytes':p.stat().st_size}for p in sorted(directory.rglob('*'))if p.is_file()and p.name!='artifacts.json']

def seal(directory):
    value=manifest(directory);write_json(Path(directory)/'artifacts.json',value);return value

def verify(directory):
    expected=json.loads((Path(directory)/'artifacts.json').read_text())
    if expected!=manifest(directory):raise ValueError('input artifact manifest mismatch')
    return expected

def read_frames(samples_directory,episode_id):
    from PIL import Image
    base=local_directory(samples_directory)
    data=json.loads((base/'samples.json').read_text())
    samples=sorted([s for s in data['samples']if s['episode_id']==episode_id],key=lambda row:row['frame_id'])
    if [s['frame_id']for s in samples]!=[0,274,549,824,1099]:raise ValueError('sample protocol mismatch')
    frames=[]
    for sample in samples:
        with Image.open(safe_member(base,sample['image']))as picture:rgb=np.array(picture.convert('RGB'))
        if rgb.shape!=(480,640,3)or hashlib.sha256(rgb.tobytes(order='C')).hexdigest()!=sample['rgb_sha256']:raise ValueError('selected RGB byte hash mismatch')
        frames.append(rgb)
    return samples,frames
