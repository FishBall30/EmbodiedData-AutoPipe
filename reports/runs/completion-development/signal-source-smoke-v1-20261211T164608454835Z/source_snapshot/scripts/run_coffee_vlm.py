"""Run actual fixed local VL inference; invalid model JSON remains a recorded result."""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from embodied_data.completion_assets import sha256,verify_resource
from embodied_data.completion_io import local_directory,read_frames,write_json,seal
from embodied_data.vlm_backend import QwenVisualAnnotator

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--samples-dir',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',choices=('cuda','cpu'),default='cuda');parser.add_argument('--episodes',type=int,nargs='+')
    args=parser.parse_args();episodes=list(range(50))if args.episodes is None else args.episodes
    if len(set(episodes))!=len(episodes)or any(not 0<=x<50 for x in episodes):parser.error('unique episode IDs0..49')
    output=local_directory(args.output,create=True);source=local_directory(args.samples_dir)
    config=json.loads((ROOT/'configs/completion.json').read_text())['vlm'];source_identity=verify_resource('coffee');samples_hash=sha256(source/'samples.json')
    model=QwenVisualAnnotator(device=args.device,max_new_tokens=config['maximum_new_tokens'],max_pixels=config['max_pixels_per_frame'])
    results=[]
    for eid in episodes:
        samples,frames=read_frames(source,eid)
        record=model.annotate(frames,[s['episode_timestamp_s']for s in samples]);record.update(episode_id=eid,split=samples[0]['split'])
        write_json(output/f'episode-{eid:03d}.json',record)
        results.append({'episode_id':eid,'split':samples[0]['split'],'parsed':record['parsed']is not None,'parse_error':record['parse_error'],'finish_reason':record['finish_reason'],'input_tokens':record['input_tokens'],'output_tokens':record['output_tokens'],'elapsed_seconds':record['elapsed_seconds']})
        print(json.dumps(results[-1]),flush=True)
    model.verify_unchanged()
    if verify_resource('coffee')!=source_identity or sha256(source/'samples.json')!=samples_hash:raise RuntimeError('VLM source changed')
    summary={'status':'completed','source':source_identity,'models':model.metadata(),'episodes':len(results),'calls':results,'valid_json':sum(r['parsed']for r in results),
             'invalid_json_or_length':sum(not r['parsed']for r in results),'source_task_success_accuracy':None,'semantic_truth_accuracy':None,'human_review':'pending'}
    write_json(output/'summary.json',summary);seal(output)
    print(json.dumps({'status':'completed','episodes':len(results),'valid_json':summary['valid_json']}),flush=True);return 0
if __name__=='__main__':raise SystemExit(main())
