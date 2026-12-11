"""Record a clean-source CPU or VLM completion phase with original streams.

CPU and VLM are separately scoped runs so GPU allocation never silently occurs
while another project owns the GPU. VLM consumes exact recorded CPU artifacts.
"""
from __future__ import annotations
import argparse
from datetime import datetime
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import re
import subprocess
import sys
import time
from record_run import ROOT,ZONE,now,git,write_json,sources,artifacts
from bounded_process import run_owned


def source_hashes():
    return {name:hashlib.sha256(content).hexdigest()for name,content in sources().items()}


def checked_input_run(path):
    record=json.loads(Path(path).read_text(encoding='utf-8'))
    if record.get('status')!='completed' or record.get('exit_code')!=0 or record.get('phase')!='cpu' or record.get('source_unchanged_during_run')is not True:
        raise ValueError('VLM requires a completed unchanged-source CPU run')
    if set(record.get('outputs',{}))!={'samples','perception','tracking','geometry'}:raise ValueError('CPU output set differs')
    for info in record['outputs'].values():
        location=(ROOT/info['path']).resolve()
        if not location.is_relative_to((ROOT/'data/processed').resolve())or artifacts(location)!=info['artifacts_sha256']:
            raise ValueError('CPU input artifacts missing, escaped or changed')
    config=json.loads((ROOT/'configs/completion.json').read_text())
    if config!=record['protocol']:raise ValueError('frozen protocol differs from CPU run')
    return record


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=('cpu','vlm'),required=True)
    parser.add_argument('--input-run',type=Path)
    parser.add_argument('--vlm-python',type=Path)
    parser.add_argument('--timeout-seconds',type=int,default=14400)
    parser.add_argument('--allow-dirty',action='store_true')
    args=parser.parse_args()
    if not 60<=args.timeout_seconds<=28800:parser.error('bounded per-step timeout 60..28800 required')
    if args.phase=='vlm'and(not args.input_run or not args.vlm_python):parser.error('VLM needs exact CPU input run and explicit GPU interpreter')
    clean=not bool(git('status','--porcelain=v1','--untracked-files=all'))
    if not clean and not args.allow_dirty:parser.error('commit source or use a clean checkout before formal recording')
    input_record=checked_input_run(args.input_run)if args.phase=='vlm'else None
    run_id=datetime.now(ZONE).strftime('%Y%m%dT%H%M%S%f+0800-completion-')+args.phase
    directory=ROOT/'reports/runs'/run_id;directory.mkdir(parents=True,exist_ok=False)
    before=source_hashes();write_json(directory/'source_manifest.json',before)
    if not clean:
        for name,content in sources().items():
            path=directory/'source_snapshot'/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(content)
    record={'schema_version':1,'is_template':False,'status':'running','run_id':run_id,'phase':args.phase,
        'code_commit':git('rev-parse','HEAD'),'working_tree_clean':clean,'started_at':now(),
        'source_manifest_path':'source_manifest.json','source_snapshot_path':None if clean else'source_snapshot',
        'environment':{'python_executable':sys.executable,'python':platform.python_version(),'platform':platform.platform(),
            'packages':{d.metadata['Name']:d.version for d in importlib.metadata.distributions()}},
        'protocol':json.loads((ROOT/'configs/completion.json').read_text()),'steps':[],'outputs':{},
        'scope':'50 real coffee episodes, sparse 5-frame model candidates; separate conditional BOP geometry',
        'human_review':'pending','source_fault_ground_truth':None,'original_data_deleted':0}
    if input_record:
        record['cpu_input']={'run_id':input_record['run_id'],'code_commit':input_record['code_commit'],
            'run_sha256':hashlib.sha256(args.input_run.read_bytes()).hexdigest(),
            'source_manifest_sha256':hashlib.sha256((args.input_run.parent/'source_manifest.json').read_bytes()).hexdigest(),
            'artifacts':input_record['outputs']}
    write_json(directory/'run.json',record);started=time.monotonic()

    def step(name,command):
        item={'name':name,'command':[str(x)for x in command],'cwd':str(ROOT),'started_at':now(),
            'timeout_seconds':args.timeout_seconds,'stdout_path':name+'.stdout.txt','stderr_path':name+'.stderr.txt'}
        clock=time.monotonic();record['active_step']=name;write_json(directory/'run.json',record)
        with (directory/item['stdout_path']).open('xb')as stdout,(directory/item['stderr_path']).open('xb')as stderr:
            execution=run_owned(item['command'],cwd=ROOT,stdout=stdout,stderr=stderr,timeout=args.timeout_seconds)
            item['exit_code']=execution['exit_code'];item['process_ownership']=execution
            if execution['timed_out']:stderr.write(b'\ncompletion recorder: owned process tree timeout and cleanup.\n')
        item.update(finished_at=now(),elapsed_seconds=time.monotonic()-clock)
        for stream in ('stdout','stderr'):item[stream+'_sha256']=hashlib.sha256((directory/item[stream+'_path']).read_bytes()).hexdigest()
        if name=='tests':
            match=re.search(r'Ran (\d+) tests? in',(directory/item['stderr_path']).read_text(encoding='utf-8',errors='replace'))
            item['tests_run']=int(match.group(1))if match else 0
        item['passed']=item['exit_code']==0 and(name!='tests'or item['tests_run']>0)
        record['steps'].append(item);record.pop('active_step',None);write_json(directory/'run.json',record)
        if not item['passed']:raise RuntimeError(name+' failed; original output preserved')

    base=ROOT/'data/processed'/run_id
    def output(name,location,public_summary=True):
        record['outputs'][name]={'path':location.relative_to(ROOT).as_posix(),'artifacts_sha256':artifacts(location),'public_raw_source_data':False}
        if public_summary:
            summary=json.loads((location/'summary.json').read_text(encoding='utf-8'))
            write_json(directory/(name+'.summary.json'),summary)
            record['outputs'][name]['public_summary_path']=name+'.summary.json'
        write_json(directory/'run.json',record)
    try:
        if args.phase=='cpu':
            step('tests',[sys.executable,'-B','-m','unittest','discover','-s','tests','-p','test_*.py','-v'])
            step('scaffold',[sys.executable,'-B','scripts/check_scaffold.py'])
            sample=base/'samples'
            step('prepare',[sys.executable,'-B','scripts/prepare_coffee.py','--output',sample]);output('samples',sample,False)
            perception=base/'perception';tracking=base/'tracking';geometry=base/'geometry'
            step('perception',[sys.executable,'-B','scripts/run_coffee_vision.py','--stage','perception','--samples-dir',sample,'--output',perception]);output('perception',perception)
            step('tracking',[sys.executable,'-B','scripts/run_coffee_vision.py','--stage','tracking','--samples-dir',sample,'--perception-dir',perception,'--output',tracking]);output('tracking',tracking)
            step('geometry',[sys.executable,'-B','scripts/run_geometry_completion.py','--output',geometry]);output('geometry',geometry)
        else:
            sample=ROOT/input_record['outputs']['samples']['path'];perception=ROOT/input_record['outputs']['perception']['path'];tracking=ROOT/input_record['outputs']['tracking']['path']
            vlm=base/'vlm';analysis=base/'analysis'
            step('vlm_environment',[args.vlm_python,'-m','pip','list','--format=json'])
            step('vlm',[args.vlm_python,'-B','scripts/run_coffee_vlm.py','--samples-dir',sample,'--output',vlm,'--device','cuda']);output('vlm',vlm)
            step('analysis',[sys.executable,'-B','scripts/analyze_coffee.py','--samples-dir',sample,'--perception-dir',perception,'--tracking-dir',tracking,'--vlm-dir',vlm,'--output',analysis]);output('analysis',analysis)
            if checked_input_run(args.input_run)!=input_record:raise ValueError('CPU run changed during VLM phase')
        if source_hashes()!=before:raise RuntimeError('source changed during phase')
        record.update(status='completed',exit_code=0)
    except Exception as error:
        record.update(status='failed',exit_code=1,error={'type':type(error).__name__,'message':str(error)})
    record['source_unchanged_during_run']=source_hashes()==before
    record.update(finished_at=now(),elapsed_seconds=time.monotonic()-started)
    write_json(directory/'run.json',record)
    print(json.dumps({'record':str(directory/'run.json'),'status':record['status'],'phase':args.phase,'exit_code':record['exit_code']}),flush=True)
    return record['exit_code']


if __name__=='__main__':raise SystemExit(main())
