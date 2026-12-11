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
    if record.get('status')!='completed' or record.get('exit_code')!=0 or record.get('phase')not in('cpu','cpu_resume') or record.get('source_unchanged_during_run')is not True or record.get('working_tree_clean')is not True:
        raise ValueError('VLM requires a completed unchanged-source CPU run')
    if set(record.get('outputs',{}))!={'samples','perception','tracking','geometry'}:raise ValueError('CPU output set differs')
    for info in record['outputs'].values():
        location=(ROOT/info['path']).resolve()
        if not location.is_relative_to((ROOT/'data/processed').resolve())or artifacts(location)!=info['artifacts_sha256']:
            raise ValueError('CPU input artifacts missing, escaped or changed')
    config=json.loads((ROOT/'configs/completion.json').read_text())
    if config!=record['protocol']:raise ValueError('frozen protocol differs from CPU run')
    return record


def checked_vlm_run(path):
    record=json.loads(Path(path).read_text(encoding='utf-8'))
    if record.get('status')!='completed'or record.get('exit_code')!=0 or record.get('phase')!='vlm_raw'or record.get('source_unchanged_during_run')is not True or record.get('working_tree_clean')is not True or set(record.get('outputs',{}))!={'vlm'}:
        raise ValueError('completed unchanged-source VLM-only run required')
    info=record['outputs']['vlm'];location=(ROOT/info['path']).resolve()
    if not location.is_relative_to((ROOT/'data/processed').resolve())or artifacts(location)!=info['artifacts_sha256']:raise ValueError('VLM artifacts missing or changed')
    if record['protocol']!=json.loads((ROOT/'configs/completion.json').read_text()):raise ValueError('VLM frozen protocol differs')
    return record


def checked_sample_receipt(path):
    value=json.loads(Path(path).read_text(encoding='utf-8'))
    if value.get('scope')!='completed_prepare_only' or value.get('prepare_exit_code')!=0 or value.get('parent_working_tree_clean')is not True:
        raise ValueError('completed clean-source prepare receipt required; not full CPU completion')
    location=(ROOT/value['samples_path']).resolve()
    if not location.is_relative_to((ROOT/'data/processed').resolve())or artifacts(location)!=value['artifacts_sha256']:raise ValueError('sample receipt artifact mismatch')
    if value['protocol']!=json.loads((ROOT/'configs/completion.json').read_text()):raise ValueError('sample protocol differs')
    samples=json.loads((location/'samples.json').read_text())
    if samples.get('decoded_frames')!=55000 or samples.get('sampled_frames')!=250 or samples.get('frame_ids')!=[0,274,549,824,1099]:raise ValueError('sample scope differs')
    return value


def checked_cpu_resume_receipt(path):
    value=json.loads(Path(path).read_text(encoding='utf-8'))
    if value.get('scope')!='completed_cpu_stages_from_failed_parent'or value.get('parent_status')!='failed'or value.get('failed_stage')!='geometry'or value.get('parent_working_tree_clean')is not True or value.get('parent_source_unchanged')is not True:
        raise ValueError('explicit failed-parent completed-stage receipt required')
    if set(value.get('outputs',{}))!={'samples','perception','tracking'}or set(value.get('inherited_steps',{}))!={'prepare','perception','tracking'}:
        raise ValueError('exact three completed stages required for geometry-only resume')
    if value['protocol']!=json.loads((ROOT/'configs/completion.json').read_text()):raise ValueError('CPU resume frozen protocol differs')
    for step in value['inherited_steps'].values():
        if step.get('exit_code')!=0 or step.get('passed')is not True:raise ValueError('cannot inherit a failed visual stage')
    for info in value['outputs'].values():
        location=(ROOT/info['path']).resolve()
        if not location.is_relative_to((ROOT/'data/processed').resolve())or artifacts(location)!=info['artifacts_sha256']:raise ValueError('inherited CPU output missing or changed')
    return value


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=('cpu','cpu_resume','vlm','vlm_raw','analysis','signal'),required=True)
    parser.add_argument('--input-run',type=Path)
    parser.add_argument('--sample-receipt',type=Path)
    parser.add_argument('--cpu-resume-receipt',type=Path)
    parser.add_argument('--vlm-run',type=Path)
    parser.add_argument('--vlm-python',type=Path)
    parser.add_argument('--timeout-seconds',type=int,default=14400)
    parser.add_argument('--allow-dirty',action='store_true')
    args=parser.parse_args()
    if not 60<=args.timeout_seconds<=28800:parser.error('bounded per-step timeout 60..28800 required')
    if args.phase=='vlm'and(not args.input_run or not args.vlm_python):parser.error('VLM needs exact CPU input run and explicit GPU interpreter')
    if args.phase=='vlm_raw'and(not args.sample_receipt or not args.vlm_python):parser.error('VLM-only phase needs a completed sample receipt and GPU interpreter')
    if args.phase=='analysis'and(not args.input_run or not args.vlm_run):parser.error('analysis needs completed CPU and VLM runs')
    if args.phase=='cpu_resume'and not args.cpu_resume_receipt:parser.error('CPU geometry-only resume requires explicit failed-parent stage receipt')
    clean=not bool(git('status','--porcelain=v1','--untracked-files=all'))
    if not clean and not args.allow_dirty:parser.error('commit source or use a clean checkout before formal recording')
    input_record=checked_input_run(args.input_run)if args.phase in('vlm','analysis')else None
    sample_receipt=checked_sample_receipt(args.sample_receipt)if args.phase=='vlm_raw'else None
    vlm_record=checked_vlm_run(args.vlm_run)if args.phase=='analysis'else None
    resume=checked_cpu_resume_receipt(args.cpu_resume_receipt)if args.phase=='cpu_resume'else None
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
    if args.phase=='signal':
        record['signal_protocol']=json.loads((ROOT/'configs/signal_segmentation.json').read_text(encoding='utf-8'))
        record['scope']='50 complete native state time series: automatic gripper-change/joint-speed boundary candidates; not semantic action truth'
    if resume:
        record['cpu_resume_input']={**resume,'receipt_sha256':hashlib.sha256(args.cpu_resume_receipt.read_bytes()).hexdigest()}
        record['scope']='Geometry-only recovery; prepare/perception/tracking artifacts inherited from explicitly failed parent with original code/log hashes; original model stages are not rerun'
    if input_record:
        record['cpu_input']={'run_id':input_record['run_id'],'code_commit':input_record['code_commit'],
            'run_sha256':hashlib.sha256(args.input_run.read_bytes()).hexdigest(),
            'source_manifest_sha256':hashlib.sha256((args.input_run.parent/'source_manifest.json').read_bytes()).hexdigest(),
            'artifacts':input_record['outputs']}
    if sample_receipt:
        record['sample_input']={**sample_receipt,'receipt_sha256':hashlib.sha256(args.sample_receipt.read_bytes()).hexdigest()}
    if vlm_record:
        record['vlm_input']={'run_id':vlm_record['run_id'],'code_commit':vlm_record['code_commit'],'run_sha256':hashlib.sha256(args.vlm_run.read_bytes()).hexdigest(),'artifacts':vlm_record['outputs']}
        cpu_sample=input_record['outputs']['samples']['artifacts_sha256']
        if cpu_sample!=vlm_record['sample_input']['artifacts_sha256']:raise ValueError('CPU and VLM used different sampled RGB bytes')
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
        if args.phase=='cpu_resume':
            step('tests',[sys.executable,'-B','-m','unittest','discover','-s','tests','-p','test_*.py','-v'])
            for name,info in resume['outputs'].items():
                output(name,ROOT/info['path'],name!='samples')
                record['outputs'][name]['inherited_from']={'run_id':resume['parent_run_id'],'code_commit':resume['parent_code_commit'],'not_regenerated_by_this_run':True}
            geometry=base/'geometry'
            step('geometry',[sys.executable,'-B','scripts/run_geometry_completion.py','--output',geometry]);output('geometry',geometry)
            if checked_cpu_resume_receipt(args.cpu_resume_receipt)!=resume:raise ValueError('CPU resume receipt changed during geometry')
        elif args.phase=='cpu':
            step('tests',[sys.executable,'-B','-m','unittest','discover','-s','tests','-p','test_*.py','-v'])
            step('scaffold',[sys.executable,'-B','scripts/check_scaffold.py'])
            sample=base/'samples'
            step('prepare',[sys.executable,'-B','scripts/prepare_coffee.py','--output',sample]);output('samples',sample,False)
            perception=base/'perception';tracking=base/'tracking';geometry=base/'geometry'
            step('perception',[sys.executable,'-B','scripts/run_coffee_vision.py','--stage','perception','--samples-dir',sample,'--output',perception]);output('perception',perception)
            step('tracking',[sys.executable,'-B','scripts/run_coffee_vision.py','--stage','tracking','--samples-dir',sample,'--perception-dir',perception,'--output',tracking]);output('tracking',tracking)
            step('geometry',[sys.executable,'-B','scripts/run_geometry_completion.py','--output',geometry]);output('geometry',geometry)
        elif args.phase=='signal':
            step('tests',[sys.executable,'-B','-m','unittest','discover','-s','tests','-p','test_*.py','-v'])
            signal=base/'signal'
            step('signal',[sys.executable,'-B','scripts/run_signal_segmentation.py','--output',signal]);output('signal',signal)
        elif args.phase=='vlm_raw':
            sample=ROOT/sample_receipt['samples_path'];vlm=base/'vlm'
            step('tests',[sys.executable,'-B','-m','unittest','discover','-s','tests','-p','test_*.py','-v'])
            step('vlm_environment',[args.vlm_python,'-m','pip','list','--format=json'])
            step('vlm',[args.vlm_python,'-B','scripts/run_coffee_vlm.py','--samples-dir',sample,'--output',vlm,'--device','cuda']);output('vlm',vlm)
            if checked_sample_receipt(args.sample_receipt)!=sample_receipt:raise ValueError('sample receipt changed during VLM phase')
        else:
            sample=ROOT/input_record['outputs']['samples']['path'];perception=ROOT/input_record['outputs']['perception']['path'];tracking=ROOT/input_record['outputs']['tracking']['path']
            vlm=base/'vlm';analysis=base/'analysis'
            if args.phase=='vlm':
                step('vlm_environment',[args.vlm_python,'-m','pip','list','--format=json'])
                step('vlm',[args.vlm_python,'-B','scripts/run_coffee_vlm.py','--samples-dir',sample,'--output',vlm,'--device','cuda']);output('vlm',vlm)
            else:vlm=ROOT/vlm_record['outputs']['vlm']['path']
            step('analysis',[sys.executable,'-B','scripts/analyze_coffee.py','--samples-dir',sample,'--perception-dir',perception,'--tracking-dir',tracking,'--vlm-dir',vlm,'--output',analysis]);output('analysis',analysis)
            if checked_input_run(args.input_run)!=input_record:raise ValueError('CPU run changed during VLM phase')
            if vlm_record and checked_vlm_run(args.vlm_run)!=vlm_record:raise ValueError('VLM run changed during analysis')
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
