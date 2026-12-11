"""Execute one formal phase in a new GitHub checkout with verified cache reuse.

This deliberately reuses explicitly recorded interpreter environments. It does
not claim a newly installed environment or newly downloaded model/data bytes.
"""
from __future__ import annotations
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from record_run import ROOT,ZONE,now,git,write_json,artifacts
from bounded_process import run_owned


def sha(path):
    result=hashlib.sha256()
    with Path(path).open('rb')as stream:
        while block:=stream.read(1024*1024):result.update(block)
    return result.hexdigest()


def copy_checked_file(source,destination):
    if destination.exists():raise FileExistsError('copy destination already exists')
    before=sha(source);destination.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(source,destination)
    if sha(destination)!=before or sha(source)!=before:raise RuntimeError('cache bytes changed while copying')
    return {'size_bytes':source.stat().st_size,'sha256':before,'origin':'existing locally downloaded cache; copied and verified'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=('cpu','vlm'),required=True)
    parser.add_argument('--code-commit',required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--input-run',type=Path)
    parser.add_argument('--vlm-python',type=Path)
    args=parser.parse_args()
    if not re.fullmatch('[a-f0-9]{40}',args.code_commit):parser.error('full code commit required')
    if args.phase=='vlm'and(not args.input_run or not args.vlm_python):parser.error('VLM requires completed CPU run and GPU interpreter')
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    clone=ROOT/'artifacts'/datetime.now(ZONE).strftime('completion-'+args.phase+'-clone-%Y%m%dT%H%M%S%f')
    record={'status':'running','started_at':now(),'phase':args.phase,'code_commit':args.code_commit,
        'clone_path':str(clone),'orchestrator_sha256':sha(__file__),'steps':[],'asset_copies':{},
        'fresh_code_checkout':False,'fresh_environment':False,'fresh_data_download':False,'fresh_model_download':False,
        'environment_policy':'reuse explicit existing hash-locked interpreter environments; record versions and verify pinned backends',
        'cache_policy':'copy fixed manifest files only, verify source/destination SHA and official source identities before inference'}
    (out/'verify_completion_clone.executed.py').write_bytes(Path(__file__).read_bytes())
    write_json(out/'run.json',record);started=time.monotonic()

    def step(name,command,cwd,timeout=600):
        entry={'name':name,'command':[str(x)for x in command],'cwd':str(cwd),'started_at':now(),'timeout_seconds':timeout}
        clock=time.monotonic();record['active_step']=name;write_json(out/'run.json',record)
        with (out/(name+'.stdout.txt')).open('xb')as stdout,(out/(name+'.stderr.txt')).open('xb')as stderr:
            execution=run_owned(entry['command'],cwd=cwd,stdout=stdout,stderr=stderr,timeout=timeout)
            entry['exit_code']=execution['exit_code'];entry['process_ownership']=execution
            if execution['timed_out']:stderr.write(b'\ncompletion clone: owned process tree timeout and cleanup.\n')
        entry.update(finished_at=now(),elapsed_seconds=time.monotonic()-clock,
            stdout_sha256=sha(out/(name+'.stdout.txt')),stderr_sha256=sha(out/(name+'.stderr.txt')))
        record['steps'].append(entry);record.pop('active_step',None);write_json(out/'run.json',record)
        if entry['exit_code']:raise RuntimeError(name+' failed; original streams preserved')

    formal=None
    try:
        step('clone',['git','clone','--no-checkout',git('remote','get-url','origin'),clone],ROOT)
        step('checkout',['git','checkout','--detach',args.code_commit],clone)
        head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=clone,text=True).strip()
        if head!=args.code_commit:raise RuntimeError('clone identity mismatch')
        record['fresh_code_checkout']=True
        step('cpu_environment',[sys.executable,'-m','pip','list','--format=json'],clone)
        step('cpu_dependency_check',[sys.executable,'-m','pip','check'],clone)
        manifest=json.loads((clone/'data/manifests/completion_assets.json').read_text())
        resources=('coffee','tudl','grounding','dinov2')if args.phase=='cpu'else('coffee','qwen_vl')
        for name in resources:
            info=manifest['resources'][name]
            for entry in info['files']:
                relative=Path(info['directory'])/entry['path']
                record['asset_copies'][relative.as_posix()]=copy_checked_file(ROOT/relative,clone/relative)
                write_json(out/'run.json',record)
        if args.phase=='cpu':
            for manifest_name,folder in (('sam2_model.json','sam2-tiny'),('depth_model.json','depth-anything-v2-small')):
                fixed=json.loads((clone/'data/manifests'/manifest_name).read_text())
                for entry in fixed['files']:
                    relative=Path('checkpoints')/folder/entry['path']
                    copied=copy_checked_file(ROOT/relative,clone/relative)
                    if copied['sha256']!=entry['sha256']or copied['size_bytes']!=entry['size_bytes']:raise ValueError('legacy model does not match fixed official manifest')
                    record['asset_copies'][relative.as_posix()]=copied
        verify_code="import sys,json;sys.path.insert(0,'src');from embodied_data.completion_assets import verify_resource;print(json.dumps({name:verify_resource(name) for name in "+repr(resources)+"}))"
        step('official_asset_verification',[sys.executable,'-B','-c',verify_code],clone)
        command=[sys.executable,'-B','scripts/record_completion.py','--phase',args.phase]
        if args.phase=='vlm':
            cpu=json.loads(args.input_run.read_text(encoding='utf-8'))
            if cpu.get('status')!='completed'or cpu.get('phase')!='cpu'or cpu.get('exit_code')!=0:raise ValueError('completed CPU run required')
            reference_relative=Path('data/processed/completion-input-receipts')/cpu['run_id']
            copy_checked_file(args.input_run,clone/reference_relative/'run.json')
            copy_checked_file(args.input_run.parent/'source_manifest.json',clone/reference_relative/'source_manifest.json')
            record['cpu_input']={'run_id':cpu['run_id'],'run_sha256':sha(args.input_run),'code_commit':cpu['code_commit']}
            for info in cpu['outputs'].values():
                relative=Path(info['path'])
                if not (ROOT/relative).resolve().is_relative_to((ROOT/'data/processed').resolve()):raise ValueError('CPU artifacts escaped local output')
                if artifacts(ROOT/relative)!=info['artifacts_sha256']:raise ValueError('CPU artifacts changed')
                shutil.copytree(ROOT/relative,clone/relative)
                if artifacts(clone/relative)!=info['artifacts_sha256']:raise ValueError('CPU copied artifacts differ')
            command+=['--input-run',clone/reference_relative/'run.json','--vlm-python',args.vlm_python.resolve()]
            step('vlm_dependency_check',[args.vlm_python.resolve(),'-m','pip','check'],clone)
        status=subprocess.check_output(['git','status','--porcelain=v1','--untracked-files=all'],cwd=clone)
        (out/'before_formal_git_status.txt').write_bytes(status)
        record['clean_before_formal_run']=not bool(status.strip())
        if status.strip():raise RuntimeError('new checkout is not clean before recording')
        old=set((clone/'reports/runs').glob('*completion-*'))
        try:step('formal',command,clone,86400)
        finally:
            new=set((clone/'reports/runs').glob('*completion-*'))-old
            if len(new)==1:
                formal=new.pop();destination=ROOT/'reports/runs'/formal.name
                shutil.copytree(formal,destination)
                record['formal_run']=formal.name
                record['formal_report_copy_identical']=artifacts(formal)==artifacts(destination)
                if not record['formal_report_copy_identical']:raise RuntimeError('formal report transfer differs')
        if formal is None:raise RuntimeError('formal recorder did not create exactly one receipt')
        value=json.loads((formal/'run.json').read_text())
        if value.get('status')!='completed'or value.get('exit_code')!=0 or value.get('working_tree_clean')is not True or value.get('source_unchanged_during_run')is not True or value.get('code_commit')!=args.code_commit:
            raise RuntimeError('formal phase identity/completion checks failed')
        record['output_copies']={}
        for name,info in value['outputs'].items():
            relative=Path(info['path'])
            if artifacts(clone/relative)!=info['artifacts_sha256']:raise RuntimeError('formal outputs changed')
            shutil.copytree(clone/relative,ROOT/relative)
            equal=artifacts(ROOT/relative)==info['artifacts_sha256']
            record['output_copies'][name]={'files':len(info['artifacts_sha256']),'all_bytes_identical':equal}
            if not equal:raise RuntimeError('local artifact copy differs')
        tracked=subprocess.check_output(['git','diff','--name-only','HEAD'],cwd=clone)
        untracked=subprocess.check_output(['git','ls-files','--others','--exclude-standard'],cwd=clone,text=True).splitlines()
        record['source_unchanged_after_run']=not tracked.strip()and all(name.startswith('reports/')for name in untracked)
        record['after_run_note']='New reports are untracked evidence; the entire tree is not claimed clean after recording.'
        if not record['source_unchanged_after_run']:raise RuntimeError('source changed in formal checkout')
        record.update(status='completed',exit_code=0)
    except Exception as error:record.update(status='failed',exit_code=1,error={'type':type(error).__name__,'message':str(error)})
    record.update(finished_at=now(),elapsed_seconds=time.monotonic()-started)
    write_json(out/'run.json',record);print(json.dumps({'record':str(out/'run.json'),'status':record['status'],'phase':args.phase}),flush=True)
    return record['exit_code']


if __name__=='__main__':raise SystemExit(main())
