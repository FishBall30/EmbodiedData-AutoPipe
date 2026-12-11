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


def prepare_cpu_resume(parent_path,parent_clone,clone,out):
    """Import passed stages only; retain the immutable failed parent and streams."""
    parent_path=Path(parent_path).resolve();parent_clone=Path(parent_clone).resolve()
    if not parent_clone.is_relative_to(ROOT/'artifacts'):raise ValueError('parent clone must remain in owned artifacts')
    raw=parent_path.read_bytes();parent=json.loads(raw)
    if parent.get('status')!='failed'or parent.get('phase')!='cpu'or parent.get('working_tree_clean')is not True or parent.get('source_unchanged_during_run')is not True or set(parent.get('outputs',{}))!={'samples','perception','tracking'}:
        raise ValueError('only unchanged clean CPU parent with completed visual stages can resume geometry')
    expected=('tests','scaffold','prepare','perception','tracking','geometry')
    if [s['name']for s in parent['steps']]!=list(expected):raise ValueError('parent stage sequence differs')
    if any(s['exit_code']!=0 or not s['passed']for s in parent['steps'][:-1])or parent['steps'][-1]['exit_code']==0 or parent['steps'][-1]['passed']:raise ValueError('parent must fail only its geometry stage')
    if (parent_clone/'reports/runs'/parent['run_id']/'run.json').read_bytes()!=raw:raise ValueError('failed parent receipt differs from original clone')
    if subprocess.check_output(['git','rev-parse','HEAD'],cwd=parent_clone,text=True).strip()!=parent['code_commit']:raise ValueError('parent clone HEAD changed')
    source_manifest=json.loads((parent_path.parent/'source_manifest.json').read_text())
    for name,digest in source_manifest.items():
        blob=subprocess.check_output(['git','show',parent['code_commit']+':'+name],cwd=parent_clone)
        if hashlib.sha256(blob).hexdigest()!=digest or sha(parent_clone/name)!=digest:raise ValueError('completed parent source identity differs')
    for step in parent['steps']:
        for stream in ('stdout','stderr'):
            if sha(parent_path.parent/step[stream+'_path'])!=step[stream+'_sha256']:raise ValueError('failed parent original stream changed')
    shutil.copytree(parent_path.parent,out/'failed-parent-run')
    if artifacts(parent_path.parent)!=artifacts(out/'failed-parent-run'):raise ValueError('failed parent report copy differs')
    for info in parent['outputs'].values():
        relative=Path(info['path'])
        if relative.is_absolute()or '..'in relative.parts:raise ValueError('inherited output needs a safe repository-relative path')
        source=(parent_clone/relative).resolve()
        if not source.is_relative_to(parent_clone/'data/processed')or artifacts(source)!=info['artifacts_sha256']:raise ValueError('completed inherited output changed')
        shutil.copytree(source,clone/relative)
        if artifacts(clone/relative)!=info['artifacts_sha256']:raise ValueError('inherited output copy differs')
    receipt={'scope':'completed_cpu_stages_from_failed_parent','parent_run_id':parent['run_id'],'parent_code_commit':parent['code_commit'],
        'parent_status':'failed','failed_stage':'geometry','parent_working_tree_clean':True,'parent_source_unchanged':True,
        'parent_run_sha256':hashlib.sha256(raw).hexdigest(),'parent_source_manifest_sha256':sha(parent_path.parent/'source_manifest.json'),
        'inherited_steps':{s['name']:s for s in parent['steps']if s['name']in('prepare','perception','tracking')},
        'outputs':parent['outputs'],'protocol':parent['protocol'],
        'note':'The old run remains failed. These three successful stage outputs keep their original A1 provenance; only geometry is newly executed.'}
    write_json(out/'cpu-resume-input.json',receipt)
    destination=clone/'data/processed/completion-input-receipts/cpu-resume-input.json';destination.parent.mkdir(parents=True,exist_ok=True);write_json(destination,receipt)
    return destination,receipt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=('cpu','cpu_resume','vlm','vlm_raw','analysis','signal'),required=True)
    parser.add_argument('--code-commit',required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--input-run',type=Path)
    parser.add_argument('--sample-run',type=Path,help='CPU run may still be running; only its completed prepare output is consumed')
    parser.add_argument('--vlm-run',type=Path)
    parser.add_argument('--vlm-python',type=Path)
    parser.add_argument('--resume-run',type=Path)
    parser.add_argument('--resume-clone',type=Path)
    args=parser.parse_args()
    if not re.fullmatch('[a-f0-9]{40}',args.code_commit):parser.error('full code commit required')
    if args.phase=='vlm'and(not args.input_run or not args.vlm_python):parser.error('VLM requires completed CPU run and GPU interpreter')
    if args.phase=='vlm_raw'and(not args.sample_run or not args.vlm_python):parser.error('VLM-only requires CPU prepare run and GPU interpreter')
    if args.phase=='analysis'and(not args.input_run or not args.vlm_run):parser.error('analysis requires completed CPU and VLM runs')
    if args.phase=='cpu_resume'and(not args.resume_run or not args.resume_clone):parser.error('geometry-only resume requires failed parent receipt and retained original clone')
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
        resources=('coffee','tudl','grounding','dinov2')if args.phase=='cpu'else('coffee','tudl')if args.phase=='cpu_resume'else('coffee',)if args.phase in('analysis','signal')else('coffee','qwen_vl')
        for name in resources:
            info=manifest['resources'][name]
            for entry in info['files']:
                relative=Path(info['directory'])/entry['path']
                record['asset_copies'][relative.as_posix()]=copy_checked_file(ROOT/relative,clone/relative)
                write_json(out/'run.json',record)
        if args.phase in('cpu','cpu_resume'):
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
        if args.phase=='cpu_resume':
            receipt_path,receipt=prepare_cpu_resume(args.resume_run,args.resume_clone,clone,out)
            record['cpu_resume_input']=receipt
            command+=['--cpu-resume-receipt',receipt_path]
        if args.phase in('vlm','analysis'):
            cpu=json.loads(args.input_run.read_text(encoding='utf-8'))
            if cpu.get('status')!='completed'or cpu.get('phase')not in('cpu','cpu_resume')or cpu.get('exit_code')!=0:raise ValueError('completed CPU run required')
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
            command+=['--input-run',clone/reference_relative/'run.json']
            if args.phase=='vlm':command+=['--vlm-python',args.vlm_python.resolve()]
        if args.phase=='vlm_raw':
            cpu_path=args.sample_run.resolve();cpu_snapshot=cpu_path.read_bytes();cpu=json.loads(cpu_snapshot);cpu_root=cpu_path.parents[3]
            prepare=next((s for s in cpu.get('steps',[])if s.get('name')=='prepare'),None)
            if cpu.get('phase')!='cpu'or cpu.get('working_tree_clean')is not True or not prepare or prepare.get('exit_code')!=0 or prepare.get('passed')is not True or 'samples'not in cpu.get('outputs',{}):raise ValueError('completed clean-source prepare stage required')
            source_manifest=json.loads((cpu_path.parent/'source_manifest.json').read_text())
            if subprocess.check_output(['git','rev-parse','HEAD'],cwd=cpu_root,text=True).strip()!=cpu['code_commit']:raise ValueError('CPU checkout identity changed')
            for name,digest in source_manifest.items():
                committed=subprocess.check_output(['git','show',cpu['code_commit']+':'+name],cwd=cpu_root)
                if hashlib.sha256(committed).hexdigest()!=digest or sha(cpu_root/name)!=digest:raise ValueError('CPU prepare source identity differs')
            info=cpu['outputs']['samples'];source=(cpu_root/info['path']).resolve()
            if not source.is_relative_to((cpu_root/'data/processed').resolve())or artifacts(source)!=info['artifacts_sha256']:raise ValueError('prepared sample bytes changed')
            relative=Path('data/processed')/('sample-input-'+cpu['run_id'])/'samples'
            shutil.copytree(source,clone/relative)
            if artifacts(clone/relative)!=info['artifacts_sha256']:raise ValueError('copied sample bytes differ')
            receipt={'scope':'completed_prepare_only','parent_run_id':cpu['run_id'],'parent_code_commit':cpu['code_commit'],
                'parent_status_at_snapshot':cpu['status'],'parent_working_tree_clean':cpu['working_tree_clean'],'prepare_exit_code':prepare['exit_code'],
                'prepare_step':prepare,'parent_run_snapshot_sha256':hashlib.sha256(cpu_snapshot).hexdigest(),'source_manifest_sha256':sha(cpu_path.parent/'source_manifest.json'),
                'samples_path':relative.as_posix(),'artifacts_sha256':info['artifacts_sha256'],'protocol':cpu['protocol'],
                'note':'This receipt proves completed preparation only; it does not claim the full CPU run is complete.'}
            write_json(out/'sample-input.json',receipt)
            ref=clone/'data/processed/completion-input-receipts/sample-input.json';ref.parent.mkdir(parents=True,exist_ok=True);write_json(ref,receipt)
            (out/'cpu-parent-run.snapshot.json').write_bytes(cpu_snapshot)
            # The parent run is mutable while perception/tracking run. The snapshot
            # is identified by its own bytes, never by a later parent state.
            receipt['parent_run_snapshot_sha256']=sha(out/'cpu-parent-run.snapshot.json')
            write_json(out/'sample-input.json',receipt);write_json(ref,receipt)
            command+=['--sample-receipt',ref,'--vlm-python',args.vlm_python.resolve()]
            record['sample_input']=receipt
        if args.phase=='analysis':
            value=json.loads(args.vlm_run.read_text())
            if value.get('status')!='completed'or value.get('phase')!='vlm_raw'or value.get('exit_code')!=0:raise ValueError('completed VLM-only run required')
            ref=Path('data/processed/completion-input-receipts')/value['run_id']
            copy_checked_file(args.vlm_run,clone/ref/'run.json')
            for info in value['outputs'].values():
                relative=Path(info['path'])
                if not (ROOT/relative).resolve().is_relative_to((ROOT/'data/processed').resolve())or artifacts(ROOT/relative)!=info['artifacts_sha256']:raise ValueError('VLM input bytes differ')
                shutil.copytree(ROOT/relative,clone/relative)
                if artifacts(clone/relative)!=info['artifacts_sha256']:raise ValueError('VLM copied bytes differ')
            command+=['--vlm-run',clone/ref/'run.json']
        if args.phase in('vlm','vlm_raw'):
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
