"""Fresh GitHub checkout/environment/data/model; rerun tests and compare candidate artifacts."""
import argparse
from datetime import datetime
import json
import re
from pathlib import Path
import subprocess
import sys
from record_run import ROOT, ZONE, now, git, write_json, artifacts


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-run',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--ca-bundle',required=True,type=Path)
    args=parser.parse_args()
    reference=json.loads(args.reference_run.read_text(encoding='utf-8'))
    reference_tests = next((s.get('tests_run', 0) for s in reference.get('steps', []) if s.get('name') == 'tests'), 0)
    if (reference.get('status') != 'completed' or reference.get('working_tree_clean') is not True
            or reference.get('exit_code') != 0 or reference.get('source_unchanged_during_run') is not True
            or not reference.get('outputs') or not set(reference['outputs']) <= {'synthetic', 'source'}
            or type(reference_tests) is not int or reference_tests <= 0):
        parser.error('reference must contain successful tests/outputs and unchanged clean source')
    output=args.output.resolve();output.mkdir(parents=True,exist_ok=False)
    clone=ROOT/'artifacts'/datetime.now(ZONE).strftime('day3-clone-%Y%m%dT%H%M%S%f')
    record={'started_at':now(),'status':'running','code_commit':reference['code_commit'],'reference_run':reference['run_id'],
            'clone_path':str(clone),'steps':[],'matches':{},'fresh_environment':False,'fresh_data':False,'fresh_model':False}
    write_json(output/'run.json',record)
    def execute(name,command,cwd):
        step={'name':name,'command':command,'cwd':str(cwd),'started_at':now()}
        with (output/(name+'.stdout.txt')).open('xb') as out,(output/(name+'.stderr.txt')).open('xb') as err:
            try:step['exit_code']=subprocess.run(command,cwd=cwd,stdout=out,stderr=err,timeout=1800).returncode
            except subprocess.TimeoutExpired:
                step['exit_code']=124;err.write(b'\nclone verifier timeout.\n')
        step['finished_at']=now();record['steps'].append(step);write_json(output/'run.json',record)
        if step['exit_code']:raise RuntimeError(name+' failed; outputs preserved')
    try:
        clone.parent.mkdir(parents=True,exist_ok=True)
        execute('clone',['git','clone','--no-checkout',git('remote','get-url','origin'),str(clone)],ROOT)
        execute('checkout',['git','checkout','--detach',reference['code_commit']],clone)
        if subprocess.check_output(['git','rev-parse','HEAD'],cwd=clone,text=True).strip()!=reference['code_commit']:
            raise ValueError('wrong clone commit')
        execute('venv',[sys.executable,'-m','venv',str(clone/'.venv')],clone)
        python=str(clone/'.venv/Scripts/python.exe');ca=['--ca-bundle',str(args.ca_bundle.resolve())]
        execute('environment',[python,'scripts/setup_day3.py','--output',str(output/'environment'),*ca],clone)
        record['fresh_environment']=True
        if (clone/'data/raw').exists() or (clone/'checkpoints/sam2-tiny').exists():raise ValueError('fresh inputs unexpectedly exist')
        execute('data',[python,'scripts/fetch_dataset.py',*ca],clone);record['fresh_data']=True
        execute('model',[python,'scripts/fetch_model.py','--output',str(output/'model'),*ca],clone);record['fresh_model']=True
        execute('tests',[python,'-m','unittest','discover','-s','tests','-p','test_*.py','-v'],clone)
        match = re.search(r'Ran (\d+) tests? in', (output/'tests.stderr.txt').read_text(encoding='utf-8', errors='replace'))
        record['tests_run'] = int(match.group(1)) if match else 0
        if record['tests_run'] != reference_tests:
            raise ValueError('clone test count differs from the successful reference')
        for mode,info in reference['outputs'].items():
            destination=clone/'data/processed'/('reproduced-'+mode)
            execute(mode,[python,'scripts/run_segmentation.py','--mode',mode,'--output',str(destination)],clone)
            actual=artifacts(destination);expected=info['artifacts_sha256']
            mismatches=sorted(k for k in set(actual)|set(expected) if actual.get(k)!=expected.get(k))
            record['matches'][mode]={'artifacts_compared':len(expected),'all_bytes_identical':not mismatches,
                                     'mismatches':mismatches,'artifacts_sha256':actual}
            if mismatches:raise ValueError('artifact differences in '+mode)
        execute('scaffold',[python,'scripts/check_scaffold.py'],clone)
        record['clone_working_tree_clean']=not bool(subprocess.check_output(['git','status','--porcelain=v1','--untracked-files=all'],cwd=clone).strip())
        if not record['clone_working_tree_clean']:raise ValueError('clone source tree changed')
        record.update(status='completed',exit_code=0)
    except Exception as exc:record.update(status='failed',exit_code=1,error={'type':type(exc).__name__,'message':str(exc)})
    record['finished_at']=now();write_json(output/'run.json',record)
    print(json.dumps({k:v for k,v in record.items() if k!='matches'},indent=2))
    return record['exit_code']


if __name__=='__main__':raise SystemExit(main())
