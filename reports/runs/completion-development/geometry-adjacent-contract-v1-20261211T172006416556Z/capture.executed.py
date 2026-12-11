"""Capture new development/audit commands with owned timeout and script snapshots."""
from datetime import datetime,timezone
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'scripts'))
from bounded_process import run_owned

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb')as stream:
        while block:=stream.read(1024*1024):h.update(block)
    return h.hexdigest()
def inventory():
    return {p.relative_to(ROOT).as_posix():sha(p)for pattern in ('src/**/*.py','scripts/*.py','tests/*.py','configs/*.json','data/manifests/*.json','requirements/*.txt')for p in ROOT.glob(pattern)}
parser=argparse.ArgumentParser();parser.add_argument('--name',required=True);parser.add_argument('--timeout',type=int,default=600);parser.add_argument('command',nargs=argparse.REMAINDER);args=parser.parse_args()
command=args.command[1:]if args.command[:1]==['--']else args.command
if not args.name.replace('-','').replace('_','').isalnum()or not 1<=args.timeout<=28800 or not command:parser.error('bounded command/name required')
out=ROOT/'reports/runs/completion-development'/(args.name+'-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'));out.mkdir(parents=True,exist_ok=False)
before=inventory()
for name in before:
    target=out/'source_snapshot'/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes((ROOT/name).read_bytes())
inputs={}
for argument in command:
    source=(ROOT/argument).resolve()
    if source.is_relative_to(ROOT)and source.is_file()and source.suffix=='.py':
        name=source.relative_to(ROOT).as_posix();inputs[name]=sha(source);target=out/'command_input_snapshots'/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(source.read_bytes())
(out/'capture.executed.py').write_bytes(Path(__file__).read_bytes())
git=lambda *args:subprocess.check_output(['git',*args],cwd=ROOT,text=True).strip()
record={'status':'running','role':'development or independent evidence audit; not a formal clean model run','started_at':datetime.now(timezone.utc).isoformat(),
    'command':command,'cwd':str(ROOT),'head':git('rev-parse','HEAD'),'working_tree_clean':not bool(git('status','--porcelain')),
    'source_before':before,'command_input_hashes':inputs,'timeout_seconds':args.timeout,'python_launcher':sys.version}
(out/'run.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8');started=time.monotonic()
try:
    with (out/'stdout.txt').open('xb')as stdout,(out/'stderr.txt').open('xb')as stderr:
        execution=run_owned(command,cwd=ROOT,stdout=stdout,stderr=stderr,timeout=args.timeout)
    record.update(process_ownership=execution,exit_code=execution['exit_code'])
except Exception as error:record.update(exit_code=1,error={'type':type(error).__name__,'message':str(error)})
record.update(status='completed'if record['exit_code']==0 else'failed',finished_at=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-started,
    source_after=inventory(),source_unchanged=inventory()==before,command_inputs_unchanged=all(sha(ROOT/name)==value for name,value in inputs.items()),
    streams={name:sha(out/name)for name in ('stdout.txt','stderr.txt')if(out/name).is_file()})
(out/'run.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8');print(json.dumps({'record':str(out/'run.json'),'status':record['status'],'exit_code':record['exit_code']}),flush=True)
raise SystemExit(record['exit_code'])
