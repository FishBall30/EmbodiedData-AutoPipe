"""Capture actual development commands without claiming a clean committed run."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[3]
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def inputs():
    result={}
    for pattern in ('src/**/*.py','scripts/*.py','tests/*.py','configs/*.json','data/manifests/*.json','requirements/*.txt'):
        for path in ROOT.glob(pattern):result[path.relative_to(ROOT).as_posix()]=sha(path)
    return result
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--name',required=True)
    parser.add_argument('--timeout',type=int,default=14400)
    parser.add_argument('command',nargs=argparse.REMAINDER)
    args=parser.parse_args()
    if not args.name.replace('-','').replace('_','').isalnum() or args.timeout<1:parser.error('invalid name/timeout')
    command=args.command[1:] if args.command[:1]==['--'] else args.command
    if not command:parser.error('missing command')
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    directory=ROOT/'reports/runs/completion-development'/(args.name+'-'+stamp)
    directory.mkdir(parents=True,exist_ok=False)
    before=inputs()
    for name in before:
        target=directory/'source_snapshot'/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes((ROOT/name).read_bytes())
    (directory/'capture.executed.py').write_bytes(Path(__file__).read_bytes())
    git=lambda *arguments:subprocess.check_output(['git',*arguments],cwd=ROOT,text=True).strip()
    record={'status':'running','role':'development; not formal committed evidence','started_at':datetime.now(timezone.utc).isoformat(),
            'command':command,'cwd':str(ROOT),'head':git('rev-parse','HEAD'),'working_tree_clean':not bool(git('status','--porcelain')),
            'python_launcher':sys.version,'platform':platform.platform(),'source_before':before}
    path=directory/'run.json'
    path.write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
    started=time.monotonic()
    with (directory/'stdout.txt').open('wb') as stdout,(directory/'stderr.txt').open('wb') as stderr:
        try:code=subprocess.run(command,cwd=ROOT,stdout=stdout,stderr=stderr,timeout=args.timeout,check=False).returncode
        except subprocess.TimeoutExpired:code=124
        except OSError as error:code=125;record['launch_error_type']=type(error).__name__
    after=inputs()
    record.update(status='completed' if code==0 else 'failed',exit_code=code,finished_at=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-started,
                  source_after=after,source_unchanged=before==after,streams={name:sha(directory/name) for name in ('stdout.txt','stderr.txt')})
    path.write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'record':str(path),'status':record['status'],'exit_code':code,'source_unchanged':before==after}),flush=True)
    return code
if __name__=='__main__':raise SystemExit(main())
