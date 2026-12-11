"""Check the final Day5 documentation/publication staging; preserve actual output."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import json
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    record = {'started_at':datetime.now(timezone.utc).isoformat(), 'checks':[], 'status':'running',
              'command':[sys.executable,*sys.argv], 'cwd':str(Path.cwd()),
              'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    def require(name, passed, **details):
        record['checks'].append({'name':name,'passed':bool(passed),**details})
        if not passed: raise ValueError(name)
    try:
        run = json.loads(a.run.read_text(encoding='utf-8'))
        require('formal_identity', run['status']=='completed' and run['exit_code']==0
            and run['working_tree_clean'] and run['source_unchanged_during_run'], code_commit=run['code_commit'])
        audit_path = ROOT/'reports/runs/day5-evidence-audit/formal-v1/audit_result.json'
        audit = json.loads(audit_path.read_text(encoding='utf-8'))
        require('independent_audit_matches_formal_run', audit['status']=='completed' and audit['exit_code']==0
            and audit['formal_run_sha256']==hashlib.sha256(a.run.read_bytes()).hexdigest()
            and len(audit['checks'])==11 and all(c['status']=='passed' for c in audit['checks']),
            audit_sha256=hashlib.sha256(audit_path.read_bytes()).hexdigest(),checks=len(audit['checks']))
        tracked = subprocess.check_output(['git','ls-tree','-r','--name-only',run['code_commit']],cwd=ROOT).decode().splitlines()
        inputs = [n for n in tracked if not n.startswith(('docs/','reports/')) and not n.lower().endswith('.md')]
        changed = [n for n in inputs if subprocess.check_output(['git','show',run['code_commit']+':'+n],cwd=ROOT) != (ROOT/n).read_bytes()]
        require('execution_inputs_unchanged_since_A', bool(inputs) and not changed,
                files_checked=len(inputs), differences=changed)
        for name, command in [('scaffold',[sys.executable,'scripts/check_scaffold.py']),
                ('staged_whitespace',['git','diff','--cached','--check'])]:
            completed = subprocess.run(command,cwd=ROOT,capture_output=True,timeout=60)
            (a.output/(name+'.stdout.txt')).write_bytes(completed.stdout)
            (a.output/(name+'.stderr.txt')).write_bytes(completed.stderr)
            require(name, completed.returncode==0,command=command,exit_code=completed.returncode)
        names = subprocess.check_output(['git','diff','--cached','--name-only','--diff-filter=ACMR','-z'],cwd=ROOT).decode().split('\0')
        names = [n for n in names if n]
        pattern = re.compile(rb'(?:ghp_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----)')
        blocked=[]; secrets=[]; differences=[]; total=0
        for name in names:
            raw=subprocess.check_output(['git','show',':'+name],cwd=ROOT)
            total+=len(raw)
            if (name.startswith(('data/raw/','data/processed/','checkpoints/','.venv/','artifacts/'))
                    or Path(name).suffix.lower() in ('.npy','.npz','.mp4','.safetensors','.pth','.pt')
                    or (Path(name).name.startswith('.env') and Path(name).name!='.env.example')): blocked.append(name)
            if pattern.search(raw): secrets.append(name)
            if raw != (ROOT/name).read_bytes(): differences.append(name)
        require('publication_scope_and_bytes',bool(names) and not(blocked or secrets or differences),
                files_checked=len(names),staged_bytes=total,blocked_paths=blocked,credential_matches=secrets,index_differences=differences)
        directory=a.run.parent
        source=json.loads((directory/'source.summary.json').read_text(encoding='utf-8'))
        def safe(value):
            if isinstance(value,dict):
                return not (set(value)&{'frame_records','pixel_values','predicted_depth','points_xyz_m','original_png','mask'}) and all(safe(v) for v in value.values())
            if isinstance(value,list): return all(safe(v) for v in value)
            return True
        require('public_source_contains_aggregate_data',safe(source) and source['source_metric_depth_accuracy'] is None
                and source['metric_point_clouds_produced']==0 and source['human_review_status']=='pending')
        record.update(status='completed',exit_code=0)
    except Exception as exc:
        record.update(status='failed',exit_code=1,error={'type':type(exc).__name__,'message':str(exc)})
    record['finished_at']=datetime.now(timezone.utc).isoformat()
    (a.output/'run.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(record,indent=2))
    return record['exit_code']


if __name__=='__main__':raise SystemExit(main())
