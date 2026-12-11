"""Actual staged-source byte and public-boundary check; no credential values printed."""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
ROOT=Path(__file__).resolve().parents[3]
def git(*args):return subprocess.check_output(['git',*args],cwd=ROOT)
names=[n for n in git('diff','--cached','--name-only','-z').decode().split('\0')if n]
tracked=[n for n in git('ls-files','-z').decode().split('\0')if n]
patterns={
 'private_key':rb'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----',
 'hf_token':rb'hf_[A-Za-z0-9]{25,}',
 'github_token':rb'(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,})',
 'openai_token':rb'sk-(?:proj-)?[A-Za-z0-9_-]{35,}',
 'credential_url':rb'https?://[^\s/:]+:[^\s/@]+@'}
files=[];matches=[]
for name in names:
    raw=git('show',':'+name);disk=(ROOT/name).read_bytes()
    files.append({'path':name,'size_bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest(),'index_matches_disk':raw==disk})
    for label,pattern in patterns.items():
        if re.search(pattern,raw):matches.append({'path':name,'pattern':label})
blocked=[name for name in tracked if name.startswith(('.venv/','.venv-vlm/','checkpoints/','artifacts/','data/raw/','data/processed/'))]
record={'checked_at':datetime.now(timezone.utc).isoformat(),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    'files':files,'staged_files':len(files),'staged_bytes':sum(f['size_bytes']for f in files),
    'large_over_10MB':[f['path']for f in files if f['size_bytes']>10*1024*1024],'credential_pattern_matches':matches,
    'unexpected_tracked_asset_paths':blocked,'all_index_bytes_match':all(f['index_matches_disk']for f in files)}
record['passed']=record['all_index_bytes_match']and not(matches or blocked or record['large_over_10MB'])
path=Path(__file__).parent/'code-A5-preflight.json'
with path.open('x',encoding='utf-8')as stream:stream.write(json.dumps(record,indent=2)+'\n')
print(json.dumps({k:v for k,v in record.items()if k!='files'}));raise SystemExit(0 if record['passed']else 1)
