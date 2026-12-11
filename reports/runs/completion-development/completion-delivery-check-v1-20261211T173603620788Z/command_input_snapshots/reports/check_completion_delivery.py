"""Read-only final document/result linkage and public-boundary checks.

This is a delivery check, not model inference or an independent human review.
Credential-pattern findings list paths only, never matched secret values.
"""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
def read(path): return json.loads((ROOT / path).read_text(encoding='utf-8'))
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def require(condition, message):
    if not condition: raise AssertionError(message)

def main():
    requirement = read('reports/completion_requirement_evidence.json')
    require([r['id'] for r in requirement['requirements']] == [f'EMB-{n:02d}' for n in range(1,12)], 'requirement ID coverage')
    allowed = {'verified','implemented_not_run','local_alternative_verified','blocked_input','human_pending'}
    paths = set()
    for row in requirement['requirements']:
        require(row['status'] in allowed and row['evidence'] and row['limitations'], 'status/evidence/limits contract')
        for item in row['evidence']:
            path = (ROOT / item['path']).resolve()
            require(path.is_relative_to(ROOT) and path.is_file(), 'evidence path missing or escaped')
            paths.add(item['path'])
    audit = read('reports/runs/completion-evidence-audit/formal-v1/result.json')
    require(audit['status'] == 'completed' and len(audit['checks']) == 15 and all(c['passed'] for c in audit['checks']), 'formal audit identity')
    panel = read('reports/completion_pdf_panel.json')
    require(len(panel['pipeline']) == 6 and 2 <= len(panel['metrics']) <= 6 and 1 <= len(panel['charts']) <= 2, 'PDF panel schema')
    for chart in panel['charts']:
        if chart['kind'] == 'image':
            require(sha(ROOT / chart['image_path']) == chart['sha256'], 'public image SHA differs')
        elif chart['kind'] == 'bar':
            require(len(chart['labels']) == len(chart['values']) == 5, 'edit chart coverage')
    require(any('3/50' in x['value'] for x in panel['metrics']), 'VLM failure denominator missing')
    require(any('5/12' in x['value'] and '0/5' in x['value'] for x in panel['metrics']), 'pose exclusion/nonconvergence missing')
    pattern = re.compile(r'(?<!!)\[[^\]]+\]\(([^)]+)\)')
    links_checked = 0
    docs = ['README.md','THIRD_PARTY_NOTICES.md','data/README.md','requirements/README.md','scripts/README.md','tests/README.md',
            'docs/completion_walkthrough.md','docs/completion_scope.md','docs/completion_geometry_recovery.md',
            'docs/completion_model_notes.md','docs/geometry_and_data_ecosystem.md','docs/signal_segmentation_walkthrough.md',
            'docs/day8_day9_algorithms.md','docs/experiments/2026-12-12-completion.md','docs/daily/2026-12-12-completion.md']
    for name in docs:
        text = (ROOT / name).read_text(encoding='utf-8')
        for target in pattern.findall(text):
            if re.match(r'^(https?://|#)',target): continue
            target = target.split('#',1)[0].strip('<>')
            require(((ROOT/name).parent/target).exists(), 'broken local link in '+name+': '+target)
            links_checked += 1
    staged = subprocess.check_output(['git','diff','--cached','--name-only','-z'],cwd=ROOT).decode().split('\0')
    staged = [n for n in staged if n]
    patterns = {
        'private_key': rb'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----',
        'hf_token': rb'hf_[A-Za-z0-9]{25,}',
        'github_token': rb'(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,})',
        'openai_token': rb'sk-(?:proj-)?[A-Za-z0-9_-]{35,}',
        'credential_url': rb'https?://[^\s/:]+:[^\s/@]+@',
        'signed_cloud_url': rb'(?:X-Amz-Signature|X-Goog-Signature|[?&]Signature)=[A-Za-z0-9%_-]{30,}',
    }
    files=[]; findings=[]
    for name in staged:
        raw = subprocess.check_output(['git','show',':'+name],cwd=ROOT)
        require(raw == (ROOT/name).read_bytes(), 'staged bytes differ: '+name)
        require(len(raw)<=10*1024*1024, 'unexpected >10MB public file: '+name)
        require(not name.startswith(('artifacts/','checkpoints/','.venv','data/raw/','data/processed/')), 'asset staged: '+name)
        files.append({'path':name,'size_bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()})
        for label, regex in patterns.items():
            matches = list(re.finditer(regex,raw))
            if matches:
                # The only allowed credential-shaped fixture is the documented
                # literal rejected user:secret URL, including its archived source.
                if label=='credential_url' and all(raw[m.start():m.end()]==b'https://user:secret@' for m in matches):
                    findings.append({'path':name,'pattern':label,'classification':'documented literal rejection-test fixture; not a real credential','count':len(matches)})
                else:
                    raise AssertionError('unclassified sensitive-pattern path='+name+' pattern='+label)
    pngs=[x['path']for x in files if x['path'].endswith('.png')]
    require(pngs==['reports/figures/completion-coffee-development-episode1-sample0.png'], 'public image scope differs')
    require(not any(x['path'].endswith(('.npy','.mp4','.safetensors','.whl','.parquet'))for x in files),'source array/model entered public stage')
    out = ROOT / 'reports/runs/completion-publish-preflight/delivery-B-check.json'
    record={'checked_at':datetime.now(timezone.utc).isoformat(),'script_sha256':sha(Path(__file__)),
            'status':'completed','passed':True,'requirements':11,'evidence_paths':len(paths),'markdown_links_checked':links_checked,
            'formal_audit_checks':15,'public_pngs':pngs,'staged_files':len(files),'staged_bytes':sum(f['size_bytes']for f in files),
            'index_matches_disk':True,'classified_sensitive_pattern_findings':findings,'files':files,
            'scope':'staged public evidence/documents before adding this receipt; no experiment status rewritten, no new model calls'}
    with out.open('x',encoding='utf-8')as stream:stream.write(json.dumps(record,indent=2)+'\n')
    print(json.dumps({k:v for k,v in record.items()if k not in ('files','classified_sensitive_pattern_findings')}))
    return 0

if __name__=='__main__':raise SystemExit(main())
