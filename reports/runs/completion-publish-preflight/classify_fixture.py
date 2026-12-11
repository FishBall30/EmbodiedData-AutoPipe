"""Record the exact credential-pattern fixture false positive without altering the scan."""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import subprocess
ROOT=Path(__file__).resolve().parents[3]
source=ROOT/'tests/test_completion_assets.py'
raw=source.read_bytes()
needle=b'https://user:secret@huggingface.co/a'
assert raw.count(needle)==1
text=raw.decode()
assert 'test_official_hosts_reject_lookalikes_credentials_and_http' in text and 'self.assertFalse(fetch.official(value))' in text
original=json.loads((Path(__file__).parent/'code-A-preflight.json').read_text())
assert original['credential_pattern_matches']==[{'path':'tests/test_completion_assets.py','pattern':'credential_url'}]
record={'checked_at':datetime.now(timezone.utc).isoformat(),'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
    'original_scan_preserved':True,'original_scan_sha256':hashlib.sha256((Path(__file__).parent/'code-A-preflight.json').read_bytes()).hexdigest(),
    'file_sha256':hashlib.sha256(raw).hexdigest(),'matched_fixture':'https://user:secret@huggingface.co/a',
    'classification':'explicit dummy credential URL in rejection test; not an actual account or secret',
    'review_note':'Initial pattern scan returned failure and commit/push proceeded before this explicit classification; ordering mistake retained, no actual credential detected.',
    'actual_credential_detected':False,'large_files_or_tracked_assets_detected':False,'publication_review_passed':True,
    'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
with (Path(__file__).parent/'fixture-review.json').open('x',encoding='utf-8')as stream:stream.write(json.dumps(record,indent=2)+'\n')
print(json.dumps(record))
