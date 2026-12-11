"""Actual narrow audit of the completed signal run; not full completion audit."""
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
out = HERE / 'signal-preflight-v1'
out.mkdir(exist_ok=False)
module_path = HERE / 'audit.py'
spec = importlib.util.spec_from_file_location('independent_saved_audit', module_path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
record = {'started_at': datetime.now(timezone.utc).isoformat(),
          'scope': 'completed formal signal run only; CPU/VLM full stages still independent',
          'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
          'audit_sha256': hashlib.sha256(module_path.read_bytes()).hexdigest(), 'checks': []}
(out / 'audit.executed.py').write_bytes(module_path.read_bytes())
(out / 'preflight.executed.py').write_bytes(Path(__file__).read_bytes())
try:
    run, identity = module.audit_run(ROOT / 'reports/runs/20261212T004749544494+0800-completion-signal/run.json')
    record['checks'].append({'name': 'signal_formal_identity', 'passed': True, 'details': identity})
    details = module.audit_signal(run)
    record['checks'].append({'name': 'independent_native_signal_arithmetic', 'passed': True, 'details': details})
    record.update(status='completed', exit_code=0)
except Exception as error:
    record.update(status='failed', exit_code=1, error={'type': type(error).__name__, 'message': str(error)})
record['finished_at'] = datetime.now(timezone.utc).isoformat()
(out / 'result.json').write_text(json.dumps(record, indent=2, allow_nan=False) + '\n', encoding='utf-8')
print(json.dumps(record), flush=True)
raise SystemExit(record['exit_code'])
