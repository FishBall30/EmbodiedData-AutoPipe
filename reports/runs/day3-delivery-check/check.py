"""Check final documentation and unchanged executable inputs after evidence edits."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
COMMIT = 'bebd108853c017f64794257c9fd87ed8c8596964'


def main():
    if (HERE / 'run.json').exists():
        raise FileExistsError('preserve old evidence')
    result = {'started_at': datetime.now(timezone.utc).isoformat(), 'code_commit': COMMIT,
              'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    names = subprocess.check_output(['git', 'ls-tree', '-r', '--name-only', COMMIT], cwd=ROOT, text=True).splitlines()
    inputs = [n for n in names if not n.startswith(('reports/', 'docs/')) and not n.endswith('.md')]
    different = [n for n in inputs if (ROOT / n).read_bytes() != subprocess.check_output(['git', 'show', COMMIT + ':' + n], cwd=ROOT)]
    result.update(executable_and_config_inputs_checked=len(inputs), byte_differences_from_A=different)
    commands = {'scaffold': [sys.executable, 'scripts/check_scaffold.py'], 'whitespace': ['git', 'diff', '--check']}
    result['steps'] = []
    for name, command in commands.items():
        with (HERE / (name + '.stdout.txt')).open('xb') as out, (HERE / (name + '.stderr.txt')).open('xb') as err:
            code = subprocess.run(command, cwd=ROOT, stdout=out, stderr=err, timeout=60).returncode
        result['steps'].append({'name': name, 'command': command, 'exit_code': code})
    candidates = subprocess.check_output(['git', 'ls-files', '--cached', '--others', '--exclude-standard'], cwd=ROOT, text=True).splitlines()
    forbidden = [n for n in candidates if n.startswith(('data/raw/', 'data/processed/', 'checkpoints/', '.venv/', 'artifacts/'))]
    result['forbidden_public_paths'] = forbidden
    passed = not different and not forbidden and all(s['exit_code'] == 0 for s in result['steps'])
    result.update(status='completed' if passed else 'failed', exit_code=0 if passed else 1,
                  finished_at=datetime.now(timezone.utc).isoformat())
    (HERE / 'run.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8', newline='\n')
    print(json.dumps(result, indent=2))
    return result['exit_code']


if __name__ == '__main__':
    raise SystemExit(main())
