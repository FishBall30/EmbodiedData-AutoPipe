"""Resume formal Day4 execution in the same freshly bootstrapped clone after a preserved model acquisition failure."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'scripts'))
from record_run import ROOT, ZONE, now, git, write_json, artifacts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--code-commit', required=True)
    parser.add_argument('--reference-run', required=True, type=Path, help='Completed development run used only for artifact comparison.')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--ca-bundle', required=True, type=Path)
    args = parser.parse_args()
    reference = json.loads(args.reference_run.read_text(encoding='utf-8'))
    reference_tests = next((s.get('tests_run', 0) for s in reference.get('steps', []) if s.get('name') == 'tests'), 0)
    if (not re.fullmatch('[0-9a-f]{40}', args.code_commit) or reference.get('status') != 'completed'
            or reference.get('exit_code') != 0 or reference.get('source_unchanged_during_run') is not True
            or set(reference.get('outputs', {})) != {'synthetic', 'source'} or reference_tests <= 0):
        parser.error('require a full code commit and a successful unchanged-source two-mode reference')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'run.json').exists():
        raise ValueError('resume output already has a run; preserve evidence')
    previous_path = ROOT / 'reports/runs/day4-clean-clone/run.json'
    previous = json.loads(previous_path.read_text(encoding='utf-8'))
    clone = Path(previous['clone_path'])
    model_retry = ROOT / 'reports/runs/day4-clean-clone-model-retry1'
    record = {'started_at': now(), 'status': 'running', 'code_commit': args.code_commit,
        'reference_run': reference['run_id'],
        'reference_run_sha256': hashlib.sha256(args.reference_run.read_bytes()).hexdigest(), 'reference_working_tree_clean': reference['working_tree_clean'],
        'reference_role': 'artifact comparison only; formal source identity comes from the clean clone run',
        'orchestrator_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'clone_path': str(clone), 'steps': [], 'matches': {},
        'fresh_environment': False, 'fresh_data': False, 'fresh_model': False,
        'resumed_from': previous_path.relative_to(ROOT).as_posix(),
        'previous_wrapper_sha256': hashlib.sha256(previous_path.read_bytes()).hexdigest(),
        'failed_attempts': [s for s in previous['steps'] if s['exit_code'] != 0],
        'resume_scope': 'Continue the same newly cloned A after an initial model network failure; do not claim a second clone. Prior successful bootstrap logs are copied byte-for-byte; the original failed wrapper is unchanged.',
        'bootstrap_log_copies': {}}
    write_json(output / 'run.json', record)

    def execute(name, command, cwd):
        step = {'name': name, 'command': command, 'cwd': str(cwd), 'started_at': now()}
        with (output / (name + '.stdout.txt')).open('xb') as out, (output / (name + '.stderr.txt')).open('xb') as err:
            try:
                step['exit_code'] = subprocess.run(command, cwd=cwd, stdout=out, stderr=err, timeout=2400).returncode
            except subprocess.TimeoutExpired:
                step['exit_code'] = 124
                err.write(b'\nclone verifier timeout.\n')
        step['finished_at'] = now()
        record['steps'].append(step)
        write_json(output / 'run.json', record)
        if step['exit_code']:
            raise RuntimeError(name + ' failed; outputs preserved')

    try:
        if (previous['status'] != 'failed' or previous['code_commit'] != args.code_commit
                or previous['fresh_environment'] is not True or previous['fresh_data'] is not True
                or [s['name'] for s in record['failed_attempts']] != ['model']):
            raise ValueError('resume requires the expected model-only bootstrap failure')
        if subprocess.check_output(['git','rev-parse','HEAD'],cwd=clone,text=True).strip() != args.code_commit:
            raise ValueError('resume clone identity differs')
        expected = ['clone','checkout','venv','environment','data','expanded_data']
        passed = [s for s in previous['steps'] if s['exit_code'] == 0]
        if [s['name'] for s in passed] != expected:
            raise ValueError('bootstrap prerequisites were not completed')
        previous_dir = previous_path.parent
        original_model_path = previous_dir / 'model/run.json'
        original_model = json.loads(original_model_path.read_text(encoding='utf-8'))
        if original_model['status'] != 'failed' or original_model['exit_code'] == 0 or original_model['files'] != []:
            raise ValueError('expected the preserved first-file model acquisition failure')
        record['original_model_failure_sha256'] = hashlib.sha256(original_model_path.read_bytes()).hexdigest()
        for step in passed:
            for suffix in ('stdout.txt','stderr.txt'):
                source = previous_dir / (step['name'] + '.' + suffix)
                target = output / source.name
                target.write_bytes(source.read_bytes())
                record['bootstrap_log_copies'][source.relative_to(ROOT).as_posix()] = hashlib.sha256(target.read_bytes()).hexdigest()
            record['steps'].append({**step, 'inherited_from_failed_wrapper': record['resumed_from']})
        for name in ('environment','expanded-data'):
            shutil.copytree(previous_dir / name, output / name)
            if artifacts(previous_dir / name) != artifacts(output / name):
                raise ValueError('bootstrap receipt copy differs')
        downloaded = json.loads((model_retry / 'run.json').read_text(encoding='utf-8'))
        invocation_path = model_retry / 'invocation.json'
        invocation = json.loads(invocation_path.read_text(encoding='utf-8'))
        if (invocation['exit_code'] != 0 or Path(invocation['cwd']).resolve() != clone.resolve()
                or Path(invocation['command'][0]).resolve() != (clone / '.venv/Scripts/python.exe').resolve()
                or invocation['command'][1] != 'scripts/fetch_model.py'
                or invocation['source_script_unchanged'] is not True
                or invocation['script_sha256'] != hashlib.sha256((clone / 'scripts/fetch_model.py').read_bytes()).hexdigest()):
            raise ValueError('model retry invocation is not bound to this clone and downloader')
        record['model_retry_invocation_sha256'] = hashlib.sha256(invocation_path.read_bytes()).hexdigest()
        if (downloaded['status'] != 'completed' or downloaded['exit_code'] != 0
                or len(downloaded['files']) != 5
                or any(item['action'] != 'downloaded_verified' for item in downloaded['files'])):
            raise ValueError('model retry is not a successful fresh five-file download')
        shutil.copytree(model_retry, output / 'model')
        if artifacts(model_retry) != artifacts(output / 'model'):
            raise ValueError('model retry receipt copy differs')
        record['model_retry_source'] = model_retry.relative_to(ROOT).as_posix()
        record['model_retry_source_sha256'] = hashlib.sha256((model_retry/'run.json').read_bytes()).hexdigest()
        record['steps'].append({'name':'model_retry','started_at':downloaded['started_at'],
            'finished_at':downloaded['finished_at'],'exit_code':0,
            'receipt_path':'model/run.json','source_receipt':record['model_retry_source']+'/run.json',
            'note':'Executed separately in this same clone; exact subprocess command and raw outer logs are in its adjacent capture receipt.'})
        record.update(fresh_environment=True, fresh_data=True, fresh_model=True)
        python = str(clone / '.venv/Scripts/python.exe')
        write_json(output/'run.json',record)
        before_status = subprocess.check_output(['git', 'status', '--porcelain=v1', '--untracked-files=all'], cwd=clone)
        (output / 'before_formal_git_status.txt').write_bytes(before_status)
        record['clone_working_tree_clean_before_formal_run'] = not bool(before_status.strip())
        if not record['clone_working_tree_clean_before_formal_run']:
            raise ValueError('clone is not clean before formal execution')
        old_runs = set((clone / 'reports/runs').glob('*day4'))
        formal_dir = None
        try:
            execute('formal_run', [python, 'scripts/record_day4.py', '--mode', 'both'], clone)
        finally:
            new_runs = set((clone / 'reports/runs').glob('*day4')) - old_runs
            if len(new_runs) == 1:
                formal_dir = new_runs.pop()
                destination = ROOT / 'reports/runs' / formal_dir.name
                shutil.copytree(formal_dir, destination)
                copied = artifacts(formal_dir) == artifacts(destination)
                record['formal_run'] = formal_dir.name
                record['formal_report_copy'] = {'files': len(artifacts(formal_dir)), 'all_bytes_identical': copied}
                if not copied:
                    raise ValueError('formal report copy differs; preserve both copies')
        if formal_dir is None:
            raise ValueError('expected exactly one new formal run')
        formal = json.loads((formal_dir / 'run.json').read_text(encoding='utf-8'))
        tests = next(s for s in formal['steps'] if s['name'] == 'tests')
        record.update(formal_run=formal['run_id'], formal_run_origin='fresh_clone', tests_run=tests['tests_run'])
        if (formal['status'] != 'completed' or formal['exit_code'] != 0 or not formal['working_tree_clean']
                or formal['source_unchanged_during_run'] is not True or formal['code_commit'] != args.code_commit
                or tests['tests_run'] != reference_tests):
            raise ValueError('formal clean-source identity/test evidence failed')
        record['legacy_copies'] = {}
        for mode, info in formal['outputs'].items():
            actual = artifacts(clone / info['path'])
            expected = reference['outputs'][mode]['artifacts_sha256']
            if actual != info['artifacts_sha256']:
                raise ValueError('formal artifacts changed after execution')
            mismatches = sorted(k for k in set(actual) | set(expected) if actual.get(k) != expected.get(k))
            record['matches'][mode] = {'artifacts_compared': len(expected), 'all_bytes_identical': not mismatches,
                'mismatches': mismatches, 'artifacts_sha256': actual}
            if mode == 'source':
                shutil.copytree(clone / info['path'], ROOT / info['path'])
                if artifacts(ROOT / info['path']) != actual:
                    raise ValueError('local source artifact copy differs')
            if mismatches:
                raise ValueError('artifact differences against development: ' + mode)
            old = Path('data/processed') / formal['run_id'] / ('day2-' + mode)
            shutil.copytree(clone / old, ROOT / old)
            record['legacy_copies'][mode] = artifacts(clone / old) == artifacts(ROOT / old)
            if not record['legacy_copies'][mode]:
                raise ValueError('legacy artifact copy differs: ' + mode)
        repeat = formal['source_reevaluation']
        repeat_hashes = artifacts(clone / repeat['path'])
        if (not repeat['evaluation_bytes_identical'] or repeat_hashes != repeat['artifacts_sha256']
                or repeat_hashes != reference['source_reevaluation']['artifacts_sha256']):
            raise ValueError('re-evaluation artifacts differ')
        shutil.copytree(clone / repeat['path'], ROOT / repeat['path'])
        record['reevaluation_copy_bytes_identical'] = artifacts(ROOT / repeat['path']) == repeat_hashes
        record['reevaluation_artifacts_compared'] = len(repeat_hashes)
        if not record['reevaluation_copy_bytes_identical']:
            raise ValueError('re-evaluation copy differs')
        after_status = subprocess.check_output(['git', 'status', '--porcelain=v1', '--untracked-files=all'], cwd=clone)
        (output / 'after_formal_git_status.txt').write_bytes(after_status)
        tracked = subprocess.check_output(['git', 'diff', '--name-only', 'HEAD'], cwd=clone)
        untracked = subprocess.check_output(['git', 'ls-files', '--others', '--exclude-standard'], cwd=clone, text=True).splitlines()
        record['source_unchanged_after_formal_run'] = not tracked.strip() and all(n.startswith('reports/') for n in untracked)
        record['after_run_note'] = 'New reports are intentionally untracked evidence; no claim of a wholly clean tree after recording.'
        if not record['source_unchanged_after_formal_run']:
            raise ValueError('clone source changed after formal execution')
        if hashlib.sha256(previous_path.read_bytes()).hexdigest() != record['previous_wrapper_sha256']:
            raise ValueError('original failed bootstrap record changed')
        record.update(status='completed', exit_code=0)
    except Exception as exc:
        record.update(status='failed', exit_code=1, error={'type': type(exc).__name__, 'message': str(exc)})
    record['finished_at'] = now()
    write_json(output / 'run.json', record)
    print(json.dumps({k: v for k, v in record.items() if k != 'matches'}, indent=2))
    return record['exit_code']


if __name__ == '__main__':
    raise SystemExit(main())
