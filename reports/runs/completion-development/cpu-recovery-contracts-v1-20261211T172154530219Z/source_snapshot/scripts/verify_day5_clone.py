"""Run formal Day 5 evidence in a fresh GitHub clone; compare development artifacts."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from record_run import ROOT, ZONE, now, git, write_json, artifacts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--code-commit', required=True)
    parser.add_argument('--reference-run', required=True, type=Path, help='Completed development run used only for artifact comparison.')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--ca-bundle', required=True, type=Path)
    args = parser.parse_args()
    monotonic_started = time.monotonic()
    reference = json.loads(args.reference_run.read_text(encoding='utf-8'))
    reference_tests = next((s.get('tests_run', 0) for s in reference.get('steps', []) if s.get('name') == 'tests'), 0)
    if (not re.fullmatch('[0-9a-f]{40}', args.code_commit) or reference.get('status') != 'completed'
            or reference.get('exit_code') != 0 or reference.get('source_unchanged_during_run') is not True
            or set(reference.get('outputs', {})) != {'synthetic', 'source'} or reference_tests <= 0):
        parser.error('require a full code commit and a successful unchanged-source two-mode reference')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    clone = ROOT / 'artifacts' / datetime.now(ZONE).strftime('day5-clone-%Y%m%dT%H%M%S%f')
    record = {'started_at': now(), 'status': 'running', 'code_commit': args.code_commit,
        'reference_run': reference['run_id'],
        'reference_run_sha256': hashlib.sha256(args.reference_run.read_bytes()).hexdigest(), 'reference_working_tree_clean': reference['working_tree_clean'],
        'reference_role': 'artifact comparison only; formal source identity comes from the clean clone run',
        'orchestrator_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'clone_path': str(clone), 'steps': [], 'matches': {},
        'fresh_environment': False, 'fresh_data': False, 'fresh_model': False}
    write_json(output / 'run.json', record)

    def execute(name, command, cwd):
        step_started = time.monotonic()
        timeout = 24000 if name == 'formal_run' else 2400
        step = {'name': name, 'command': command, 'cwd': str(cwd), 'started_at': now(), 'timeout_seconds': timeout}
        with (output / (name + '.stdout.txt')).open('xb') as out, (output / (name + '.stderr.txt')).open('xb') as err:
            try:
                step['exit_code'] = subprocess.run(command, cwd=cwd, stdout=out, stderr=err, timeout=timeout).returncode
            except subprocess.TimeoutExpired:
                step['exit_code'] = 124
                err.write(b'\nclone verifier timeout.\n')
        step['finished_at'] = now()
        step['elapsed_seconds'] = time.monotonic()-step_started
        record['steps'].append(step)
        write_json(output / 'run.json', record)
        if step['exit_code']:
            raise RuntimeError(name + ' failed; outputs preserved')

    try:
        clone.parent.mkdir(parents=True, exist_ok=True)
        execute('clone', ['git', 'clone', '--no-checkout', git('remote', 'get-url', 'origin'), str(clone)], ROOT)
        execute('checkout', ['git', 'checkout', '--detach', args.code_commit], clone)
        if subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=clone, text=True).strip() != args.code_commit:
            raise ValueError('wrong clone commit')
        execute('venv', [sys.executable, '-m', 'venv', str(clone / '.venv')], clone)
        python = str(clone / '.venv/Scripts/python.exe')
        ca = ['--ca-bundle', str(args.ca_bundle.resolve())]
        execute('environment', [python, 'scripts/setup_day3.py', '--output', str(output / 'environment'), *ca], clone)
        record['fresh_environment'] = True
        if (clone / 'data/raw').exists() or (clone / 'checkpoints/sam2-tiny').exists():
            raise ValueError('fresh inputs unexpectedly exist')
        execute('data', [python, 'scripts/fetch_dataset.py', '--timeout', '90', '--max-seconds', '600', *ca], clone)
        execute('expanded_data', [python, 'scripts/fetch_day4_dataset.py', '--output', str(output / 'expanded-data'),
                                 '--timeout', '90', '--max-seconds', '1200', *ca], clone)
        record['fresh_data'] = True
        execute('model', [python, 'scripts/fetch_model.py', '--output', str(output / 'model'), *ca], clone)
        execute('depth_model', [python, 'scripts/fetch_depth_model.py', '--output', str(output / 'depth-model'), *ca], clone)
        record['fresh_model'] = True
        record['fresh_depth_model'] = True
        before_status = subprocess.check_output(['git', 'status', '--porcelain=v1', '--untracked-files=all'], cwd=clone)
        (output / 'before_formal_git_status.txt').write_bytes(before_status)
        record['clone_working_tree_clean_before_formal_run'] = not bool(before_status.strip())
        if not record['clone_working_tree_clean_before_formal_run']:
            raise ValueError('clone is not clean before formal execution')
        old_runs = set((clone / 'reports/runs').glob('*day5'))
        formal_dir = None
        try:
            execute('formal_run', [python, 'scripts/record_day5.py', '--mode', 'both'], clone)
        finally:
            new_runs = set((clone / 'reports/runs').glob('*day5')) - old_runs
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
            old_review = Path('data/processed') / formal['run_id'] / ('day4-' + mode)
            shutil.copytree(clone / old_review, ROOT / old_review)
            record['legacy_copies']['day4_' + mode] = artifacts(clone / old_review) == artifacts(ROOT / old_review)
            if not record['legacy_copies']['day4_' + mode]:
                raise ValueError('Day4 review artifact copy differs: ' + mode)
        after_status = subprocess.check_output(['git', 'status', '--porcelain=v1', '--untracked-files=all'], cwd=clone)
        (output / 'after_formal_git_status.txt').write_bytes(after_status)
        tracked = subprocess.check_output(['git', 'diff', '--name-only', 'HEAD'], cwd=clone)
        untracked = subprocess.check_output(['git', 'ls-files', '--others', '--exclude-standard'], cwd=clone, text=True).splitlines()
        record['source_unchanged_after_formal_run'] = not tracked.strip() and all(n.startswith('reports/') for n in untracked)
        record['after_run_note'] = 'New reports are intentionally untracked evidence; no claim of a wholly clean tree after recording.'
        if not record['source_unchanged_after_formal_run']:
            raise ValueError('clone source changed after formal execution')
        record.update(status='completed', exit_code=0)
    except Exception as exc:
        record.update(status='failed', exit_code=1, error={'type': type(exc).__name__, 'message': str(exc)})
    record['finished_at'] = now()
    record['elapsed_seconds'] = time.monotonic()-monotonic_started
    write_json(output / 'run.json', record)
    print(json.dumps({k: v for k, v in record.items() if k != 'matches'}, indent=2))
    return record['exit_code']


if __name__ == '__main__':
    raise SystemExit(main())
