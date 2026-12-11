"""Capture real Day5 depth runs, unchanged-source evidence and legacy regressions."""
import argparse
from datetime import datetime
import hashlib
import importlib.metadata
import json
import platform
import re
import subprocess
import sys
import time

from record_run import ROOT, ZONE, now, git, write_json, sources, artifacts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('synthetic', 'source', 'both'), default='both')
    parser.add_argument('--allow-dirty', action='store_true')
    parser.add_argument('--timeout', type=int, default=2400)
    args = parser.parse_args()
    monotonic_started = time.monotonic()
    if not 1 <= args.timeout <= 7200:
        parser.error('timeout must be in [1,7200] seconds')
    dirty = bool(git('status', '--porcelain=v1', '--untracked-files=all'))
    if dirty and not args.allow_dirty:
        print('Commit source first; --allow-dirty preserves a development snapshot.', file=sys.stderr)
        return 2
    run_id = datetime.now(ZONE).strftime('%Y%m%dT%H%M%S%f+0800-day5')
    directory = ROOT / 'reports/runs' / run_id
    directory.mkdir(parents=True, exist_ok=False)
    before = sources()
    write_json(directory / 'source_manifest.json', {p: hashlib.sha256(b).hexdigest() for p, b in before.items()})
    if dirty:
        for name, content in before.items():
            path = directory / 'source_snapshot' / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
    record = {'schema_version': 1, 'is_template': False, 'run_id': run_id, 'status': 'running',
        'started_at': now(), 'code_commit': git('rev-parse', 'HEAD'), 'working_tree_clean': not dirty,
        'source_snapshot_path': 'source_snapshot' if dirty else None,
        'environment': {'python': platform.python_version(), 'os': platform.platform(),
            'packages': {d.metadata['Name']: d.version for d in importlib.metadata.distributions()}},
        'timeout_seconds_per_step': args.timeout, 'steps': [], 'outputs': {}, 'legacy_regression': {},
        'scope': 'Day5 relative depth and calibrated synthetic geometry; source metric geometry and human truth remain unavailable.'}
    write_json(directory / 'run.json', record)

    def execute(name, command):
        step_started = time.monotonic()
        step = {'name': name, 'command': command, 'started_at': now(),
                'stdout_path': name + '.stdout.txt', 'stderr_path': name + '.stderr.txt'}
        with (directory / step['stdout_path']).open('xb') as out, (directory / step['stderr_path']).open('xb') as err:
            try:
                step['exit_code'] = subprocess.run(command, cwd=ROOT, stdout=out, stderr=err, timeout=args.timeout).returncode
            except subprocess.TimeoutExpired:
                step['exit_code'] = 124
                err.write(b'\nrecord_day5: command timeout exceeded.\n')
        step.update(finished_at=now(), elapsed_seconds=time.monotonic()-step_started, passed=step['exit_code'] == 0)
        if name == 'tests':
            match = re.search(r'Ran (\d+) tests? in', (directory / step['stderr_path']).read_text(encoding='utf-8', errors='replace'))
            step['tests_run'] = int(match.group(1)) if match else 0
            step['passed'] &= step['tests_run'] > 0
        record['steps'].append(step)
        write_json(directory / 'run.json', record)
        if not step['passed']:
            raise RuntimeError(name + ' failed; original stdout/stderr preserved')

    def reference(path):
        raw = path.read_bytes()
        record.setdefault('reference_files_sha256', {})[path.relative_to(ROOT).as_posix()] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    try:
        execute('tests', [sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-p', 'test_*.py', '-v'])
        modes = ('synthetic', 'source') if args.mode == 'both' else (args.mode,)
        day2 = reference(ROOT / 'reports/runs/20261206T121040690143+0800-day2/run.json')
        for mode in modes:
            old_output = ROOT / 'data/processed' / run_id / ('day2-' + mode)
            execute('legacy_' + mode, [sys.executable, 'scripts/run_pipeline.py', '--mode', mode, '--output', str(old_output)])
            hashes = artifacts(old_output)
            match = hashes == day2['outputs'][mode]['artifacts_sha256']
            record['legacy_regression'][mode] = {'artifacts_compared': len(hashes), 'all_bytes_identical': match}
            if not match:
                raise ValueError('Day2 artifact mismatch: ' + mode)
        day3 = reference(ROOT / 'reports/runs/20261207T112525845844+0800-day3/run.json')
        old_masks = ROOT / 'data/processed' / run_id / 'day3-synthetic'
        execute('legacy_mask_synthetic', [sys.executable, 'scripts/run_segmentation.py', '--mode', 'synthetic', '--output', str(old_masks)])
        mask_hashes = artifacts(old_masks)
        mask_match = mask_hashes == day3['outputs']['synthetic']['artifacts_sha256']
        record['legacy_regression']['day3_synthetic'] = {'artifacts_compared': len(mask_hashes), 'all_bytes_identical': mask_match,
            'source_SAM2_rerun': False, 'note': 'Legacy source model result remains its historical evidence; Day4 runs the pinned backend on its own sampling protocol.'}
        if not mask_match:
            raise ValueError('Day3 synthetic artifact mismatch')
        day4 = reference(ROOT / 'reports/runs/20261207T172216669256+0800-day4/run.json')
        for mode in modes:
            review = ROOT / 'data/processed' / run_id / ('day4-' + mode)
            execute('review_' + mode, [sys.executable, 'scripts/run_review.py', '--mode', mode, '--output', str(review)])
            old_hashes = artifacts(review)
            match = old_hashes == day4['outputs'][mode]['artifacts_sha256']
            record['legacy_regression']['day4_' + mode] = {'artifacts_compared': len(old_hashes), 'all_bytes_identical': match}
            if not match:
                raise ValueError('Day4 artifact mismatch: ' + mode)
            output = (directory if mode == 'synthetic' else ROOT / 'data/processed' / run_id) / mode
            command = [sys.executable, 'scripts/run_depth.py', '--mode', mode, '--output', str(output)]
            if mode == 'source': command += ['--review-dir', str(review)]
            execute('depth_' + mode, command)
            summary = json.loads((output / 'summary.json').read_text(encoding='utf-8'))
            write_json(directory / (mode + '.summary.json'), summary)
            (directory / (mode + '.report.html')).write_bytes((output / 'report.html').read_bytes())
            record['outputs'][mode] = {'path': output.relative_to(ROOT).as_posix(), 'artifacts_sha256': artifacts(output),
                'public_frame_level_data': mode == 'synthetic', 'summary_path': mode + '.summary.json', 'report_path': mode + '.report.html'}
            write_json(directory / 'run.json', record)
        execute('scaffold', [sys.executable, 'scripts/check_scaffold.py'])
        if sources() != before:
            raise ValueError('source changed during execution')
        for name, digest in record.get('reference_files_sha256', {}).items():
            if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
                raise ValueError('historical reference changed: ' + name)
        record.update(status='completed', exit_code=0)
    except Exception as exc:
        record.update(status='failed', exit_code=1, error={'type': type(exc).__name__, 'message': str(exc)})
    record['source_unchanged_during_run'] = sources() == before
    record['finished_at'] = now()
    record['elapsed_seconds'] = time.monotonic()-monotonic_started
    write_json(directory / 'run.json', record)
    print(json.dumps({'record': str(directory / 'run.json'), 'status': record['status'], 'steps': record['steps']}, indent=2))
    return record['exit_code']


if __name__ == '__main__':
    raise SystemExit(main())
