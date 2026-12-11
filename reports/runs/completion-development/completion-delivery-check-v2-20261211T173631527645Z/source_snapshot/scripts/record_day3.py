"""Record clean-source segmentation inference, mask-QC tests and Day 2 regression."""
import argparse
from datetime import datetime
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import re
import subprocess
import sys

from record_run import ROOT, ZONE, now, git, write_json, sources, artifacts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('synthetic', 'source', 'both'), default='both')
    parser.add_argument('--allow-dirty', action='store_true')
    parser.add_argument('--timeout', type=int, default=1800)
    args = parser.parse_args()
    if not 1 <= args.timeout <= 7200: parser.error('timeout must be in [1,7200] seconds')
    dirty = bool(git('status', '--porcelain=v1', '--untracked-files=all'))
    if dirty and not args.allow_dirty:
        print('Commit source first; development --allow-dirty archives the actual source snapshot.', file=sys.stderr)
        return 2
    run_id = datetime.now(ZONE).strftime('%Y%m%dT%H%M%S%f+0800-day3')
    directory = ROOT / 'reports/runs' / run_id
    directory.mkdir(parents=True, exist_ok=False)
    before = sources()
    write_json(directory / 'source_manifest.json', {p: hashlib.sha256(b).hexdigest() for p,b in before.items()})
    if dirty:
        for name, content in before.items():
            path = directory / 'source_snapshot' / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
    record = {'schema_version': 1, 'is_template': False, 'run_id': run_id, 'status': 'running',
        'started_at': now(), 'code_commit': git('rev-parse','HEAD'), 'working_tree_clean': not dirty,
        'source_snapshot_path': 'source_snapshot' if dirty else None,
        'environment': {'python': platform.python_version(), 'os': platform.platform(),
                        'packages': {d.metadata['Name']: d.version for d in importlib.metadata.distributions()}},
        'timeout_seconds_per_step': args.timeout, 'steps': [], 'outputs': {}, 'legacy_regression': {}}
    write_json(directory / 'run.json', record)
    def execute(name, command):
        step = {'name': name, 'command': command, 'started_at': now(),
                'stdout_path': name + '.stdout.txt', 'stderr_path': name + '.stderr.txt'}
        with (directory / step['stdout_path']).open('xb') as out, (directory / step['stderr_path']).open('xb') as err:
            try: step['exit_code'] = subprocess.run(command, cwd=ROOT, stdout=out, stderr=err, timeout=args.timeout).returncode
            except subprocess.TimeoutExpired:
                step['exit_code'] = 124
                err.write(b'\nrecord_day3: command timeout exceeded.\n')
        step.update(finished_at=now(), passed=step['exit_code'] == 0)
        if name == 'tests':
            match = re.search(r'Ran (\d+) tests? in', (directory / step['stderr_path']).read_text(encoding='utf-8', errors='replace'))
            step['tests_run'] = int(match.group(1)) if match else 0
            step['passed'] &= step['tests_run'] > 0
        record['steps'].append(step)
        write_json(directory / 'run.json', record)
        if not step['passed']: raise RuntimeError(name + ' failed; preserve original stdout/stderr')
    try:
        execute('tests', [sys.executable,'-m','unittest','discover','-s','tests','-p','test_*.py','-v'])
        modes = ('synthetic','source') if args.mode == 'both' else (args.mode,)
        day2 = json.loads((ROOT / 'reports/runs/20261206T121040690143+0800-day2/run.json').read_text(encoding='utf-8'))
        for mode in modes:
            old_output = ROOT / 'data/processed' / run_id / ('day2-' + mode)
            execute('legacy_' + mode, [sys.executable,'scripts/run_pipeline.py','--mode',mode,'--output',str(old_output)])
            hashes = artifacts(old_output)
            match = hashes == day2['outputs'][mode]['artifacts_sha256']
            record['legacy_regression'][mode] = {'artifacts_compared':len(hashes),'all_bytes_identical':match}
            if not match: raise ValueError('Day 2 regression artifact mismatch: ' + mode)
            output = (directory if mode == 'synthetic' else ROOT/'data/processed'/run_id) / mode
            execute('mask_' + mode, [sys.executable,'scripts/run_segmentation.py','--mode',mode,'--output',str(output)])
            report = json.loads((output/'summary.json').read_text(encoding='utf-8'))
            write_json(directory/(mode+'.summary.json'),report)
            (directory/(mode+'.report.html')).write_bytes((output/'report.html').read_bytes())
            record['outputs'][mode] = {'path': output.relative_to(ROOT).as_posix(), 'artifacts_sha256':artifacts(output),
                'public_frame_level_data':mode=='synthetic','summary_path':mode+'.summary.json','report_path':mode+'.report.html'}
            write_json(directory/'run.json',record)
        execute('scaffold',[sys.executable,'scripts/check_scaffold.py'])
        record['source_unchanged_during_run'] = sources() == before
        if not record['source_unchanged_during_run']: raise ValueError('source changed during execution')
        record.update(status='completed',exit_code=0)
    except Exception as exc:
        record.update(status='failed',exit_code=1,error={'type':type(exc).__name__,'message':str(exc)})
    record['source_unchanged_during_run'] = sources() == before
    record['finished_at']=now()
    write_json(directory/'run.json',record)
    print(json.dumps({'record':str(directory/'run.json'),'status':record['status'],'steps':record['steps']},indent=2))
    return record['exit_code']


if __name__ == '__main__': raise SystemExit(main())
