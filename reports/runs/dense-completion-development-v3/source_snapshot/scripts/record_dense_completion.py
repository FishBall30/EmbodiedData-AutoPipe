"""Record genuine dense/segment stages; GPU stages are explicit opt-in commands."""
from __future__ import annotations
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import shutil
import sys
import time
from record_run import ROOT, now, git, sources, artifacts
from bounded_process import run_owned

sys.path.insert(0, str(ROOT / 'src'))
from embodied_data.incremental_outputs import atomic_json


def source_hashes():
    return {name: hashlib.sha256(data).hexdigest() for name, data in sources().items()}


def prepared_input(run_path):
    run_path = Path(run_path).resolve()
    if not run_path.is_relative_to(ROOT / 'reports/runs'):
        raise ValueError('prepare input must be an archived repository run')
    import subprocess
    blob = subprocess.check_output(['git', 'show', 'HEAD:' + run_path.relative_to(ROOT).as_posix()], cwd=ROOT)
    if blob != run_path.read_bytes(): raise ValueError('prepare receipt must match committed Git bytes')
    value = json.loads(blob)
    if value.get('status') != 'completed' or value.get('phase') != 'prepare' or value.get('working_tree_clean') is not True or value.get('source_unchanged_during_run') is not True:
        raise ValueError('completed clean unchanged prepare phase required')
    info = value['outputs']['prepare']; path = (ROOT / info['path']).resolve()
    if not path.is_relative_to(ROOT / 'data/processed') or artifacts(path) != info['artifacts_sha256']:
        raise ValueError('prepare artifacts missing or changed')
    return path, {'run_path': run_path.relative_to(ROOT).as_posix(), 'run_sha256': hashlib.sha256(blob).hexdigest(), 'code_commit': value['code_commit'], 'outputs': info}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('controls', 'prepare', 'dense_probe', 'dense', 'vlm_probe', 'vlm'), required=True)
    parser.add_argument('--output', type=Path, required=True, help='New reports/runs directory')
    parser.add_argument('--gpu-python', type=Path)
    parser.add_argument('--signal-run', type=Path)
    parser.add_argument('--prepare-run', type=Path)
    parser.add_argument('--resume-from', type=Path, help='Stopped raw output path, not a report directory')
    parser.add_argument('--recovery-observation', type=Path, help='Committed observation created after original owner exited')
    parser.add_argument('--timeout-seconds', type=int, default=172800)
    parser.add_argument('--allow-dirty', action='store_true', help='Controls only; archives source snapshot')
    args = parser.parse_args()
    if bool(args.resume_from) != bool(args.recovery_observation): parser.error('resume path and committed observation are required together')
    if not 60 <= args.timeout_seconds <= 172800: parser.error('bounded 60..172800 second job required')
    gpu_phase = args.phase in ('dense_probe', 'dense', 'vlm_probe', 'vlm')
    if gpu_phase and args.gpu_python is None: parser.error('explicit GPU interpreter required')
    if args.phase == 'prepare' and args.signal_run is None: parser.error('explicit committed signal run required')
    if args.phase.startswith('vlm') and args.prepare_run is None: parser.error('explicit committed prepare run required')
    if args.allow_dirty and args.phase != 'controls': parser.error('dirty execution permitted only for synthetic controls')
    dirty = bool(git('status', '--porcelain=v1', '--untracked-files=all'))
    if dirty and not args.allow_dirty: parser.error('commit current source/evidence before formal execution')
    report = args.output.resolve()
    if not report.is_relative_to(ROOT / 'reports/runs') or report == ROOT / 'reports/runs': parser.error('report must stay under reports/runs')
    report.mkdir(parents=True, exist_ok=False)
    source = source_hashes(); atomic_json(report / 'source_manifest.json', source)
    if dirty:
        for name, data in sources().items():
            path = report / 'source_snapshot' / name; path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(data)
    record = {'schema_version': 1, 'status': 'running', 'started_at': now(), 'phase': args.phase,
        'record_owner_pid': os.getpid(),
        'code_commit': git('rev-parse', 'HEAD'), 'working_tree_clean': not dirty, 'source_manifest': 'source_manifest.json',
        'source_snapshot': 'source_snapshot' if dirty else None, 'fresh_code_checkout': False,
        'environment': {'python': sys.version, 'platform': platform.platform(), 'packages': {d.metadata['Name']: d.version for d in importlib.metadata.distributions()}},
        'steps': [], 'outputs': {}, 'scope': 'explicit new dense-frame/signal-keyframe phase; old sparse and BOP runs remain separate',
        'human_review': 'pending', 'original_data_deleted': 0}
    atomic_json(report / 'run.json', record)
    started = time.perf_counter()

    def step(name, command, timeout=None):
        row = {'name': name, 'command': [str(x) for x in command], 'cwd': str(ROOT), 'started_at': now(),
               'stdout_path': name + '.stdout.txt', 'stderr_path': name + '.stderr.txt',
               'timeout_seconds': timeout or args.timeout_seconds}
        record['active_step'] = row; atomic_json(report / 'run.json', record, replace=True)
        clock = time.perf_counter()
        with (report / row['stdout_path']).open('xb') as out, (report / row['stderr_path']).open('xb') as err:
            result = run_owned(row['command'], cwd=ROOT, stdout=out, stderr=err, timeout=row['timeout_seconds'])
        row.update(exit_code=result['exit_code'], process_ownership=result, finished_at=now(), elapsed_seconds=time.perf_counter() - clock)
        for stream in ('stdout', 'stderr'):
            row[stream + '_sha256'] = hashlib.sha256((report / row[stream + '_path']).read_bytes()).hexdigest()
        if name == 'tests':
            match = re.search(r'Ran (\d+) tests? in', (report / row['stderr_path']).read_text(encoding='utf-8', errors='replace'))
            row['tests_run'] = int(match.group(1)) if match else 0
        row['passed'] = row['exit_code'] == 0 and (name != 'tests' or row['tests_run'] > 0)
        record['steps'].append(row); record.pop('active_step', None); atomic_json(report / 'run.json', record, replace=True)
        if not row['passed']: raise RuntimeError(name + ' failed; original streams retained')

    try:
        if args.phase == 'controls':
            step('tests', [sys.executable, '-B', '-m', 'unittest', 'discover', '-s', 'tests', '-p', 'test_*.py', '-v'], timeout=600)
        else:
            raw_output = ROOT / 'data/processed' / report.name / args.phase
            if args.phase == 'prepare':
                command = [sys.executable, '-B', 'scripts/prepare_segment_keyframes.py', '--signal-run', args.signal_run, '--output', raw_output]
            elif args.phase.startswith('dense'):
                command = [args.gpu_python.resolve(), '-B', 'scripts/run_dense_coffee.py', '--device', 'cuda', '--output', raw_output]
            else:
                prepared, receipt = prepared_input(args.prepare_run)
                record['prepare_input'] = receipt
                command = [args.gpu_python.resolve(), '-B', 'scripts/run_segment_vlm.py', '--device', 'cuda', '--prepared', prepared, '--output', raw_output]
            if args.phase.endswith('_probe'): command.append('--probe')
            if args.resume_from:
                if not gpu_phase: raise ValueError('only model phases support exact-prefix recovery')
                command += ['--resume-from', args.resume_from.resolve(), '--recovery-observation', args.recovery_observation.resolve()]
            if gpu_phase:
                step('model_environment', [args.gpu_python.resolve(), '-m', 'pip', 'list', '--format=json'], timeout=120)
            record['planned_raw_output'] = raw_output.relative_to(ROOT).as_posix()
            atomic_json(report / 'run.json', record, replace=True)
            step(args.phase, command)
            identity = artifacts(raw_output)
            shutil.copyfile(raw_output / 'summary.json', report / (args.phase + '.summary.json'))
            # Public VLM raw text/IDs and source selection are original evidence;
            # original video, PNGs, state arrays and dense mask arrays stay ignored.
            if args.phase.startswith('vlm'):
                for source_file in sorted(raw_output.glob('episode-*/raw.json')):
                    relative = source_file.relative_to(raw_output)
                    destination = report / 'raw_model_calls' / relative
                    destination.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(source_file, destination)
                    if hashlib.sha256(destination.read_bytes()).hexdigest() != identity[relative.as_posix()]: raise ValueError('raw VLM copy changed')
            if args.phase == 'prepare':
                shutil.copyfile(raw_output / 'segment_plan.json', report / 'segment_plan.json')
            record['outputs'][args.phase] = {'path': raw_output.relative_to(ROOT).as_posix(), 'artifacts_sha256': identity,
                                             'public_summary': args.phase + '.summary.json', 'raw_arrays_published': False}
            if args.phase.startswith('vlm') and prepared_input(args.prepare_run)[1] != record['prepare_input']:
                raise ValueError('prepare receipt changed during VLM phase')
        if source_hashes() != source: raise RuntimeError('source changed during run')
        record.update(status='completed', exit_code=0)
    except Exception as error:
        record.update(status='failed', exit_code=1, error={'type': type(error).__name__, 'message': str(error)})
    record.update(source_unchanged_during_run=source_hashes() == source, finished_at=now(), elapsed_seconds=time.perf_counter() - started)
    atomic_json(report / 'run.json', record, replace=True)
    print(json.dumps({'run': str(report / 'run.json'), 'status': record['status'], 'phase': args.phase}), flush=True)
    return record['exit_code']


if __name__ == '__main__': raise SystemExit(main())
