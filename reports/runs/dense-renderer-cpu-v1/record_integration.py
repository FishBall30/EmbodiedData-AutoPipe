"""Actual short CPU integration evidence; never dispatches GPU/model code."""
from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
from record_run import sources, now, git, write_json
from record_dense_completion import prepared_input
from render_dense_bridge import open_stage, sha


def main():
    report = ROOT / 'reports/runs/dense-renderer-cpu-v1'
    if git('status', '--porcelain=v1', '--untracked-files=all'):
        raise ValueError('clean source commit required')
    before = {n: hashlib.sha256(b).hexdigest() for n, b in sources().items()}
    for n, expected in before.items():
        if hashlib.sha256(subprocess.check_output(['git', 'show', 'HEAD:' + n], cwd=ROOT)).hexdigest() != expected:
            raise ValueError('source/Git bytes differ: ' + n)
    report.mkdir(parents=True, exist_ok=False)
    write_json(report / 'source_manifest.json', before)
    shutil.copyfile(__file__, report / 'record_integration.py')
    record = {'status': 'running', 'code_commit': git('rev-parse', 'HEAD'), 'working_tree_clean': True,
        'started_at': now(), 'scope': 'Targeted renderer CPU controls, exact historical inputs and probe redraw; no model or full dense execution',
        'model_inference_performed': False, 'steps': []}
    write_json(report / 'run.json', record); started = time.perf_counter()
    def step(name, command, expected=0, error_text=None):
        begin = time.perf_counter(); stamp = now()
        result = subprocess.run(command, cwd=ROOT, capture_output=True)
        out, err = report / (name + '.stdout.txt'), report / (name + '.stderr.txt')
        out.write_bytes(result.stdout); err.write_bytes(result.stderr)
        passed = result.returncode == expected and (error_text is None or error_text.encode() in result.stderr)
        record['steps'].append({'name': name, 'command': command, 'cwd': str(ROOT), 'started_at': stamp,
            'finished_at': now(), 'wall_seconds': time.perf_counter() - begin, 'exit_code': result.returncode,
            'expected_exit_code': expected, 'expected_error_substring': error_text, 'passed': passed,
            'stdout_sha256': sha(out), 'stderr_sha256': sha(err)})
        write_json(report / 'run.json', record)
        if not passed: raise RuntimeError(name + ' failed; original logs preserved')
    try:
        step('targeted_tests', [sys.executable, '-B', '-m', 'unittest', 'discover', '-s', 'tests', '-p', 'test_dense_rendering.py', '-v'])
        prepared, receipt = prepared_input(ROOT / 'reports/runs/dense-segment-prepare-v2/run.json')
        compatibility = {'prepare_input': receipt, 'prepare_artifacts_verified': len(receipt['outputs']['artifacts_sha256']), 'stages': {}}
        for name, phase in (('dense-gpu-probe-v1', 'dense_probe'), ('segment-vlm-probe-v1', 'vlm_probe'), ('segment-vlm-formal-v1', 'vlm')):
            run, info, folder, summary, binding = open_stage(ROOT, ROOT / 'reports/runs' / name / 'run.json', (phase,))
            identity = json.loads((folder / 'execution_identity.json').read_text())
            matches = {n: sha(ROOT / n) == expected for n, expected in identity['source_files_sha256'].items()}
            if not all(matches.values()) or sha(ROOT / 'configs/dense_completion.json') != identity['config_sha256']:
                raise ValueError('old runtime/config identity changed')
            compatibility['stages'][name] = {'binding': binding, 'phase': phase, 'algorithm_source_matches': matches,
                'config_sha256': identity['config_sha256'], 'model_called': False}
        write_json(report / 'historical_compatibility.json', compatibility)
        base = [sys.executable, '-B', 'scripts/render_dense_bridge.py', '--repo-root', '.',
            '--dense-run', 'reports/runs/dense-gpu-probe-v1/run.json', '--prepare-run', 'reports/runs/dense-segment-prepare-v2/run.json']
        preview = ROOT / 'artifacts/dense-rendering-preview-v1'
        step('actual_probe_redraw', base + ['--vlm-run', 'reports/runs/segment-vlm-probe-v1/run.json', '--output-dir', str(preview), '--preview'])
        rejected = ROOT / 'reports/figures/dense-renderer-rejected-probe-v1'
        step('probe_as_formal_negative', base + ['--vlm-run', 'reports/runs/segment-vlm-formal-v1/run.json', '--output-dir', str(rejected)],
             expected=1, error_text='completed clean unchanged permitted stage required')
        if rejected.exists(): raise ValueError('rejected formal output was created')
        summary = json.loads((preview / 'dense_bridge_evidence.json').read_text())
        if (summary['selected_episode'], summary['selected_signal_segment'], summary['selected_source_frame']) != (1, 1, 23):
            raise ValueError('fixed actual selected example changed')
        write_json(report / 'preview_observation.json', {'scope': 'CPU redraw of old probes only; not a new model run or formal panel',
            'selected_episode': 1, 'selected_signal_segment': 1, 'selected_source_frame': 23,
            'preview_artifacts_sha256': {p.name: sha(p) for p in sorted(preview.iterdir()) if p.is_file()},
            'formal_rejection_left_no_output': True, 'model_inference_performed': False})
        record.update(status='completed', exit_code=0)
    except Exception as error:
        record.update(status='failed', exit_code=1, error={'type': type(error).__name__, 'message': str(error)})
    record.update(finished_at=now(), elapsed_seconds=time.perf_counter() - started,
        source_unchanged_during_run=before == {n: hashlib.sha256(b).hexdigest() for n, b in sources().items()},
        source_files_matched_git=len(before))
    write_json(report / 'run.json', record)
    print(json.dumps({k: record[k] for k in ('status', 'exit_code', 'source_unchanged_during_run', 'elapsed_seconds')}))
    return record['exit_code']


if __name__ == '__main__': raise SystemExit(main())
