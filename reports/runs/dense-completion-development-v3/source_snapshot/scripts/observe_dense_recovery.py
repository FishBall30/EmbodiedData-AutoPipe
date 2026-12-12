"""Freeze a stopped run's raw-prefix hashes for Git-anchored recovery."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from record_run import ROOT, now
from bounded_process import active_process

sys.path.insert(0, str(ROOT / 'src'))
from embodied_data.incremental_outputs import observe_prefix, atomic_json, digest_file
from embodied_data.completion_io import local_directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original-run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='New reports/runs observation directory; commit before using')
    args = parser.parse_args()
    original = args.original_run.resolve(); output = args.output.resolve()
    if not original.is_relative_to(ROOT / 'reports/runs') or not output.is_relative_to(ROOT / 'reports/runs') or output == ROOT / 'reports/runs':
        raise ValueError('run/observation paths must stay under reports/runs')
    raw = original.read_bytes(); record = json.loads(raw)
    if record.get('phase') not in ('dense_probe', 'dense', 'vlm_probe', 'vlm') or record.get('working_tree_clean') is not True:
        raise ValueError('original clean recorded model phase required')
    pid = record.get('record_owner_pid')
    if type(pid) is not int or pid <= 0 or active_process(pid):
        raise ValueError('original recording process may still be active')
    source = local_directory(ROOT / record['planned_raw_output'])
    identity = json.loads((source / 'execution_identity.json').read_text())
    # Bind the runtime code fingerprints to the recorded immutable code commit.
    for name, expected in identity['source_files_sha256'].items():
        blob = subprocess.check_output(['git', 'show', record['code_commit'] + ':' + name], cwd=ROOT)
        if hashlib.sha256(blob).hexdigest() != expected:
            raise ValueError('recorded code identity does not match Git source')
    source_manifest_path = original.parent / 'source_manifest.json'
    source_manifest = json.loads(source_manifest_path.read_text())
    for name, expected in source_manifest.items():
        blob = subprocess.check_output(['git', 'show', record['code_commit'] + ':' + name], cwd=ROOT)
        if hashlib.sha256(blob).hexdigest() != expected:
            raise ValueError('original formal source manifest does not match Git')
    prefix = observe_prefix(source, identity['expected_units'], identity, owner_alive=active_process)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'original_run.json').write_bytes(raw)
    shutil.copyfile(source_manifest_path, output / 'original_source_manifest.json')
    streams = {}
    for path in sorted(original.parent.glob('*.txt')):
        destination = output / 'original_streams' / path.name; destination.parent.mkdir(exist_ok=True)
        before = digest_file(path); shutil.copyfile(path, destination)
        if digest_file(destination) != before or digest_file(path) != before:
            raise ValueError('original stream changed during observation')
        streams[path.name] = before
    if original.read_bytes() != raw or digest_file(source_manifest_path) != digest_file(output / 'original_source_manifest.json'):
        raise ValueError('original run changed during observation')
    if observe_prefix(source, identity['expected_units'], identity, owner_alive=active_process) != prefix:
        raise ValueError('raw prefix changed during observation')
    observation = {'schema_version': 'stopped-model-prefix-v1', 'observed_at': now(),
        'observer_source_sha256': digest_file(__file__), 'original_run_path': original.relative_to(ROOT).as_posix(),
        'original_run_sha256': hashlib.sha256(raw).hexdigest(), 'original_code_commit': record['code_commit'],
        'original_report_status': record['status'], 'original_exit_code': record.get('exit_code'),
        'exit_interpretation': 'no recorded final exit; stopped owner observation does not infer a successful or failed exit' if record['status'] == 'running' else 'preserved recorded exit',
        'recorder_owner_pid': pid, 'recorder_owner_observed_dead': True, 'output_owner_observed_dead': True,
        'original_streams_sha256': streams, 'prefix': prefix,
        'required_next_step': 'Commit this observation and unchanged captured evidence before passing it to a recovery command.',
        'not_claimed': 'This observation preserves existing bytes, not a second model execution, a human review or authentication against changes before observation.'}
    atomic_json(output / 'observation.json', observation)
    print(json.dumps({'observation': str(output / 'observation.json'), 'completed_prefix_units': len(prefix['completed_units']),
                      'original_status': record['status'], 'not_yet_committed': True}), flush=True)
    return 0


if __name__ == '__main__': raise SystemExit(main())
