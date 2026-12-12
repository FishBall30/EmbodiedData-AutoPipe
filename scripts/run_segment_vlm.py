"""Actual local VLM calls for a frozen signal-derived keyframe selection."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from embodied_data.completion_assets import sha256, verify_resource
from embodied_data.completion_io import local_directory, write_json, verify, seal, safe_member
from embodied_data.incremental_outputs import atomic_json, commit_unit, verify_unit, recover_prefix, trusted_recovery_observation
from embodied_data.coffee_source import load_coffee_tables
from embodied_data.semantic_quality import signal_consistency
from bounded_process import active_process


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--probe', action='store_true', help='One preselected segment from smallest development episode only')
    parser.add_argument('--resume-from', type=Path, help='Separate stopped output with exact completed-call prefix')
    parser.add_argument('--recovery-observation', type=Path, help='Committed stopped-prefix observation required for recovery')
    args = parser.parse_args()
    if bool(args.resume_from) != bool(args.recovery_observation): parser.error('resume path and committed observation are required together')
    for key in tuple(os.environ):
        if any(tag in key.upper() for tag in ('API_KEY', 'TOKEN', 'SECRET', 'ANTHROPIC', 'OPENAI')): del os.environ[key]
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', CUBLAS_WORKSPACE_CONFIG=':4096:8')
    import numpy as np
    from PIL import Image
    from embodied_data.vlm_backend import QwenVisualAnnotator
    prepared = local_directory(args.prepared); before = verify(prepared)
    output = local_directory(args.output, create=True)
    plan_path = prepared / 'segment_plan.json'; plan = json.loads(plan_path.read_text()); plan_hash = sha256(plan_path)
    config_path = ROOT / 'configs/dense_completion.json'; config = json.loads(config_path.read_text()); config_hash = sha256(config_path)
    if config_hash != plan['config_sha256'] or verify_resource('coffee') != plan['source']:
        raise ValueError('prepared source or frozen configuration differs')
    groups = load_coffee_tables()
    if config['signal_consistency']['gripper_channels'] != [6, 13]: raise ValueError('fixed source signal channels differ')
    selected = [row for row in plan['segments'] if row['selected_for_vlm']]
    if len(selected) != plan['selected_segments'] or len({(r['episode_id'], r['segment_index']) for r in selected}) != len(selected):
        raise ValueError('duplicate/missing selected segment identity')
    if args.probe:
        selected = [min((r for r in selected if r['split'] == 'development'), key=lambda r: (r['episode_id'], r['segment_index']))]
    model = QwenVisualAnnotator(device=args.device, max_new_tokens=config['vlm']['maximum_new_tokens'], max_pixels=config['vlm']['max_pixels_per_frame'])
    model_metadata = model.metadata()
    model_metadata['input_protocol'] = '2..3 unique source boundary images per selected signal segment with actual episode timestamps; no full-video claim'
    source_files = ['scripts/run_segment_vlm.py', 'scripts/bounded_process.py'] + sorted(
        p.relative_to(ROOT).as_posix() for p in (ROOT / 'src/embodied_data').glob('*.py'))
    expected_units = [f'episode-{r["episode_id"]:03d}-segment-{r["segment_index"]:04d}' for r in selected]
    identity = {'config_sha256': config_hash, 'plan_sha256': plan_hash, 'prepared_artifacts': before,
                'models': model_metadata, 'expected_units': expected_units,
                'source_files_sha256': {name: sha256(ROOT / name) for name in source_files}}
    atomic_json(output / 'execution_identity.json', identity); atomic_json(output / 'owner.json', {'pid': os.getpid()})
    recovery = recover_prefix(local_directory(args.resume_from), output, expected_units, identity, owner_alive=active_process,
                              anchored_observation=trusted_recovery_observation(args.recovery_observation, ROOT)) if args.resume_from else {'completed_units': []}
    atomic_json(output / 'recovery.json', recovery)
    results = []
    for segment in selected:
        name = f'episode-{segment["episode_id"]:03d}-segment-{segment["segment_index"]:04d}'
        folder = output / name
        if name in recovery['completed_units']:
            verify_unit(folder)
            saved = json.loads((folder / 'raw.json').read_text())
            if saved['source_signal_segment'] != segment:
                raise ValueError('recovered call selection changed')
            results.append(json.loads((folder / 'summary.json').read_text()))
            print(json.dumps({'recovered_call': name, 'valid_strict_json': results[-1]['valid_strict_json']}), flush=True)
            continue
        folder.mkdir()
        frames = []
        if [f['frame_id'] for f in segment['frames']] != segment['unique_frame_ids']:
            raise ValueError('prepared frame order differs from frozen selection')
        for item in segment['frames']:
            path = safe_member(prepared, item['image'])
            if sha256(path) != item['file_sha256']:
                raise ValueError('prepared image file changed')
            with Image.open(path) as picture: rgb = np.array(picture.convert('RGB'))
            if hashlib.sha256(rgb.tobytes(order='C')).hexdigest() != item['rgb_sha256']:
                raise ValueError('prepared image pixels differ from source decode')
            frames.append(rgb)
        timestamps = [f['episode_timestamp_s'] for f in segment['frames']]
        result = model.annotate(frames, timestamps)
        result.update(episode_id=segment['episode_id'], segment_index=segment['segment_index'], split=segment['split'],
                      source_signal_segment=segment, input_frame_role='actual signal candidate start/middle/end boundary views')
        if result['input_rgb_sha256'] != [f['rgb_sha256'] for f in segment['frames']]:
            raise ValueError('actual model request image identity differs')
        mapped = []
        for item in result['parsed']['segments'] if result['parsed'] else []:
            a, b = item['start_frame'], item['end_frame']
            mapped.append({**item, 'source_start_frame': segment['unique_frame_ids'][a], 'source_end_frame': segment['unique_frame_ids'][b],
                           'source_start_s': timestamps[a], 'source_end_s': timestamps[b], 'semantic_ground_truth': False})
        result['source_mapped_model_segments'] = mapped
        consistency = signal_consistency(result['parsed'], groups[segment['episode_id']]['state'], segment['unique_frame_ids'],
                                         change_threshold=config['signal_consistency']['native_change_threshold']) if result['parsed'] else []
        result['signal_consistency'] = {'model_format_status': 'valid' if result['parsed'] is not None else 'format_failed_not_evaluable',
            'model_segments': len(mapped), 'checks': consistency,
            'counts': dict(Counter(row['status'] for row in consistency)), 'physical_open_closed_or_contact_truth': None,
            'threshold_native_units': config['signal_consistency']['native_change_threshold']}
        atomic_json(folder / 'raw.json', result)
        summary = {k: result[k] for k in ('episode_id', 'segment_index', 'split', 'parse_error', 'finish_reason', 'input_tokens', 'output_tokens', 'elapsed_seconds', 'peak_gpu_allocated_bytes')}
        summary.update(valid_strict_json=result['parsed'] is not None, raw_record=name + '/raw.json', raw_record_sha256=sha256(folder / 'raw.json'),
                       source_frame_ids=segment['unique_frame_ids'], input_rgb_sha256=result['input_rgb_sha256'],
                       signal_consistency=result['signal_consistency'])
        atomic_json(folder / 'summary.json', summary); commit_unit(folder)
        results.append(summary); print(json.dumps(summary), flush=True)
    model.verify_unchanged()
    if verify(prepared) != before or sha256(plan_path) != plan_hash or sha256(config_path) != config_hash:
        raise RuntimeError('prepared input/configuration changed during VLM')
    metadata = model_metadata
    consistency_totals = Counter()
    for row in results: consistency_totals.update(row['signal_consistency']['counts'])
    summary = {'status': 'completed', 'probe': args.probe, 'plan_sha256': plan_hash, 'prepared_artifacts': before,
        'source': plan['source'], 'candidate_segments': plan['candidate_segments'], 'planned_selected_segments': plan['selected_segments'],
        'actual_calls': len(results), 'calls': results, 'valid_strict_json': sum(r['valid_strict_json'] for r in results),
        'new_model_calls': len(results) - len(recovery['completed_units']), 'recovered_calls': len(recovery['completed_units']), 'recovery': recovery,
        'signal_consistency_denominators': {'all_model_calls': len(results), 'format_failed_calls': sum(not r['valid_strict_json'] for r in results),
            'valid_calls_without_model_segments': sum(r['valid_strict_json'] and r['signal_consistency']['model_segments'] == 0 for r in results),
            'valid_model_segments': sum(r['signal_consistency']['model_segments'] for r in results), 'status_counts': dict(consistency_totals),
            'physical_open_closed_or_contact_truth': None},
        'models': metadata, 'unselected_status': 'not annotated by this VLM run', 'human_review': 'pending',
        'semantic_action_boundary_accuracy': None, 'scope': 'one development probe' if args.probe else 'frozen maximum two signal-derived segments per each of fifty episodes',
        'limitations': ['Signal boundaries and model actions are candidates, not independent semantic truth.',
            'Source frame bounds/timestamps are observations; interior end boundary belongs to the next [start,end) segment.',
            'Raw malformed/truncated outputs are retained without repair or success-based retry.']}
    atomic_json(output / 'summary.json', summary); seal(output)
    print(json.dumps({'status': 'completed', 'actual_calls': len(results), 'valid_strict_json': summary['valid_strict_json']}), flush=True)
    return 0


if __name__ == '__main__': raise SystemExit(main())
