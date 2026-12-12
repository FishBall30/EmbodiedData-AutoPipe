"""Bind all signal segments, then extract fixed start/middle/end VLM inputs."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from embodied_data.completion_assets import sha256, verify_resource
from embodied_data.completion_io import local_directory, write_json, verify, seal
from embodied_data.coffee_source import load_coffee_tables
from embodied_data.dense_source import iter_coffee_chunks
from embodied_data.segment_frames import build_segment_plan


def checked_signal_run(path):
    path = Path(path).resolve()
    if not path.is_relative_to(ROOT / 'reports/runs'):
        raise ValueError('signal receipt must be an archived repository run')
    relative = path.relative_to(ROOT).as_posix()
    blob = subprocess.check_output(['git', 'show', 'HEAD:' + relative], cwd=ROOT)
    if blob != path.read_bytes():
        raise ValueError('signal run must match committed original bytes')
    record = json.loads(blob)
    if record.get('status') != 'completed' or record.get('phase') != 'signal' or record.get('exit_code') != 0 or record.get('working_tree_clean') is not True or record.get('source_unchanged_during_run') is not True:
        raise ValueError('successful clean unchanged signal run required')
    info = record['outputs']['signal']
    directory = local_directory(ROOT / info['path'])
    actual = {p.relative_to(directory).as_posix(): sha256(p) for p in sorted(directory.rglob('*')) if p.is_file()}
    if actual != info['artifacts_sha256']:
        raise ValueError('signal outputs differ from original receipt')
    verify(directory)
    return record, directory, actual


def main():
    from PIL import Image
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--signal-run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    record, signal, identity = checked_signal_run(args.signal_run)
    output = local_directory(args.output, create=True)
    config_path = ROOT / 'configs/dense_completion.json'
    config = json.loads(config_path.read_text()); config_hash = sha256(config_path)
    source = verify_resource('coffee')
    episodes = [json.loads((signal / f'episode-{eid:03d}.json').read_text()) for eid in range(50)]
    if any(row['source_identity'] != source for row in episodes):
        raise ValueError('signal source differs from exact current camera tables')
    plan = build_segment_plan(episodes, per_episode=config['segment_selection']['maximum_per_episode'], seed=config['seed'])
    groups = load_coffee_tables()
    for segment in plan['segments']:
        times = groups[segment['episode_id']]['timestamps_s']
        if abs(segment['start_s'] - times[segment['start_frame']]) > 1e-9 or abs(segment['end_s'] - times[segment['end_frame']]) > 1e-9:
            raise ValueError('signal segment timestamps differ from source table')
    selected = [row for row in plan['segments'] if row['selected_for_vlm']]
    wanted = {(row['episode_id'], index) for row in selected for index in row['unique_frame_ids']}
    found = {}
    for eid, _, metadata, frames in iter_coffee_chunks(groups):
        for meta, rgb in zip(metadata, frames, strict=True):
            key = (eid, meta['frame_id'])
            if key not in wanted:
                continue
            relative = f'episode-{eid:03d}/frame-{meta["frame_id"]:04d}.png'
            path = output / relative; path.parent.mkdir(exist_ok=True)
            Image.fromarray(rgb).save(path)
            found[key] = {**meta, 'image': relative, 'file_sha256': sha256(path)}
    if set(found) != wanted:
        raise RuntimeError('not every selected actual source frame was decoded')
    for segment in selected:
        segment['frames'] = [found[(segment['episode_id'], i)] for i in segment['unique_frame_ids']]
    if checked_signal_run(args.signal_run)[2] != identity or verify_resource('coffee') != source or sha256(config_path) != config_hash:
        raise RuntimeError('segment preparation inputs changed')
    plan.update(source=source, signal_run_sha256=sha256(args.signal_run), signal_code_commit=record['code_commit'],
                signal_artifacts_sha256=identity, config_sha256=config_hash, source_decoded_frames=55000,
                selected_unique_images=len(found), human_review='pending', semantic_truth=None)
    write_json(output / 'segment_plan.json', plan)
    summary = {k: v for k, v in plan.items() if k not in ('segments', 'signal_artifacts_sha256')}
    summary.update(status='completed', plan_sha256=sha256(output / 'segment_plan.json'),
                   scope='all signal candidate bounds; at most two fixed selected segments per episode for actual start/middle/end frame input')
    write_json(output / 'summary.json', summary); seal(output)
    print(json.dumps({k: summary[k] for k in ('status', 'episodes', 'candidate_segments', 'selected_segments', 'selected_unique_images')}), flush=True)
    return 0


if __name__ == '__main__': raise SystemExit(main())
