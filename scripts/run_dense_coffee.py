"""Actually annotate every requested source frame, with bounded SAM sessions."""
from __future__ import annotations
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from embodied_data.completion_assets import verify_resource, sha256
from embodied_data.completion_io import local_directory, write_json, seal
from embodied_data.coffee_source import load_coffee_tables, episode_splits
from embodied_data.dense_source import iter_coffee_chunks
from embodied_data.dense_tracking import BoundaryAssociator, track_chunk, summarize_frames, pack_masks, DIRECTIONS
from embodied_data.incremental_outputs import atomic_json, commit_unit, verify_unit, recover_prefix, trusted_recovery_observation
from bounded_process import active_process


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--probe', action='store_true', help='First two blocks of the smallest development episode only')
    parser.add_argument('--resume-from', type=Path, help='Separate stopped run output; exact completed prefix only')
    parser.add_argument('--recovery-observation', type=Path, help='Committed stopped-prefix observation required for recovery')
    args = parser.parse_args()
    if bool(args.resume_from) != bool(args.recovery_observation): parser.error('resume path and committed observation are required together')
    # Remove potential service credentials without reading or printing values.
    for name in tuple(os.environ):
        if any(tag in name.upper() for tag in ('API_KEY', 'TOKEN', 'SECRET', 'ANTHROPIC', 'OPENAI')):
            del os.environ[name]
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', CUBLAS_WORKSPACE_CONFIG=':4096:8')
    import numpy as np
    import torch
    from embodied_data.dense_backends import DenseGroundingDetector, DenseSam2Tracker
    output = local_directory(args.output, create=True)
    config_path = ROOT / 'configs/dense_completion.json'
    config = json.loads(config_path.read_text()); config_hash = sha256(config_path)
    if config['block_frames'] != 50 or config['episodes'] != 50 or config['source_frames'] != 55000:
        raise ValueError('fixed fifty-episode dense protocol differs')
    before = verify_resource('coffee'); groups = load_coffee_tables()
    episodes = [min(i for i, split in episode_splits().items() if split == 'development')] if args.probe else list(range(50))
    started = time.perf_counter()
    detector, tracker = DenseGroundingDetector(args.device), DenseSam2Tracker(args.device)
    expected_units = [f'episode-{eid:03d}/block-{start:04d}' for eid in episodes for start in (range(0, 100, 50) if args.probe else range(0, 1100, 50))]
    source_files = ['scripts/run_dense_coffee.py', 'scripts/bounded_process.py'] + sorted(
        p.relative_to(ROOT).as_posix() for p in (ROOT / 'src/embodied_data').glob('*.py'))
    identity = {'config_sha256': config_hash, 'source': before, 'expected_units': expected_units,
                'models': {'grounding': detector.metadata(), 'sam2': tracker.metadata()},
                'source_files_sha256': {name: sha256(ROOT / name) for name in source_files}}
    atomic_json(output / 'execution_identity.json', identity)
    atomic_json(output / 'owner.json', {'pid': os.getpid()})
    recovery = recover_prefix(local_directory(args.resume_from), output, expected_units, identity, owner_alive=active_process,
                              anchored_observation=trusted_recovery_observation(args.recovery_observation, ROOT)) if args.resume_from else {'completed_units': []}
    atomic_json(output / 'recovery.json', recovery)
    if args.device == 'cuda':
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    model_loaded = time.perf_counter()
    totals, new_counts, blocks, states = Counter(), Counter(), [], {}
    for eid, start, metadata, frames in iter_coffee_chunks(groups, chunk_size=50, episode_ids=episodes,
                                                        max_chunks_per_episode=2 if args.probe else None):
        if eid not in states:
            states[eid] = BoundaryAssociator(eid, config['boundary_association_iou'])
        folder = output / f'episode-{eid:03d}' / f'block-{start:04d}'
        relative = folder.relative_to(output).as_posix()
        if relative in recovery['completed_units']:
            verify_unit(folder)
            block = json.loads((folder / 'block.json').read_text())
            saved_frames = json.loads((folder / 'frames.json').read_text())
            if len(saved_frames) != len(metadata) or any({k: row[k] for k in meta} != meta for row, meta in zip(saved_frames, metadata, strict=True)):
                raise ValueError('recovered block RGB/PTS differs from fresh source decode')
            with np.load(folder / 'masks.npz', allow_pickle=False) as arrays:
                states[eid].restore_completed_block(block, arrays)
            totals.update(block['counts']); blocks.append(block)
            print(json.dumps({'restored_completed_blocks': len(blocks), 'episode_id': eid, 'start_frame': start}), flush=True)
            continue
        folder.mkdir(parents=True)
        clock = time.perf_counter()
        detections = {}
        for direction, index in (('forward', 0), ('backward', len(frames) - 1)):
            detections[direction] = detector.detect(frames[index], text=config['grounding_text'],
                threshold=config['grounding_box_threshold'], text_threshold=config['grounding_text_threshold'],
                nms_threshold=config['grounding_nms_iou'])
        tracked = track_chunk(frames, detections, tracker)
        links = states[eid].associate(start, tracked)
        rows = summarize_frames(start, metadata, tracked, links, config['tracking_bidirectional_iou_warning'])
        np.savez_compressed(folder / 'masks.npz', **pack_masks(tracked, frames[0].shape[:2]))
        atomic_json(folder / 'frames.json', rows)
        counts = Counter(source_frames=len(frames), detection_calls=2, blocks=1)
        for direction in DIRECTIONS:
            counts['sam_frame_direction_outputs'] += tracked['calls'][direction]['model_frames']
            counts['sam_video_sessions'] += int(tracked['calls'][direction]['active_objects'] > 0)
            counts['sam_object_frame_predictions'] += tracked['calls'][direction]['active_objects'] * tracked['calls'][direction]['model_frames']
            counts.update('boundary_' + row['association'] for row in links[direction].values())
        for row in rows:
            for obj in row['objects']:
                counts.update('mask_' + view['status'] for view in obj['views'].values())
                if obj['bidirectional_iou'] is not None:
                    counts['bidirectional_comparable'] += 1
                    counts[obj['comparison_kind'] + '_comparable'] += 1
                if obj['low_consistency_candidate'] is True:
                    counts['low_consistency_candidates'] += 1
                    counts[obj['comparison_kind'] + '_low'] += 1
        if sum(counts[key] for key in ('mask_missing', 'mask_predicted_empty', 'mask_predicted_nonempty')) != len(frames) * 3 * 2:
            raise RuntimeError('frame/class/direction denominator incomplete')
        if args.device == 'cuda': torch.cuda.synchronize()
        block = {'episode_id': eid, 'split': metadata[0]['split'], 'start_frame': start,
            'end_frame_exclusive': start + len(frames), 'counts': dict(counts),
            'detections': detections, 'boundary_associations': links,
            'association_serial_after': dict(states[eid].serial),
            'endpoint_rgb_sha256': [metadata[0]['rgb_sha256'], metadata[-1]['rgb_sha256']],
            'elapsed_seconds': time.perf_counter() - clock,
            'mask_npz_sha256': sha256(folder / 'masks.npz'), 'frame_metadata_sha256': sha256(folder / 'frames.json')}
        atomic_json(folder / 'block.json', block); commit_unit(folder)
        totals.update(counts); new_counts.update(counts); blocks.append(block)
        atomic_json(output / 'progress.json', {'status': 'running', 'completed_blocks': len(blocks), 'counts': dict(totals),
                                              'last_completed_block': {'episode_id': eid, 'start_frame': start}}, replace=True)
        print(json.dumps({'completed_blocks': len(blocks), 'episode_id': eid, 'start_frame': start,
                          'counts': dict(totals), 'block_seconds': block['elapsed_seconds']}), flush=True)
        del rows, tracked, frames
    expected_frames = 100 if args.probe else 55000
    if totals['source_frames'] != expected_frames or len(blocks) != expected_frames // 50:
        raise RuntimeError('dense coverage incomplete')
    detector.verify_unchanged(); tracker.verify_unchanged()
    if verify_resource('coffee') != before or sha256(config_path) != config_hash:
        raise RuntimeError('dense input/configuration changed during run')
    result = {'status': 'completed', 'scope': 'two development blocks only' if args.probe else 'all 55000 original camera frames across fifty episodes',
        'source': before, 'config_sha256': config_hash, 'episode_ids': episodes, 'counts': dict(totals), 'blocks': blocks,
        'recovered_prefix_blocks': len(recovery['completed_units']), 'new_execution_counts': dict(new_counts), 'recovery': recovery,
        'models': {'grounding': detector.metadata(), 'sam2': tracker.metadata()},
        'model_load_seconds': model_loaded - started, 'elapsed_seconds': time.perf_counter() - started,
        'peak_gpu_allocated_bytes': torch.cuda.max_memory_allocated() if args.device == 'cuda' else None,
        'peak_gpu_reserved_bytes': torch.cuda.max_memory_reserved() if args.device == 'cuda' else None,
        'human_review': 'pending', 'source_mask_accuracy': None,
        'tracking_identity': 'SAM clip IDs plus frozen same-class adjacent endpoint mask IoU association, not semantic instance GT',
        'limitations': ['At most one detected candidate per class and direction; the gripper class does not identify both arms.',
            'A fresh memory session is used per fifty-frame block/direction; missing or low-IoU boundary association starts a new fragment.',
            'Forward/backward consistency is agreement, not independent mask accuracy.',
            'All source frames have explicit predicted/missing rows; this does not imply every class was detected on every frame.'],
        'original_data_deleted': 0}
    atomic_json(output / 'summary.json', result); seal(output)
    print(json.dumps({'status': 'completed', 'counts': result['counts'], 'seconds': result['elapsed_seconds']}), flush=True)
    return 0


if __name__ == '__main__': raise SystemExit(main())
