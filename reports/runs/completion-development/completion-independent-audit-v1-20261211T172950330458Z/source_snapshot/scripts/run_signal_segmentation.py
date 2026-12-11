"""Fit on development only; automatically segment all 50 original state series."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from embodied_data.completion_assets import verify_resource, sha256
from embodied_data.completion_io import local_directory, write_json, seal
from embodied_data.coffee_source import load_coffee_tables, episode_splits
from embodied_data.signal_segmentation import fit_thresholds, segment_signals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = local_directory(args.output, create=True)
    config_path = ROOT / 'configs/signal_segmentation.json'
    config = json.loads(config_path.read_text(encoding='utf-8')); config_hash = sha256(config_path)
    if config['gripper_state_channels'] != [6, 13] or config['fit_split'] != 'development':
        raise ValueError('fixed source channel/fit protocol differs')
    before = verify_resource('coffee'); groups = load_coffee_tables(); splits = episode_splits()
    fit = fit_thresholds([{**g, 'split': splits[g['episode_id']]} for g in groups if splits[g['episode_id']] == 'development'],
                         quantile=config['speed_quantile'], low_ratio=config['hysteresis_low_ratio'])
    write_json(output / 'fit.json', fit)
    counts = {split: Counter(episodes=0, source_frames=0, candidates=0, boundaries=0, segments=0) for split in ('development', 'validation', 'test')}
    kinds = Counter()
    for group in groups:
        eid = group['episode_id']; split = splits[eid]
        result = segment_signals(group['timestamps_s'], group['state'], fit, minimum_separation_s=config['minimum_boundary_separation_s'])
        result.update(episode_id=eid, split=split, source_identity=before, fit_input_sha256=fit['fit_input_sha256'])
        write_json(output / f'episode-{eid:03d}.json', result)
        counts[split].update(episodes=1, source_frames=result['source_frames'], candidates=len(result['candidates']), boundaries=len(result['boundaries']), segments=len(result['segments']))
        kinds.update(c['kind'] for c in result['candidates'])
    if verify_resource('coffee') != before or sha256(config_path) != config_hash:
        raise ValueError('source/protocol changed')
    summary = {'status': 'completed', 'episodes': 50, 'source_frames': 55000, 'config_sha256': config_hash, 'source': before,
               'fit': fit, 'by_split': {key: dict(value) for key, value in counts.items()}, 'candidate_kinds': dict(kinds),
               'units': 'unknown native units divided by actual seconds; not XYZ m/s',
               'atomic_action_boundary_accuracy': None, 'physical_open_closed_calibration': None,
               'human_review': 'pending', 'original_data_deleted': 0,
               'limitations': ['candidate segmentation may over/under-segment', 'statistical thresholds are not physical or semantic truth', 'same full source time series, not VLM sample timestamps']}
    write_json(output / 'summary.json', summary); seal(output)
    print(json.dumps({'status': 'completed', 'episodes': 50, 'source_frames': 55000, 'by_split': summary['by_split'], 'candidate_kinds': summary['candidate_kinds']}), flush=True)
    return 0


if __name__ == '__main__': raise SystemExit(main())
