"""Run prompt-conditioned SAM2 candidates or the independent synthetic mask-QC benchmark."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import html
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from embodied_data.mask_quality import MaskQCConfig, audit_tracks, encode_mask, decode_mask
from embodied_data.mask_benchmark import run_mask_benchmark
from embodied_data.quality import read_json, split_group, verify_split_isolation
from embodied_data.lerobot_adapter import REVISION, verify_dataset_files


def write_json(path, value):
    with Path(path).open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def write_jsonl(path, values):
    with Path(path).open('x', encoding='utf-8', newline='\n') as stream:
        for value in values:
            stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')


def load_settings(path):
    settings = read_json(path)
    if not isinstance(settings, dict) or set(settings) != {'frame_indices', 'mask_quality'}:
        raise ValueError('segmentation config has missing or unexpected fields')
    indices = settings['frame_indices']
    if (type(indices) is not list or not 2 <= len(indices) <= 32
            or any(type(i) is not int or not 0 <= i < 500 for i in indices)
            or indices != sorted(set(indices)) or indices[0] != 0):
        raise ValueError('frame_indices must be 2..32 increasing unique source indices starting at 0')
    if type(settings['mask_quality']) is not dict:
        raise ValueError('mask_quality must be an object')
    config = MaskQCConfig(**settings['mask_quality'])
    return indices, config


def load_prompts(path):
    value = read_json(path)
    if (not isinstance(value, dict) or type(value.get('schema_version')) is not int or value.get('schema_version') != 1 or value.get('source_revision') != REVISION
            or value.get('human_review_status') != 'pending' or type(value.get('prompt_source')) is not str
            or not value['prompt_source'].strip()):
        raise ValueError('prompt provenance/revision/review state is invalid')
    episodes = value.get('episodes')
    if set(value) != {'schema_version', 'source_revision', 'coordinate_system', 'prompt_source', 'human_review_status', 'objects', 'episodes'}:
        raise ValueError('unexpected prompt manifest fields')
    if value['coordinate_system'] != 'original 640x480 RGB pixel x,y; origin top-left':
        raise ValueError('prompt coordinate system must be original 640x480 RGB pixel x,y; origin top-left')
    if (type(value['objects']) is not list or len(value['objects']) != 2
            or any(type(o) is not dict or set(o) != {'object_id', 'description'} or type(o['object_id']) is not int
                   or type(o['description']) is not str or not o['description'].strip() for o in value['objects'])
            or [o['object_id'] for o in value['objects']] != [1, 2]):
        raise ValueError('object definitions are invalid')
    if (type(episodes) is not list or len(episodes) != 3 or any(type(e) is not dict or type(e.get('episode_index')) is not int for e in episodes)
            or [e.get('episode_index') for e in episodes] != [0, 1, 2]):
        raise ValueError('prompts must cover the three pinned episodes in order')
    for episode in episodes:
        if set(episode) != {'episode_index', 'frame_index', 'prompts'}:
            raise ValueError('unexpected episode prompt fields')
        if type(episode.get('frame_index')) is not int or episode.get('frame_index') != 0 or type(episode.get('prompts')) is not list:
            raise ValueError('prompts must condition original frame 0')
        if (any(type(p) is not dict or type(p.get('object_id')) is not int for p in episode['prompts'])
                or [p.get('object_id') for p in episode['prompts']] != [1, 2]):
            raise ValueError('two distinct, stable object IDs are required')
        for prompt in episode['prompts']:
            if set(prompt) != {'object_id', 'points', 'labels'}:
                raise ValueError('unexpected object prompt fields')
            points, labels = prompt.get('points'), prompt.get('labels')
            if (type(points) is not list or not 1 <= len(points) <= 16 or type(labels) is not list
                    or len(labels) != len(points) or 1 not in labels):
                raise ValueError('each object needs bounded aligned points/labels and a positive point')
            for point, label in zip(points, labels):
                if (type(point) is not list or len(point) != 2
                        or any(type(x) not in (int, float) for x in point)
                        or not 0 <= point[0] < 640 or not 0 <= point[1] < 480
                        or type(label) is not int or label not in (0, 1)):
                    raise ValueError('invalid prompt coordinates or labels')
    return value


def extract_frames(video_path, indices):
    import av
    rgb, manifest = [], []
    with av.open(str(video_path)) as container:
        if len(container.streams.video) != 1:
            raise ValueError('expected one video stream')
        for index, frame in enumerate(container.decode(video=0)):
            if index > indices[-1]: break
            if index not in indices: continue
            if (frame.width, frame.height) != (640, 480):
                raise ValueError('source prompt resolution does not match decoded frame')
            base = frame.time_base or container.streams.video[0].time_base
            if frame.pts is None or base is None:
                raise ValueError('selected source frame has no real PTS/time base')
            array = frame.to_ndarray(format='rgb24')
            rgb.append(array)
            manifest.append({'sample_index': len(rgb) - 1, 'frame_index': index,
                'timestamp': float(frame.pts * base), 'pts': frame.pts, 'time_base': str(base),
                'rgb_sha256': hashlib.sha256(array.tobytes()).hexdigest(), 'width': frame.width, 'height': frame.height})
    if len(rgb) != len(indices):
        raise ValueError('selected source frames are missing')
    if any(b['timestamp'] <= a['timestamp'] for a, b in zip(manifest, manifest[1:])):
        raise ValueError('selected source timestamps are not strictly increasing')
    return rgb, manifest


def visuals(directory, arrays, frames, episode_index):
    import numpy as np
    from PIL import Image, ImageDraw
    directory.mkdir()
    names = []
    colors = {1: (255, 210, 0), 2: (0, 230, 255)}
    for array, frame in zip(arrays, frames):
        image = Image.fromarray(array).convert('RGBA')
        for obj in frame['objects']:
            mask = np.array(decode_mask(obj['mask']), dtype=np.uint8)
            overlay = np.zeros((array.shape[0], array.shape[1], 4), dtype=np.uint8)
            overlay[:, :, :3] = colors[obj['object_id']]
            overlay[:, :, 3] = mask * 130
            image = Image.alpha_composite(image, Image.fromarray(overlay))
        image = image.convert('RGB')
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 0, 640, 22), fill='black')
        draw.text((6, 5), f"ep{episode_index} frame {frame['frame_index']} PTS {frame['timestamp']:.3f}s | SAM2 candidate, no human mask truth", fill='white')
        name = f"frame-{frame['frame_index']:04d}.png"
        image.save(directory / name)
        names.append(name)
    return names


def public_html(path, report):
    safe = html.escape(json.dumps(report, ensure_ascii=False, indent=2))
    path.write_text("<!doctype html><html lang='en'><meta charset='utf-8'><title>Day 3 segmentation evidence</title>"
        "<style>body{font:16px system-ui;max-width:1100px;margin:32px auto;padding:20px}pre{white-space:pre-wrap;background:#f4f6fa;padding:20px}</style>"
        "<h1>SAM2 candidate and mask-QC summary</h1><p>Stability flags are review candidates, not ground-truth segmentation accuracy or task failure.</p>"
        '<pre>' + safe + '</pre></html>', encoding='utf-8', newline='\n')


def run(mode, output, config_path, prompts_path, model_dir, data_dir):
    output = output.resolve()
    if output.exists():
        raise ValueError('output exists; choose a new directory to preserve previous evidence')
    if mode == 'source' and not output.is_relative_to((ROOT / 'data/processed').resolve()):
        raise ValueError('source images/masks must stay under ignored data/processed')
    indices, config = load_settings(config_path)
    config_hash = hashlib.sha256(config_path.read_bytes()).hexdigest()
    common = {'schema_version': 1, 'mode': mode, 'config_sha256': config_hash,
              'mask_quality': asdict(config), 'is_model_training': False,
              'limitations': ['Two-dimensional candidate masks, not metric geometry/contact/6D pose.',
                'Temporal IoU is consistency, not accuracy against independent object masks.',
                'Rule flags request review; real motion, occlusion and recovery can trigger them.',
                'No source ground-truth masks or anomaly labels; no real accuracy/recall claim.']}
    if mode == 'synthetic':
        fixture = ROOT / 'data/samples/episodes.json'
        before = fixture.read_bytes()
        parents = read_json(fixture)
        verify_split_isolation(parents)
        cases, predictions, benchmark = run_mask_benchmark(parents, config)
        output.mkdir(parents=True)
        write_jsonl(output / 'cases.jsonl', cases)
        write_jsonl(output / 'predictions.jsonl', [{'case_id': c['case_id'], **p} for c, p in zip(cases, predictions)])
        if before != fixture.read_bytes(): raise ValueError('synthetic parent fixture changed')
        common.update(source_type='original_synthetic_masks', model_inference_performed=False,
            input_sha256={'data/samples/episodes.json': hashlib.sha256(before).hexdigest()},
            original_parent_count=len(parents), case_count=len(cases), benchmark=benchmark,
            input_unchanged_during_run=True,
            synthetic_scope='Small repeated analytic rectangles verify QC logic; not a SAM2 accuracy benchmark.')
    else:
        prompt_hash = hashlib.sha256(prompts_path.read_bytes()).hexdigest()
        prompts = load_prompts(prompts_path)
        source_hashes = verify_dataset_files(data_dir)
        from embodied_data.sam2_backend import Sam2Tracker
        tracker = Sam2Tracker(model_dir)
        output.mkdir(parents=True)
        reports, frame_maps, review_entries = [], [], []
        overview_tiles = []
        from PIL import Image, ImageDraw
        for item in prompts['episodes']:
            episode = item['episode_index']
            arrays, frame_map = extract_frames(data_dir / f'videos/chunk-000/observation.images.top/episode_{episode:06d}.mp4', indices)
            predictions = list(tracker.track(arrays, item['prompts']))
            if len(predictions) != len(arrays): raise ValueError('model did not return every sampled frame')
            frames = []
            for position, (prediction, source) in enumerate(zip(predictions, frame_map)):
                if prediction['sample_index'] != position: raise ValueError('model frame ordering differs')
                if [o['object_id'] for o in prediction['objects']] != [p['object_id'] for p in item['prompts']]:
                    raise ValueError('model object IDs differ from the prompted objects')
                objects = []
                for obj in prediction['objects']:
                    mask = obj['mask']
                    if mask.shape != (480, 640) or str(mask.dtype) != 'bool':
                        raise ValueError('model mask must be original-resolution boolean H,W')
                    objects.append({'object_id': obj['object_id'], 'mask': encode_mask(mask.tolist())})
                frames.append({'frame_index': source['frame_index'], 'timestamp': source['timestamp'],
                               'width': 640, 'height': 480, 'objects': objects})
            quality = audit_tracks(frames, config)
            prompt_checks = []
            first_masks = {o['object_id']: o['mask'] for o in predictions[0]['objects']}
            for prompt in item['prompts']:
                for point, label in zip(prompt['points'], prompt['labels']):
                    contains = bool(first_masks[prompt['object_id']][int(point[1]), int(point[0])])
                    prompt_checks.append(contains == bool(label))
            episode_name = f'episode-{episode:06d}'
            episode_dir = output / episode_name
            episode_dir.mkdir()
            write_json(episode_dir / 'frame_map.json', frame_map)
            write_json(episode_dir / 'prompts.json', {'provenance': prompts['prompt_source'], 'human_review_status': 'pending', **item})
            write_jsonl(episode_dir / 'masks.jsonl', frames)
            write_json(episode_dir / 'quality.json', quality)
            names = visuals(episode_dir / 'overlays', arrays, frames, episode)
            for position in (0, len(frames) // 2, len(frames) - 1):
                with Image.open(episode_dir / 'overlays' / names[position]) as image:
                    tile = image.resize((320, 240))
                overview_tiles.append(tile)
                review_entries.append({'episode_index': episode, 'sample_index': position,
                    'frame_index': frames[position]['frame_index'], 'overlay': episode_name + '/overlays/' + names[position],
                    'decision': None, 'reviewer': None, 'notes': None})
            group = f'aloha-{episode:06d}'
            reports.append({'episode_index': episode, 'group_id': group, 'split': split_group(group),
                'initial_prompt_points': len(prompt_checks), 'initial_prompt_points_respected': sum(prompt_checks),
                'prompt_check_scope': 'candidate obeys supplied point labels; not segmentation ground truth', **quality['summary']})
            frame_maps.extend(frame_map)
            print(json.dumps({'progress': 'clip_completed', 'episode_index': episode, 'sampled_frames': len(frames),
                              'mask_records': sum(len(f['objects']) for f in frames)}), file=sys.stderr, flush=True)
        sheet = Image.new('RGB', (960, 760), 'white')
        shown = ','.join(str(indices[p]) for p in (0, len(indices) // 2, len(indices) - 1))
        ImageDraw.Draw(sheet).text((10, 8), f'SAM2 candidates | episodes 0,1,2; frames {shown} | yellow=object 1, cyan=object 2 | human review pending', fill='black')
        for i, tile in enumerate(overview_tiles): sheet.paste(tile, ((i % 3) * 320, 40 + (i // 3) * 240))
        sheet.save(output / 'review-sheet.png')
        write_json(output / 'review.template.json', {'schema_version': 1, 'status': 'pending',
            'instruction': 'Qualitative review only. This template is not pixel-level ground truth.', 'entries': review_entries})
        if source_hashes != verify_dataset_files(data_dir) or prompt_hash != hashlib.sha256(prompts_path.read_bytes()).hexdigest():
            raise ValueError('source or prompts changed during inference')
        tracker.verify_unchanged()
        flags = Counter()
        for report in reports: flags.update(report.get('flags_count', {}))
        common.update(source_type='simulation', model_inference_performed=True,
            source_revision=REVISION, input_sha256=source_hashes, prompt_config_sha256=prompt_hash,
            model=tracker.metadata(), source_episode_count=3, sampled_frame_count=len(frame_maps),
            object_mask_count=sum(r['record_count'] for r in reports), frame_indices=indices,
            input_unchanged_during_run=True, mask_qc_flags=dict(sorted(flags.items())), episodes=reports,
            prompt_source=prompts['prompt_source'], human_review_status='pending',
            source_mask_accuracy=None, source_anomaly_recall=None,
            sampling='Original frame indices, actual decoded PTS; this is sparse video, not all 1500 frames.',
            prompt_protocol='Two positive initial-frame object prompts per clip; prompt-conditioned inference, not autonomous object discovery.')
    if config_hash != hashlib.sha256(config_path.read_bytes()).hexdigest(): raise ValueError('config changed')
    write_json(output / 'summary.json', common)
    public_html(output / 'report.html', common)
    return common


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('synthetic', 'source'), default='synthetic')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/day3.json')
    parser.add_argument('--prompts', type=Path, default=ROOT / 'configs/day3_source_prompts.json')
    parser.add_argument('--model-dir', type=Path, default=ROOT / 'checkpoints/sam2-tiny')
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data/raw/aloha-v21')
    args = parser.parse_args()
    try:
        print(json.dumps(run(args.mode, args.output, args.config, args.prompts, args.model_dir, args.data_dir), indent=2, allow_nan=False))
        return 0
    except Exception as exc:
        print(f'segmentation failed: {type(exc).__name__}: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
