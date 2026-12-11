"""Day 5: real relative depth on verified SAM candidates; calibrated synthetic geometry."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import html
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from embodied_data.depth_quality import (relative_values, normalized_relative,
    depth_statistics, edge_agreement, edges)
from embodied_data.mask_quality import decode_mask
from record_run import artifacts
from run_segmentation import write_json, extract_frames

REFERENCE = ROOT / 'reports/runs/20261207T172216669256+0800-day4/run.json'


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_config(path):
    value = json.loads(Path(path).read_text(encoding='utf-8'))
    keys = {'schema_version', 'episode_indices', 'frame_indices', 'rgb_edge_threshold',
            'depth_edge_threshold', 'edge_tolerance_pixels', 'source_geometry_policy'}
    if type(value) is not dict or set(value) != keys:
        raise ValueError('invalid Day5 config keys')
    if type(value['schema_version']) is not int or value['schema_version'] != 1:
        raise ValueError('unsupported config version')
    for key, expected in [('episode_indices', list(range(10))), ('frame_indices', [0,120,240,360,480])]:
        if (type(value[key]) is not list or any(type(i) is not int for i in value[key])
                or value[key] != expected): raise ValueError('fixed sampling contract differs: ' + key)
    for key in ('rgb_edge_threshold', 'depth_edge_threshold'):
        if type(value[key]) not in (float, int) or not 0 < value[key] <= 1:
            raise ValueError('invalid edge threshold')
    if type(value['edge_tolerance_pixels']) is not int or not 0 <= value['edge_tolerance_pixels'] <= 4:
        raise ValueError('invalid edge pixel tolerance')
    if value['source_geometry_policy'] != 'unavailable_without_metric_depth_and_calibration':
        raise ValueError('source geometry policy cannot invent calibration')
    return value


def local_directory(path):
    path = Path(path).resolve()
    base = (ROOT / 'data/processed').resolve()
    if path == base or not path.is_relative_to(base):
        raise ValueError('source assets must stay under ignored data/processed')
    return path


def validate_review(review_dir):
    """Bind every reused candidate and RGB to the historical verified run."""
    review_dir = local_directory(review_dir)
    reference = json.loads(REFERENCE.read_text(encoding='utf-8'))
    expected = reference['outputs']['source']['artifacts_sha256']
    actual = artifacts(review_dir)
    if not expected or actual != expected:
        raise ValueError('review artifacts differ from the frozen Day4 reference')
    return actual


def panel(rgb, masks, depth, settings, title):
    """Display-only per-frame scaling; raw float arrays are saved separately."""
    normalized = normalized_relative(depth)
    overlay = rgb.astype(np.float64).copy()
    for mask, color in zip(masks, ((255,210,0),(0,230,255))):
        overlay[mask] = .5*overlay[mask] + .5*np.array(color)
    heat = np.stack((normalized, 1-np.abs(2*normalized-1), 1-normalized), axis=2)
    heat = np.clip(heat*255, 0, 255).astype(np.uint8)
    redges = edges(rgb.astype(np.float64).mean(axis=2)/255, settings['rgb_edge_threshold'])
    dedges = edges(normalized, settings['depth_edge_threshold'])
    edge_rgb = np.zeros_like(rgb); edge_rgb[redges] = [0,255,0]; edge_rgb[dedges] = [255,0,255]
    edge_rgb[redges & dedges] = [255,255,255]
    height, width = depth.shape
    canvas = Image.new('RGB', (2*width, 2*(height+28)+48), 'black')
    draw = ImageDraw.Draw(canvas)
    for i, (array, label) in enumerate(zip((rgb, overlay.astype(np.uint8), heat, edge_rgb),
        ('RGB | simulation', 'SAM2 candidates | human review pending',
         'Relative depth | per-frame min/max, NO meters', 'Edges: RGB green / depth magenta | heuristic'))):
        x, y = (i%2)*width, (i//2)*(height+28)
        draw.text((x+6,y+6), label, fill='white')
        canvas.paste(Image.fromarray(array), (x,y+28))
    draw.text((6, 2*(height+28)+5), title, fill='white')
    draw.text((6, 2*(height+28)+25), 'No metric depth/calibration: no metric cloud | No independent GT: no accuracy | No 6D/contact', fill='white')
    return canvas


def synthetic_edges():
    depth = np.zeros((4, 8)); depth[:, 3:] = 2
    cases = []
    for name, position, tolerance, expected in [('aligned',3,0,1.0), ('shifted',4,0,0.0),
            ('shifted_with_tolerance',4,1,1.0), ('disjoint',6,1,0.0)]:
        rgb = np.zeros((4,8,3), dtype=np.uint8); rgb[:,position:] = 255
        result = edge_agreement(rgb, depth, tolerance=tolerance)
        observed = result['depth_to_rgb_fraction']
        cases.append({'case': name, 'expected': expected, 'observed': observed,
                      'passed': observed == expected, 'diagnostics': result})
    flat = edge_agreement(np.zeros((4,8,3), dtype=np.uint8), np.ones((4,8)))
    cases.append({'case':'flat_unknown', 'expected':None, 'observed':flat['depth_to_rgb_fraction'],
                  'passed': flat['depth_to_rgb_fraction'] is None, 'diagnostics': flat})
    return cases


def run(mode, output, config_path, review_dir=None, data_dir=None, model_dir=None):
    output = Path(output).resolve()
    if output.exists(): raise ValueError('output exists; preserve evidence and choose a new directory')
    settings = load_config(config_path)
    config_hash = file_hash(config_path)
    summary = {'schema_version':1, 'mode':mode, 'config_sha256':config_hash,
        'model_training_performed':False, 'source_metric_depth_accuracy':None,
        'source_point_cloud_status':'unavailable_without_metric_depth_and_calibration',
        'source_6d_pose_accuracy':None, 'human_review_status':'pending',
        'limitations':['Source is simulation, not real robot data.',
            'Relative model values and display normalization are not meters or scale calibration.',
            'Edge agreement and SAM masks are candidates, not independent ground truth.',
            'No VLM, automatic semantic detection, 6D pose, collision, or task-success evaluation.']}
    if mode == 'synthetic':
        from embodied_data.geometry import make_synthetic_geometry_benchmark
        benchmark = make_synthetic_geometry_benchmark()
        cases = synthetic_edges()
        if not benchmark['all_passed'] or not all(c['passed'] for c in cases):
            raise ValueError('analytic benchmark differs from independent expectations')
        output.mkdir(parents=True)
        write_json(output/'geometry_benchmark.json', benchmark)
        write_json(output/'edge_benchmark.json', cases)
        points = benchmark['point_cloud']['points_xyz_m']
        (output/'synthetic-plane.ply').write_text('ply\nformat ascii 1.0\ncomment original analytic Z=2 meters plane\n'
            +f'element vertex {len(points)}\nproperty double x\nproperty double y\nproperty double z\nend_header\n'
            +''.join(' '.join(str(v) for v in point)+'\n' for point in points),encoding='ascii',newline='\n')
        figure = Image.new('RGB',(900,480),'#101823'); draw = ImageDraw.Draw(figure)
        draw.text((20,16),'SYNTHETIC analytic metric plane | Z=2 m | fx=fy=2 px | cx=cy=1 px',fill='white')
        draw.text((20,42),'Image coordinates (u,v), integer pixel centers',fill='white')
        draw.text((470,42),'Point cloud XY view (m), constant Z=2 m',fill='white')
        for index, point in enumerate(points):
            u,v = index%3,index//3
            x,y = 90+u*110,110+v*110
            draw.ellipse((x-8,y-8,x+8,y+8),fill='#ffcf40')
            draw.text((x+12,y),f'({u},{v})',fill='white')
            x,y = 650+point[0]*110,220+point[1]*110
            draw.ellipse((x-8,y-8,x+8,y+8),fill='#40dfff')
            draw.text((x+12,y),f'({point[0]:.0f},{point[1]:.0f},2)',fill='white')
        draw.text((20,432),'X=(u-cx)*Z/fx, Y=(v-cy)*Z/fy | analytic fixture, NOT inferred source geometry',fill='white')
        figure.save(output/'synthetic-geometry.png')
        summary.update(source_type='original_analytic_synthetic', model_inference_performed=False,
                       geometry_benchmark=benchmark, edge_cases=len(cases),
                       all_synthetic_checks_passed=True)
    elif mode == 'source':
        from embodied_data.depth_backend import DepthEstimator
        from embodied_data.day4_source import verify_day4_dataset_files
        from embodied_data.quality import split_group
        from embodied_data.lerobot_adapter import REVISION
        local_directory(output)
        if review_dir is None: raise ValueError('source mode requires --review-dir')
        review_dir = local_directory(review_dir)
        review_hashes = validate_review(review_dir)
        input_hashes = verify_day4_dataset_files(data_dir)
        estimator = DepthEstimator(model_dir)
        output.mkdir(parents=True)
        records, counts = [], Counter()
        for episode in settings['episode_indices']:
            video = Path(data_dir)/f'videos/chunk-000/observation.images.top/episode_{episode:06d}.mp4'
            arrays, frame_map = extract_frames(video, settings['frame_indices'])
            directory = output/f'episode-{episode:06d}'; directory.mkdir()
            review_episode = review_dir/f'episode-{episode:06d}'
            known_frames = json.loads((review_episode/'frame_map.json').read_text(encoding='utf-8'))
            if known_frames != frame_map: raise ValueError('fresh decoded RGB/PTS differ from SAM inputs')
            masks = [json.loads(line) for line in (review_episode/'masks.jsonl').read_text(encoding='utf-8').splitlines()]
            for rgb, frame, masked in zip(arrays, frame_map, masks, strict=True):
                if masked['frame_index'] != frame['frame_index']: raise ValueError('mask frame order differs')
                values = estimator.infer(rgb)
                relative_values(values)
                selected = [np.asarray(decode_mask(obj['mask']), dtype=bool) for obj in masked['objects']]
                counts.update({'predicted_pixels':int(values.size), 'negative_relative_pixels':int((values<0).sum()),
                    'zero_relative_pixels':int((values==0).sum()), 'empty_candidate_masks':sum(not m.any() for m in selected)})
                diagnostic = edge_agreement(rgb, values, settings['rgb_edge_threshold'],
                    settings['depth_edge_threshold'], settings['edge_tolerance_pixels'])
                counts.update({k: diagnostic[k] for k in ('rgb_edge_pixels','depth_edge_pixels',
                    'depth_edges_near_rgb','rgb_edges_near_depth')})
                index = frame['frame_index']; base = f'frame-{index:04d}'
                np.save(directory/(base+'.relative.npy'), values, allow_pickle=False)
                panel(rgb, selected, values, settings, f'ep{episode} frame{index} | actual PTS {frame["timestamp"]:.3f}s').save(directory/(base+'.panel.png'))
                records.append({'episode_id':f'aloha-{episode:06d}', 'group_id':f'aloha-{episode:06d}',
                    'split':split_group(f'aloha-{episode:06d}'), **frame,
                    'depth_file':f'episode-{episode:06d}/{base}.relative.npy',
                    'depth_sha256':file_hash(directory/(base+'.relative.npy')),
                    'depth_statistics':depth_statistics(values),
                    'objects':[{'object_id':obj['object_id'], **depth_statistics(values, mask)}
                        for obj, mask in zip(masked['objects'], selected, strict=True)],
                    'edge_diagnostics':diagnostic, 'metric_geometry':None})
            print(json.dumps({'progress':'depth_episode_completed','episode_index':episode,'frames':len(frame_map)}),file=sys.stderr,flush=True)
        estimator.verify_unchanged()
        if input_hashes != verify_day4_dataset_files(data_dir) or review_hashes != validate_review(review_dir):
            raise ValueError('source/candidate inputs changed during inference')
        write_json(output/'frame_records.json', records)
        summary.update(source_type='simulation', source_revision=REVISION, model=estimator.metadata(),
            model_inference_performed=True, input_sha256=input_hashes,
            review_reference_sha256=file_hash(REFERENCE),
            review_artifacts_sha256=review_hashes, source_episode_count=10,
            source_frame_count=5000, sampled_frame_count=len(records), object_mask_count=sum(len(r['objects']) for r in records),
            group_split_counts=dict(Counter(split_group(f'aloha-{i:06d}') for i in range(10))),
            episode_indices=settings['episode_indices'], frame_indices=settings['frame_indices'],
            edge_parameters={k:settings[k] for k in ('rgb_edge_threshold','depth_edge_threshold','edge_tolerance_pixels')},
            pixel_counts={k:counts[k] for k in ('predicted_pixels','negative_relative_pixels','zero_relative_pixels','empty_candidate_masks')},
            edge_counts={k:counts[k] for k in ('rgb_edge_pixels','depth_edge_pixels','depth_edges_near_rgb','rgb_edges_near_depth')},
            pooled_depth_to_rgb_fraction=counts['depth_edges_near_rgb']/counts['depth_edge_pixels'] if counts['depth_edge_pixels'] else None,
            pooled_rgb_to_depth_fraction=counts['rgb_edges_near_depth']/counts['rgb_edge_pixels'] if counts['rgb_edge_pixels'] else None,
            source_metric_gt_pixels=0, metric_point_clouds_produced=0, input_unchanged_during_run=True)
    else: raise ValueError('mode must be synthetic or source')
    if file_hash(config_path) != config_hash: raise ValueError('config changed during run')
    write_json(output/'summary.json', summary)
    (output/'report.html').write_text('<!doctype html><meta charset="utf-8"><title>Day5 depth evidence</title>'
        '<h1>Day5 depth evidence</h1><p>Source metric geometry remains unavailable. Synthetic checks are analytic tests.</p><pre>'
        +html.escape(json.dumps(summary,ensure_ascii=False,indent=2))+'</pre>',encoding='utf-8',newline='\n')
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=('synthetic','source'),required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--config',type=Path,default=ROOT/'configs/day5.json')
    parser.add_argument('--review-dir',type=Path)
    parser.add_argument('--data-dir',type=Path,default=ROOT/'data/raw/aloha-v21-day4')
    parser.add_argument('--model-dir',type=Path,default=ROOT/'checkpoints/depth-anything-v2-small')
    args = parser.parse_args(argv)
    try:
        summary=run(args.mode,args.output,args.config,args.review_dir,args.data_dir,args.model_dir)
        print(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False))
        return 0
    except Exception as exc:
        print(json.dumps({'status':'failed','error_type':type(exc).__name__,'message':str(exc)}),file=sys.stderr)
        return 2


if __name__ == '__main__': raise SystemExit(main())
