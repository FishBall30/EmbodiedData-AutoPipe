"""Read archived dense/keyframe/VLM evidence and render one fixed dev panel.

No model runs, repaired text, inferred ground truth or quality-based selection.
Use --preview for a probe-only panel; formal mode requires the full runs.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import textwrap

import numpy as np
from PIL import Image, ImageDraw, ImageFont

LABELS = ('cup', 'robot gripper', 'coffee capsule')
COLORS = ((38, 120, 220), (238, 134, 35), (34, 158, 103))
DIRECTIONS = ('forward', 'backward')
SELECTION = ('Smallest development episode with a preselected signal segment; '
             'smallest selected segment index, its middle source boundary frame. '
             'Declared before the formal dense/VLM runs; never selected by output quality.')


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def member(root, name):
    relative = Path(name)
    path = (root / relative).resolve()
    if relative.is_absolute() or '..' in relative.parts or not path.is_relative_to(root.resolve()):
        raise ValueError('artifact path escapes its directory')
    return path


def archived_json(repo, path):
    path = path.resolve()
    if not path.is_relative_to(repo / 'reports'):
        raise ValueError('input must be an archived report')
    relative = path.relative_to(repo).as_posix()
    blob = subprocess.check_output(['git', 'show', 'HEAD:' + relative], cwd=repo)
    if path.read_bytes() != blob:
        raise ValueError('report must match the committed Git blob')
    return json.loads(blob), {'path': relative, 'sha256': hashlib.sha256(blob).hexdigest()}


def open_stage(repo, run_path, allowed_phases):
    run, binding = archived_json(repo, run_path)
    phase = run.get('phase')
    if (run.get('status') != 'completed' or run.get('exit_code') != 0
            or run.get('working_tree_clean') is not True
            or run.get('source_unchanged_during_run') is not True
            or phase not in allowed_phases):
        raise ValueError('completed clean unchanged permitted stage required')
    info = run['outputs'][phase]
    folder = member(repo, info['path'])
    if not folder.is_relative_to(repo / 'data/processed'):
        raise ValueError('raw artifacts must remain in local processed storage')
    public_summary, summary_binding = archived_json(repo, run_path.parent / info['public_summary'])
    raw_summary = verified_member(folder, info, 'summary.json')
    if raw_summary.read_bytes() != (repo / summary_binding['path']).read_bytes():
        raise ValueError('public and original summaries differ')
    return run, info, folder, public_summary, {**binding, 'code_commit': run['code_commit']}


def verified_member(folder, info, name):
    path = member(folder, name)
    if sha(path) != info['artifacts_sha256'].get(name):
        raise ValueError('required original artifact changed: ' + name)
    return path


def frame_masks(arrays, offset, expected_shape):
    shape = tuple(int(x) for x in arrays['height_width'])
    if shape != expected_shape:
        raise ValueError('mask and original RGB dimensions differ')
    result = {}
    for direction in DIRECTIONS:
        present = arrays[direction + '_present']
        packed = arrays[direction + '_packed']
        if (present.dtype != bool or present.ndim != 2 or present.shape[1] != 3
                or type(offset) is not int or not 0 <= offset < len(present)
                or packed.dtype != np.uint8 or packed.shape != (*present.shape, (shape[0] * shape[1] + 7) // 8)):
            raise ValueError('invalid packed mask dimensions')
        result[direction] = {}
        for i, label in enumerate(LABELS):
            result[direction][label] = (np.unpackbits(packed[offset, i], count=shape[0] * shape[1],
                bitorder='little').reshape(shape).astype(bool) if present[offset, i] else None)
    return result


def verify_frame_masks(masks, frame):
    if [obj['label'] for obj in frame['objects']] != list(LABELS):
        raise ValueError('three original candidate classes required')
    for obj in frame['objects']:
        label = obj['label']
        for direction in DIRECTIONS:
            mask, view = masks[direction][label], obj['views'][direction]
            status = 'missing' if mask is None else 'predicted_nonempty' if mask.any() else 'predicted_empty'
            digest = hashlib.sha256(mask.tobytes(order='C')).hexdigest() if mask is not None else None
            if status != view['status'] or digest != view['boolean_mask_sha256']:
                raise ValueError('selected mask differs from recorded frame status/hash')


def overlay(rgb, masks):
    array = rgb.astype(float).copy()
    for label, color in zip(LABELS, COLORS):
        mask = masks[label]
        if mask is not None:
            array[mask] = array[mask] * .58 + np.asarray(color) * .42
    return Image.fromarray(np.rint(array).astype(np.uint8))


def font(size):
    for name in ('C:/Windows/Fonts/arial.ttf', 'DejaVuSans.ttf'):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def render(rgb, masks, selected, frame, dense_summary, vlm_summary, selected_raw, *, preview):
    height, width = rgb.shape[:2]
    header, label_height, footer = 74, 46, 192
    picture = Image.new('RGB', (width * 2, header + (height + label_height) * 2 + footer), '#f4f7fb')
    draw = ImageDraw.Draw(picture)
    draw.text((18, 12), ('PROBE PREVIEW - ' if preview else '') + 'Dense tracking + signal-derived keyframe', font=font(26), fill='#17263c')
    draw.text((18, 44), f"Development episode {selected['episode_id']}, source frame {frame['frame_id']}; model candidates, no pixel/semantic GT", font=font(18), fill='#4c5b70')
    disagreement = {}
    comparable = []
    for label in LABELS:
        forward, backward = masks['forward'][label], masks['backward'][label]
        disagreement[label] = forward ^ backward if forward is not None and backward is not None else None
        if disagreement[label] is not None:
            comparable.append(label)
    panels = [Image.fromarray(rgb), overlay(rgb, masks['forward']), overlay(rgb, masks['backward']), overlay(rgb, disagreement)]
    subtitles = ['Actual source RGB / source-bound PNG', 'Forward SAM candidates; missing stays missing',
                 'Backward SAM candidates; separate memory session', 'Direction XOR only for classes predicted in both views']
    for i, (panel, subtitle) in enumerate(zip(panels, subtitles)):
        x, y = (i % 2) * width, header + (i // 2) * (height + label_height)
        picture.paste(panel, (x, y))
        draw.text((x + 12, y + height + 10), subtitle, font=font(16), fill='#17263c')
    y = header + 2 * (height + label_height) + 5
    x = 18
    for label, color in zip(LABELS, COLORS):
        draw.rectangle((x, y + 3, x + 16, y + 19), fill=color)
        draw.text((x + 24, y), label, font=font(18), fill='#17263c')
        x += 255
    counts = dense_summary['counts']
    lines = [f"Dense scope: {counts['source_frames']:,} source frames | {counts.get('mask_predicted_nonempty', 0):,} nonempty / {counts.get('mask_predicted_empty', 0):,} empty / {counts.get('mask_missing', 0):,} missing frame-class-direction rows.",
             f"Signal segment {selected['segment_index']}: source boundary views {selected['unique_frame_ids']}; middle shown. XOR classes: {', '.join(comparable) or 'none'}."]
    if vlm_summary is None:
        lines.append('VLM not run in this preview. No semantic output or full-run result is inferred.')
    else:
        valid = selected_raw['parsed'] is not None
        lines.append(f"VLM actual calls: {vlm_summary['actual_calls']}/100 preselected segments (1,925 total); strict contract {vlm_summary['valid_strict_json']}/{vlm_summary['actual_calls']}. This segment: {'valid format, unverified semantics' if valid else 'contract failure; original text retained'}.")
    lines += ['RGB: lerobot/aloha_static_coffee, fixed revision b144896f, MIT. Overlay: actual stored masks.',
              'Qwen-VL outputs are model candidates (research/evaluation license); human review and physical calibration remain unavailable.']
    for line in lines:
        for part in textwrap.wrap(line, width=143):
            y += 25
            draw.text((18, y), part, font=font(16), fill='#4c5b70')
    if y + 22 > picture.height:
        raise ValueError('caption exceeded fixed panel; do not silently crop evidence')
    return picture


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo-root', type=Path, required=True)
    parser.add_argument('--dense-run', type=Path, required=True)
    parser.add_argument('--prepare-run', type=Path, required=True)
    parser.add_argument('--vlm-run', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--preview', action='store_true')
    args = parser.parse_args()
    repo = args.repo_root.resolve()
    if not args.preview and args.vlm_run is None:
        parser.error('formal rendering requires an actual completed VLM run')
    output = args.output_dir.resolve()
    allowed = repo / ('artifacts' if args.preview else 'reports/figures')
    if not output.is_relative_to(allowed) or output == allowed:
        parser.error('preview belongs under ignored artifacts; formal figure belongs under reports/figures')
    dense_run, dense_info, dense_folder, dense, dense_binding = open_stage(repo, args.dense_run.resolve(), ('dense_probe',) if args.preview else ('dense',))
    prepare_run, prepare_info, prepared_folder, prepare, prepare_binding = open_stage(repo, args.prepare_run.resolve(), ('prepare',))
    plan_path = verified_member(prepared_folder, prepare_info, 'segment_plan.json')
    public_plan, _ = archived_json(repo, args.prepare_run.resolve().parent / 'segment_plan.json')
    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    if plan != public_plan or sha(plan_path) != prepare['plan_sha256']:
        raise ValueError('prepared plan does not match archived original')
    if dense['source'] != plan['source'] or dense['config_sha256'] != plan['config_sha256']:
        raise ValueError('dense and prepared source/config identities differ')
    if (plan['candidate_segments'], plan['selected_segments'], plan['episodes'], plan['selected_unique_images']) != (1925, 100, 50, 299):
        raise ValueError('fixed signal bridge scope differs')
    selected = min((r for r in plan['segments'] if r['selected_for_vlm'] and r['split'] == 'development'),
                   key=lambda r: (r['episode_id'], r['segment_index']))
    frame_id = selected['role_frame_ids']['middle']
    image_row = next(f for f in selected['frames'] if f['frame_id'] == frame_id)
    png = verified_member(prepared_folder, prepare_info, image_row['image'])
    if sha(png) != image_row['file_sha256']:
        raise ValueError('planned PNG identity differs')
    with Image.open(png) as opened:
        rgb = np.asarray(opened.convert('RGB')).copy()
    if hashlib.sha256(rgb.tobytes(order='C')).hexdigest() != image_row['rgb_sha256']:
        raise ValueError('planned original RGB pixels differ')
    block_start = frame_id // 50 * 50
    relative = f"episode-{selected['episode_id']:03d}/block-{block_start:04d}"
    frames = json.loads(verified_member(dense_folder, dense_info, relative + '/frames.json').read_text(encoding='utf-8'))
    frame = frames[frame_id - block_start]
    if any(frame[k] != image_row[k] for k in ('episode_id', 'frame_id', 'global_frame_index', 'video_pts_s', 'episode_timestamp_s', 'rgb_sha256')):
        raise ValueError('dense and VLM input are not the identical source frame')
    npz = verified_member(dense_folder, dense_info, relative + '/masks.npz')
    with np.load(npz, allow_pickle=False) as arrays:
        masks = frame_masks(arrays, frame_id - block_start, rgb.shape[:2])
    verify_frame_masks(masks, frame)
    vlm, selected_raw, vlm_binding = None, None, None
    if args.vlm_run:
        vr, vi, vf, vlm, vlm_binding = open_stage(repo, args.vlm_run.resolve(), ('vlm_probe',) if args.preview else ('vlm',))
        if (vlm['actual_calls'] != (1 if args.preview else 100) or vlm['planned_selected_segments'] != 100
                or vlm['candidate_segments'] != 1925 or vlm['plan_sha256'] != sha(plan_path)):
            raise ValueError('full VLM run not bound to fixed prepared selection')
        name = f"episode-{selected['episode_id']:03d}-segment-{selected['segment_index']:04d}/raw.json"
        raw_path = verified_member(vf, vi, name)
        selected_raw, raw_binding = archived_json(repo, args.vlm_run.resolve().parent / 'raw_model_calls' / name)
        if sha(raw_path) != raw_binding['sha256'] or selected_raw['source_signal_segment'] != selected:
            raise ValueError('selected raw VLM record changed')
        if selected_raw['input_rgb_sha256'] != [f['rgb_sha256'] for f in selected['frames']]:
            raise ValueError('actual VLM image inputs differ from prepared plan')
    if not args.preview and dense['counts']['source_frames'] != 55000:
        raise ValueError('formal figure requires actual full dense coverage')
    output.mkdir(parents=True, exist_ok=False)
    image_path = output / 'dense-signal-development-panel.png'
    render(rgb, masks, selected, frame, dense, vlm, selected_raw, preview=args.preview).save(image_path)
    summary = {'schema_version': 1, 'scope': 'probe preview only' if args.preview else 'actual full dense run plus fixed signal-subset VLM bridge',
        'selection': SELECTION, 'selected_episode': selected['episode_id'], 'selected_signal_segment': selected['segment_index'],
        'selected_source_frame': frame_id, 'source_rgb_sha256': image_row['rgb_sha256'],
        'dense_run': dense_binding, 'prepare_run': prepare_binding, 'vlm_run': vlm_binding,
        'dense_counts': dense['counts'], 'vlm_counts': None if vlm is None else {k: vlm[k] for k in (
            'candidate_segments', 'planned_selected_segments', 'actual_calls', 'valid_strict_json', 'signal_consistency_denominators')},
        'human_review': 'pending', 'source_mask_accuracy': None, 'semantic_accuracy': None,
        'old_sparse_and_BOP_results': 'Preserved separately; no pooling with old 250-frame/50-call or conditional BOP results.',
        'public_panel': image_path.relative_to(repo).as_posix(), 'panel_sha256': sha(image_path),
        'renderer_sha256': sha(__file__), 'verification_scope': 'Committed receipts, exact selected input artifacts and mask/source-frame identity; does not rerun inference or independently validate aggregate model statistics.'}
    attribution = {'source_dataset': plan['source']['repo_id'], 'source_revision': plan['source']['revision'],
        'source_url': 'https://huggingface.co/datasets/' + plan['source']['repo_id'] + '/tree/' + plan['source']['revision'],
        'source_license': 'MIT; original frozen source card in source manifest and verified local cache.',
        'source_rgb_sha256': image_row['rgb_sha256'], 'selection': SELECTION, 'public_panel': summary['public_panel'],
        'panel_sha256': summary['panel_sha256'], 'derivative': 'Actual original RGB plus stored SAM2 model masks and explicit missingness; no independent labels.',
        'Qwen_license_scope': 'Qwen Research License, noncommercial research/evaluation, not Apache.', 'human_review': 'pending'}
    for name, content in (('dense_bridge_evidence.json', summary), ('dense-signal-development-panel.attribution.json', attribution)):
        (output / name).write_bytes((json.dumps(content, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode('utf-8'))
    print(json.dumps({'output': str(output), 'scope': summary['scope'], 'selected_frame': frame_id, 'model_inference_performed': False}))


if __name__ == '__main__':
    main()
