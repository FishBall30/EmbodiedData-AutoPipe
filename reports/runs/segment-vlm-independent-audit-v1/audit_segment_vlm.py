"""Read-only recomputation of frozen segment VLM evidence, without producer imports.

--prepare-only checks real source-table/keyframe mapping and pre-model selection.
With --run, verifies completed committed VLM calls, official tokenizer/processor
serialization (CPU only), strict decoded schema and native signal consistency.
No model weights are loaded and no inference or human accuracy label is created.
"""
from __future__ import annotations
import argparse
import ast
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import sys
import time

from delivery_evidence import committed_artifact, git_bytes, git_text

ACTIONS = {'approach', 'grasp', 'move', 'place', 'press', 'recover', 'idle', 'unknown'}
RELATIONS = {'near', 'touching_candidate', 'above', 'inside_candidate', 'unknown'}


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def member(base, name):
    base = Path(base).resolve()
    path = (base / name).resolve()
    need(path != base and path.is_relative_to(base) and not (base/name).is_symlink(), 'artifact path escapes or is symlink')
    return path


def read(path, maximum=8*1024*1024):
    path = Path(path)
    need(path.stat().st_size <= maximum, 'bounded JSON evidence required')
    return json.loads(path.read_text(encoding='utf-8-sig'))


def strict_semantics(text, frame_count):
    """Independent declarative implementation of the published decoded schema."""
    need(type(text) is str and 1 <= len(text) <= 50000, 'semantic response size')
    need(type(frame_count) is int and 1 <= frame_count <= 64, 'frame count')
    def unique(items):
        result = {}
        for key, value in items:
            need(key not in result, 'duplicate JSON key')
            result[key] = value
        return result
    def nonfinite(value):
        raise ValueError('nonfinite JSON')
    value = json.loads(text, object_pairs_hook=unique, parse_constant=nonfinite)
    def fields(row, names):
        need(type(row) is dict and set(row) == set(names.split()), 'schema fields')
    def string(item, length):
        need(type(item) is str and 1 <= len(item) <= length, 'schema string')
    def index(item):
        need(type(item) is int and 0 <= item < frame_count, 'sample frame index')
    fields(value, 'scene objects segments relations')
    scene = value['scene']
    fields(scene, 'task lighting occlusion')
    string(scene['task'], 500)
    need(scene['lighting'] in ('bright', 'dim', 'mixed', 'unknown') and
         scene['occlusion'] in ('low', 'medium', 'high', 'unknown'), 'scene category')
    for name, bound in [('objects', 12), ('segments', 12), ('relations', 16)]:
        need(type(value[name]) is list and len(value[name]) <= bound, 'schema list')
    names = set()
    for obj in value['objects']:
        fields(obj, 'name material position evidence_frames')
        string(obj['name'], 80)
        need(obj['name'] not in names, 'duplicate object')
        names.add(obj['name'])
        need(obj['material'] in ('unknown', 'plastic', 'metal', 'ceramic', 'other') and
             obj['position'] in ('left', 'center', 'right', 'unknown'), 'object category')
        evidence = obj['evidence_frames']
        need(type(evidence) is list and 1 <= len(evidence) <= frame_count, 'object evidence')
        for i in evidence:
            index(i)
        need(len(set(evidence)) == len(evidence), 'duplicate evidence frame')
    end = 0
    for segment in value['segments']:
        fields(segment, 'start_frame end_frame action object gripper description')
        index(segment['start_frame']); index(segment['end_frame'])
        need(end <= segment['start_frame'] <= segment['end_frame'], 'segment ordering')
        end = segment['end_frame']
        need(type(segment['action']) is str and segment['action'] in ACTIONS and
             segment['gripper'] in ('open', 'closed', 'changing', 'unknown'), 'segment category')
        need(type(segment['object']) is str and (segment['object'] in names or segment['object'] == 'unknown'), 'segment object')
        string(segment['description'], 400)
    for relation in value['relations']:
        fields(relation, 'subject relation object frame')
        index(relation['frame'])
        need(all(type(relation[k]) is str for k in ('subject', 'object', 'relation')) and
             relation['subject'] in names and relation['object'] in names and relation['relation'] in RELATIONS,
             'relation names/category')
    return value


def native_checks(parsed, gripper, frame_ids, threshold=.1):
    """Use the complete original native interval, not only visible keyframes."""
    need(frame_ids == sorted(set(frame_ids)) and all(type(i) is int and 0 <= i < len(gripper) for i in frame_ids), 'native frame bounds')
    result = []
    for index, segment in enumerate(parsed['segments']):
        a, b = frame_ids[segment['start_frame']], frame_ids[segment['end_frame']]
        if a == b or segment['gripper'] != 'changing':
            result.append({'segment': index, 'status': 'not_evaluable',
                           'reason': 'absolute gripper state/contact not calibrated or interval empty'})
            continue
        interval = gripper[a:b+1]
        need(interval and all(len(x) == 2 and all(math.isfinite(v) for v in x) for x in interval), 'finite native gripper channels')
        spread = max(max(row[c] for row in interval)-min(row[c] for row in interval) for c in (0, 1))
        result.append({'segment': index, 'status': 'candidate_consistent' if spread >= threshold else 'candidate_conflict',
                       'native_gripper_range': spread, 'threshold_native_units': threshold, 'physical_grasp_truth': None})
    return result


def compare(actual, expected, label):
    # JSON types matter: True cannot replace an observed integer count.
    need(digest(actual) == digest(expected), label)


def parse_record(raw, segment, gripper, *, decode, eos_ids, vocab_size, expected_prompt=None, expected_input_tokens=None):
    tokens = raw['generated_token_ids']
    need(type(tokens) is list and len(tokens) <= 640 and all(type(v) is int and 0 <= v < vocab_size for v in tokens), 'raw token IDs')
    need(type(raw['output_tokens']) is int and raw['output_tokens'] == len(tokens), 'output token denominator')
    need(type(raw['input_tokens']) is int and 0 < raw['input_tokens'] <= 8192, 'input token bound')
    text = decode(tokens)
    need(type(text) is str and text == raw['raw_text'], 'raw token decode differs')
    finish = 'eos' if tokens and tokens[-1] in eos_ids else 'length'
    need(raw['finish_reason'] == finish, 'EOS/finish state differs')
    if expected_prompt is not None:
        need(raw['rendered_prompt'] == expected_prompt, 'rendered model prompt differs')
    if expected_input_tokens is not None:
        need(raw['input_tokens'] == expected_input_tokens, 'processor input token denominator differs')
    parsed, error, diagnostic = None, None, None
    if finish == 'length':
        error = 'generation_length_limit'
        diagnostic = 'generation exhausted the fixed token budget; do not parse as successful'
    else:
        try:
            parsed = strict_semantics(text, len(segment['unique_frame_ids']))
        except (ValueError, TypeError) as exc:
            error = type(exc).__name__
            diagnostic = str(exc)
    compare(raw['parsed'], parsed, 'stored parsed value differs from strict raw reparse')
    need(raw['parse_error'] == error, 'parse error differs')
    compare(raw['source_signal_segment'], segment, 'call source segment differs')
    compare([raw[k] for k in ('episode_id', 'segment_index', 'split')],
            [segment[k] for k in ('episode_id', 'segment_index', 'split')], 'call episode/segment/split')
    times = [f['episode_timestamp_s'] for f in segment['frames']]
    compare(raw['timestamps_s'], times, 'actual input timestamps differ')
    compare(raw['input_rgb_sha256'], [f['rgb_sha256'] for f in segment['frames']], 'actual input RGB differs')
    mapped = []
    for item in parsed['segments'] if parsed is not None else []:
        a, b = item['start_frame'], item['end_frame']
        mapped.append({**item, 'source_start_frame': segment['unique_frame_ids'][a], 'source_end_frame': segment['unique_frame_ids'][b],
                       'source_start_s': times[a], 'source_end_s': times[b], 'semantic_ground_truth': False})
    compare(raw['source_mapped_model_segments'], mapped, 'mapped model segment differs')
    checks = native_checks(parsed, gripper, segment['unique_frame_ids']) if parsed is not None else []
    signal = {'model_format_status': 'valid' if parsed is not None else 'format_failed_not_evaluable',
              'model_segments': len(mapped), 'checks': checks, 'counts': dict(Counter(r['status'] for r in checks)),
              'physical_open_closed_or_contact_truth': None, 'threshold_native_units': .1}
    compare(raw['signal_consistency'], signal, 'native signal consistency differs')
    need(type(raw['elapsed_seconds']) in (int, float) and math.isfinite(raw['elapsed_seconds']) and raw['elapsed_seconds'] >= 0, 'elapsed time')
    return {'valid': parsed is not None, 'segments': len(mapped), 'statuses': signal['counts'], 'signal': signal,
            'token_ids_sha256': digest(tokens), 'output_tokens': len(tokens), 'parse_error': error, 'finish_reason': finish,
            'posthoc_independent_parser_diagnostic': diagnostic}


def committed_json(repo, relative, commit):
    path = member(repo, relative)
    relative = path.relative_to(repo).as_posix()
    receipt = committed_artifact(repo, relative, commit)
    blob = git_bytes(repo, 'cat-file', 'blob', commit + ':' + relative)
    need(blob == path.read_bytes(), 'raw evidence must equal committed bytes')
    return json.loads(blob), receipt


def completed_run(repo, relative, commit, phases):
    value, receipt = committed_json(repo, relative, commit)
    need(value.get('phase') in phases and value.get('status') == 'completed' and
         type(value.get('exit_code')) is int and value['exit_code'] == 0 and
         value.get('working_tree_clean') is True and value.get('source_unchanged_during_run') is True, 'completed clean stable source run required')
    return value, receipt


def output_group(repo, run):
    group = run['outputs'][run['phase']]
    folder = member(repo, group['path'])
    need(folder.is_relative_to(repo/'data/processed'), 'outputs outside ignored processed directory')
    actual = {p.relative_to(folder).as_posix(): sha(p) for p in folder.rglob('*') if p.is_file()}
    compare(actual, group['artifacts_sha256'], 'raw artifact inventory/hash differs')
    return folder, group, actual


def bound_sources(repo, run, run_relative, commit, names):
    manifest, _ = committed_json(repo, (Path(run_relative).parent/run['source_manifest']).as_posix(), commit)
    result = {}
    for name in names:
        blob = git_bytes(repo, 'cat-file', 'blob', run['code_commit'] + ':' + name)
        actual = hashlib.sha256(blob).hexdigest()
        need(manifest.get(name) == actual, 'executable/config source differs from original Git bytes: '+name)
        result[name] = actual
    return result


def asset_files(repo, info, *, all_files=False):
    directory = member(repo, info['directory'])
    checked = {}
    for item in info['files']:
        if not all_files and (item['path'].endswith('.safetensors') or item['path'].endswith('.mp4')):
            continue
        path = member(directory, item['path'])
        need(path.stat().st_size == item['size_bytes'], 'pinned asset size differs')
        if 'sha256' in item:
            need(sha(path) == item['sha256'], 'pinned asset SHA differs')
        else:
            content = path.read_bytes()
            need(hashlib.sha1(b'blob '+str(len(content)).encode()+b'\0'+content).hexdigest() == item['git_blob_sha1'], 'pinned asset Git blob SHA differs')
        checked[item['path']] = sha(path)
    return directory, checked


def asset_identity(info, checked):
    """Bind advertised weight identities to pinned metadata without loading them."""
    return {'repo_id': info['repo_id'], 'revision': info['revision'], 'license': info['license'],
            'files': [{'path': r['path'], 'size_bytes': r['size_bytes'],
                       'sha256': r['sha256'] if 'sha256' in r else checked[r['path']]} for r in info['files']]}


def source_tables(directory):
    import pyarrow.parquet as pq
    episodes = pq.read_table(directory/'meta/episodes/chunk-000/file-000.parquet').to_pylist()
    need(len(episodes) == 50, 'fifty source episodes required')
    values = {i: {'times': [], 'gripper': []} for i in range(50)}
    columns = ['episode_index', 'frame_index', 'index', 'timestamp', 'observation.state']
    count = 0
    for batch in pq.ParquetFile(directory/'data/chunk-000/file-000.parquet').iter_batches(batch_size=1100, columns=columns):
        for row in batch.to_pylist():
            eid, frame = divmod(count, 1100)
            need(eid < 50 and row['episode_index'] == eid and row['frame_index'] == frame and row['index'] == count, 'native row identity')
            state = row['observation.state']
            need(len(state) == 14 and all(math.isfinite(v) for v in state), 'native finite state')
            timestamp = row['timestamp']
            need(math.isfinite(timestamp) and abs(timestamp-frame/50) <= 1e-5, 'native timestamp')
            values[eid]['times'].append(timestamp)
            values[eid]['gripper'].append([float(state[6]), float(state[13])])
            count += 1
    need(count == 55000, 'native source row denominator')
    for eid, ep in enumerate(episodes):
        need(ep['episode_index'] == eid and ep['dataset_from_index'] == eid*1100 and ep['dataset_to_index'] == (eid+1)*1100, 'episode source bounds')
        values[eid]['video_start'] = ep['videos/observation.images.cam_high/from_timestamp']
    return values


def audit_plan(plan, signal_rows, tables, *, episode_ids=tuple(range(50))):
    """Rebuild selection and boundary mapping, no production selector call."""
    need(plan['schema_version'] == 'signal-keyframes-v1' and plan['seed'] == 20261212 and plan['maximum_segments_per_episode'] == 2, 'frozen selection configuration')
    order = sorted(range(50), key=lambda i: hashlib.sha256(f'20261211:{i}'.encode()).hexdigest())
    splits = {eid: 'development' if i < 30 else 'validation' if i < 40 else 'test' for i, eid in enumerate(order)}
    rebuilt = []
    for eid in episode_ids:
        native = signal_rows[eid]
        need(native['episode_id'] == eid and native['split'] == splits[eid] and native['source_frames'] == 1100, 'signal episode/split')
        selected = []
        last = 0
        for index, source in enumerate(native['segments']):
            a, b = source['start_frame'], source['end_frame']
            need(type(a) is int and type(b) is int and a == last and a < b < 1100, 'signal ordered boundary')
            times = tables[eid]['times']
            need(abs(source['start_s']-times[a]) <= 1e-9 and abs(source['end_s']-times[b]) <= 1e-9, 'signal source timestamps')
            roles = {'start_boundary': a, 'middle': (a+b)//2, 'end_boundary': b}
            ids = sorted(set(roles.values()))
            selected.append({'episode_id': eid, 'split': splits[eid], 'segment_index': index,
                             'source_frames': 1100, 'start_frame': a, 'end_frame': b, 'start_s': source['start_s'], 'end_s': source['end_s'],
                             'role_frame_ids': roles, 'unique_frame_ids': ids, 'duplicate_roles_removed': 3-len(ids),
                             'selection_hash': hashlib.sha256(f'20261212:{eid}:{index}:{a}:{b}'.encode()).hexdigest(),
                             'source_segment_sha256': digest(source)})
            last = b
        need(last == 1099, 'last source endpoint')
        chosen = {r['segment_index'] for r in sorted(selected, key=lambda r: (r['selection_hash'], r['segment_index']))[:2]}
        for row in selected:
            row['selected_for_vlm'] = row['segment_index'] in chosen
        rebuilt.extend(selected)
    need(len(plan['segments']) == len(rebuilt) == plan['candidate_segments'] and plan['episodes'] == len(episode_ids), 'candidate plan denominator')
    for actual, expected in zip(plan['segments'], rebuilt):
        compare({k: actual[k] for k in expected}, expected, 'fixed selection/boundary/source hash differs')
        need(actual['boundary_semantics'] == 'source boundary views; interior end is next segment start; no semantic truth label', 'boundary meaning')
        if not actual['selected_for_vlm']:
            need('frames' not in actual, 'unselected segment has model input images')
    chosen = [r for r in plan['segments'] if r['selected_for_vlm']]
    need(len(chosen) == plan['selected_segments'], 'selected count')
    return chosen


def prepared_evidence(repo, run_relative, commit):
    run, receipt = completed_run(repo, run_relative, commit, {'prepare'})
    folder, group, hashes = output_group(repo, run)
    code = bound_sources(repo, run, run_relative, commit, ['scripts/prepare_segment_keyframes.py', 'src/embodied_data/segment_frames.py', 'configs/dense_completion.json'])
    plan = read(folder/'segment_plan.json')
    public, _ = committed_json(repo, (Path(run_relative).parent/'segment_plan.json').as_posix(), commit)
    compare(public, plan, 'public selected plan differs')
    step = next(x for x in run['steps'] if x['name'] == 'prepare')
    signal_arg = step['command'][step['command'].index('--signal-run')+1]
    signal_path = member(repo, signal_arg)
    signal_relative = signal_path.relative_to(repo).as_posix()
    signal_run, _ = completed_run(repo, signal_relative, commit, {'signal'})
    need(sha(signal_path) == plan['signal_run_sha256'], 'signal receipt binding')
    need(signal_run['code_commit'] == plan['signal_code_commit'], 'signal source commit binding')
    signal, _, signal_hashes = output_group(repo, signal_run)
    compare(signal_hashes, plan['signal_artifacts_sha256'], 'original signal artifact hashes')
    assets = json.loads(git_bytes(repo, 'cat-file', 'blob', run['code_commit']+':data/manifests/completion_assets.json'))['resources']
    coffee, coffee_hashes = asset_files(repo, assets['coffee'])
    compare(plan['source'], asset_identity(assets['coffee'], coffee_hashes), 'pinned source asset identity')
    tables = source_tables(coffee)
    native = {i: read(signal/f'episode-{i:03d}.json') for i in range(50)}
    need(all(row['source_identity'] == plan['source'] for row in native.values()), 'signal episode asset identity')
    chosen = audit_plan(plan, native, tables)
    need(len(chosen) == 100 and Counter(r['episode_id'] for r in chosen) == Counter({i: 2 for i in range(50)}), 'all 100 preselected calls')
    image_keys = {(r['episode_id'], i) for r in chosen for i in r['unique_frame_ids']}
    need(len(image_keys) == plan['selected_unique_images'] == 299, '299 distinct source images')
    from PIL import Image
    verified_images = {}
    for row in chosen:
        eid = row['episode_id']
        need([f['frame_id'] for f in row['frames']] == row['unique_frame_ids'], 'source image order')
        for frame in row['frames']:
            index = frame['frame_id']
            need(frame['episode_id'] == eid and frame['split'] == row['split'] and frame['global_frame_index'] == eid*1100+index, 'source image global identity')
            need(frame['episode_timestamp_s'] == tables[eid]['times'][index] and
                 abs(frame['video_pts_s']-(tables[eid]['video_start']+tables[eid]['times'][index])) <= .002, 'source image table/PTS mapping')
            path = member(folder, frame['image'])
            need(sha(path) == frame['file_sha256'], 'PNG bytes differ')
            with Image.open(path) as image:
                need(image.size == (640, 480), 'fixed source image dimensions')
                rgb = image.convert('RGB').tobytes()
            need(hashlib.sha256(rgb).hexdigest() == frame['rgb_sha256'], 'decoded source RGB differs')
            key = (eid, index)
            if key in verified_images:
                compare(verified_images[key], frame, 'shared source frame metadata differs')
            verified_images[key] = frame
    config = json.loads(git_bytes(repo, 'cat-file', 'blob', run['code_commit']+':configs/dense_completion.json'))
    need(plan['config_sha256'] == code['configs/dense_completion.json'] and config['signal_consistency'] ==
         {'native_change_threshold': .1, 'gripper_channels': [6, 13], 'scope': 'changing claim only; open/closed/contact physically uncalibrated'}, 'fixed native consistency configuration')
    return {'run': run, 'receipt': receipt, 'folder': folder, 'group': group, 'hashes': hashes, 'plan': plan,
            'selected': chosen, 'tables': tables, 'source_hashes': code, 'assets': assets,
            'coffee_files_verified': coffee_hashes, 'config': config}


def processor_context(repo, assets, run, run_relative, commit):
    os.environ.update(CUDA_VISIBLE_DEVICES='-1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
    directory, hashes = asset_files(repo, assets['qwen_vl'])
    from transformers import AutoProcessor
    processor = AutoProcessor.from_pretrained(str(directory), local_files_only=True, trust_remote_code=False, min_pixels=3136, max_pixels=200704)
    code = git_bytes(repo, 'cat-file', 'blob', run['code_commit']+':src/embodied_data/vlm_backend.py').decode('utf-8')
    system = next(ast.literal_eval(n.value) for n in ast.parse(code).body if isinstance(n, ast.Assign)
                  and any(isinstance(t, ast.Name) and t.id == 'SYSTEM' for t in n.targets))
    eos = read(directory/'generation_config.json')['eos_token_id']
    eos = [eos] if type(eos) is int else eos
    return processor, system, eos, hashes


def model_input(processor, system, segment, prepared):
    from PIL import Image
    images, content = [], []
    for i, frame in enumerate(segment['frames']):
        content.extend([{'type': 'text', 'text': f'Frame {i}, episode timestamp {frame["episode_timestamp_s"]:.6f} seconds:'}, {'type': 'image'}])
        with Image.open(member(prepared, frame['image'])) as image:
            images.append(image.convert('RGB'))
    n = len(images)
    content.append({'type': 'text', 'text': f'Annotate only visible evidence in these {n} frames. Return the required JSON object directly. The first character of your response must be {{ and the last must be }}. Never use a markdown code fence (including ```json), headings, explanations, or any text before or after the JSON. Keep the exact required keys and enum values; use unknown for unsupported observations.'})
    messages = [{'role': 'system', 'content': system}, {'role': 'user', 'content': content}]
    rendered = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    # The pinned fast processor supports PyTorch tensors only. These are CPU
    # tensors; no model is loaded and CUDA_VISIBLE_DEVICES is disabled above.
    values = processor(text=[rendered], images=images, padding=True, return_tensors='pt')
    tokens = values['input_ids'][0].tolist()
    return rendered, len(tokens), digest(tokens)


def vlm_evidence(repo, relative, commit, prepared):
    run, receipt = completed_run(repo, relative, commit, {'vlm', 'vlm_probe'})
    folder, group, hashes = output_group(repo, run)
    prepare_run_path = member(repo, run['prepare_input']['run_path'])
    need(sha(prepare_run_path) == run['prepare_input']['run_sha256'] and run['prepare_input']['outputs'] == prepared['group'], 'VLM prepare receipt binding')
    code = bound_sources(repo, run, relative, commit, ['scripts/run_segment_vlm.py', 'src/embodied_data/vlm_backend.py', 'src/embodied_data/semantic_quality.py', 'configs/dense_completion.json'])
    need(code['configs/dense_completion.json'] == prepared['plan']['config_sha256'], 'VLM config differs from prepared inputs')
    summary = read(folder/'summary.json')
    public, _ = committed_json(repo, (Path(relative).parent/group['public_summary']).as_posix(), commit)
    compare(public, summary, 'public VLM summary differs')
    need(summary['status'] == 'completed' and summary['probe'] is (run['phase'] == 'vlm_probe'), 'VLM phase')
    selected = prepared['selected']
    if summary['probe']:
        selected = [min((r for r in selected if r['split'] == 'development'), key=lambda r: (r['episode_id'], r['segment_index']))]
    expected = [f'episode-{r["episode_id"]:03d}-segment-{r["segment_index"]:04d}' for r in selected]
    need(summary['actual_calls'] == len(selected) and len(summary['calls']) == len(selected), 'complete VLM call denominator')
    identity = read(folder/'execution_identity.json')
    compare(identity['expected_units'], expected, 'actual VLM unit selection')
    need(identity['plan_sha256'] == summary['plan_sha256'] == sha(prepared['folder']/'segment_plan.json'), 'actual VLM plan hash')
    compare(identity['models'], summary['models'], 'model identity differs')
    compare(identity['prepared_artifacts'], summary['prepared_artifacts'], 'captured prepared inputs differ')
    compare(identity['prepared_artifacts'], read(prepared['folder']/'artifacts.json'), 'prepared seal differs')
    for name in code:
        if name in identity['source_files_sha256']:
            need(identity['source_files_sha256'][name] == code[name], 'execution source differs')
    need(summary['planned_selected_segments'] == 100 and summary['candidate_segments'] == prepared['plan']['candidate_segments'], 'VLM plan denominator')
    need(summary['semantic_action_boundary_accuracy'] is None and summary['human_review'] == 'pending', 'unverified semantic truth must remain unknown')
    processor, system, eos, tokenizer_hashes = processor_context(repo, prepared['assets'], run, relative, commit)
    checked, totals, parsed_counts = [], Counter(), Counter()
    model = summary['models']
    compare(model['assets'], asset_identity(prepared['assets']['qwen_vl'], tokenizer_hashes), 'pinned VLM asset identity')
    compare(summary['source'], prepared['plan']['source'], 'VLM source asset identity')
    need(model['max_new_tokens'] == 640 and model['max_pixels_per_frame'] == 200704 and model['do_sample'] is False, 'frozen VLM budget')
    for segment, unit, reported in zip(selected, expected, summary['calls'], strict=True):
        raw_path = folder/unit/'raw.json'
        marker = read(folder/unit/'complete.json')['files_sha256']
        compare(marker, {'raw.json': sha(raw_path), 'summary.json': sha(folder/unit/'summary.json')}, 'completed call unit hash')
        raw = read(raw_path)
        public_raw, public_receipt = committed_json(repo, (Path(relative).parent/'raw_model_calls'/unit/'raw.json').as_posix(), commit)
        need(list(public_receipt['files_sha256'].values()) == [sha(raw_path)], 'public raw byte copy differs')
        compare(public_raw, raw, 'public raw model output differs')
        rendered, input_length, input_hash = model_input(processor, system, segment, prepared['folder'])
        check = parse_record(raw, segment, prepared['tables'][segment['episode_id']]['gripper'],
                             decode=lambda ids: processor.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False),
                             eos_ids=eos, vocab_size=len(processor.tokenizer), expected_prompt=rendered, expected_input_tokens=input_length)
        own = {k: raw[k] for k in ('episode_id', 'segment_index', 'split', 'parse_error', 'finish_reason', 'input_tokens', 'output_tokens', 'elapsed_seconds', 'peak_gpu_allocated_bytes')}
        own.update(valid_strict_json=check['valid'], raw_record=unit+'/raw.json', raw_record_sha256=sha(raw_path),
                   source_frame_ids=segment['unique_frame_ids'], input_rgb_sha256=raw['input_rgb_sha256'], signal_consistency=check['signal'])
        compare(reported, own, 'reported per-call summary differs')
        compare(read(folder/unit/'summary.json'), own, 'unit summary differs')
        totals.update(check['statuses'])
        parsed_counts['valid_calls'] += check['valid']
        parsed_counts['valid_empty_calls'] += check['valid'] and check['segments'] == 0
        parsed_counts['valid_model_segments'] += check['segments']
        checked.append({'unit': unit, 'raw_sha256': sha(raw_path), 'input_token_ids_sha256': input_hash,
                        **{k: check[k] for k in ('valid', 'segments', 'statuses', 'token_ids_sha256', 'output_tokens', 'parse_error', 'finish_reason',
                                               'posthoc_independent_parser_diagnostic')}})
    denominators = {'all_model_calls': len(selected), 'format_failed_calls': len(selected)-parsed_counts['valid_calls'],
                    'valid_calls_without_model_segments': parsed_counts['valid_empty_calls'], 'valid_model_segments': parsed_counts['valid_model_segments'],
                    'status_counts': dict(totals), 'physical_open_closed_or_contact_truth': None}
    compare(summary['signal_consistency_denominators'], denominators, 'aggregate signal denominators differ')
    need(summary['valid_strict_json'] == parsed_counts['valid_calls'], 'strict format numerator differs')
    recovered = summary['recovery']['completed_units']
    need(recovered == expected[:len(recovered)] and summary['recovered_calls'] == len(recovered) and
         summary['new_model_calls'] == len(selected)-len(recovered), 'new/recovered call denominators')
    return {'run': receipt, 'phase': run['phase'], 'counts': denominators, 'valid_strict_json': parsed_counts['valid_calls'],
            'calls': checked, 'source_hashes': code, 'tokenizer_processor_asset_hashes': tokenizer_hashes,
            'cpu_processor_verification_packages': {name: importlib.metadata.version(name) for name in ('transformers', 'torch', 'tokenizers', 'pillow', 'pyarrow')},
            'raw_hashes': hashes, 'folder': folder}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--prepare-run', required=True, help='committed repository-relative preparation run.json')
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--run', help='committed repository-relative completed vlm/vlm_probe run.json')
    group.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    need(not args.output.exists(), 'preserve previous audit output')
    repo = args.repo.resolve(); commit = git_text(repo, 'rev-parse', 'HEAD'); tick = time.perf_counter()
    prepared = prepared_evidence(repo, args.prepare_run, commit)
    result = {'status': 'preparation_verified_model_results_not_run', 'observed_at': datetime.now(timezone.utc).isoformat(),
              'commit': commit, 'prepare_run': prepared['receipt'], 'candidate_segments': prepared['plan']['candidate_segments'],
              'planned_selected_calls': 100, 'verified_unique_images': 299, 'actual_vlm_results_verified': False,
              'formal_100_call_results_verified': False, 'actual_model_calls_verified': 0,
              'source_hashes': prepared['source_hashes'], 'coffee_files_verified': prepared['coffee_files_verified'],
              'scope': 'independent source-table and saved-image mapping/selection recomputation, not new video decode or model inference',
              'model_inference_performed': False, 'gpu_used': False, 'human_semantic_accuracy_established': False,
              'limitations': ['Original video is not decoded again; PNG/pixel hashes, timestamps and committed source receipts are checked.',
                             'Token/processor checks load only local tokenizer/processor assets on CPU; model weight tensors are not loaded.',
                             'Committed bytes and internal consistency cannot independently authenticate unobserved historical execution.',
                             'Native changing-channel consistency is not open/closed, contact, grasp or action-boundary ground truth.']}
    if args.run:
        actual = vlm_evidence(repo, args.run, commit, prepared)
        result.update(status='formal_100_vlm_evidence_verified' if actual['phase'] == 'vlm' else 'probe_vlm_evidence_verified_formal_100_not_run',
                      actual_vlm_results_verified=True, formal_100_call_results_verified=actual['phase'] == 'vlm',
                      actual_model_calls_verified=actual['counts']['all_model_calls'],
                      vlm={k: v for k, v in actual.items() if k not in ('folder', 'raw_hashes')})
        need(all(sha(actual['folder']/name) == value for name, value in actual['raw_hashes'].items()), 'VLM bytes changed during audit')
    need(all(sha(prepared['folder']/name) == value for name, value in prepared['hashes'].items()), 'prepared bytes changed during audit')
    need(git_text(repo, 'rev-parse', 'HEAD') == commit, 'HEAD changed during audit')
    result.update(seconds=time.perf_counter()-tick, auditor_sha256=sha(__file__), python=sys.version)
    args.output.mkdir(parents=True)
    (args.output/'audit_segment_vlm.py').write_bytes(Path(__file__).read_bytes())
    (args.output/'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print(json.dumps({'status': result['status'], 'actual_vlm_results_verified': result['actual_vlm_results_verified'],
                      'seconds': result['seconds'], 'output': str(args.output)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
