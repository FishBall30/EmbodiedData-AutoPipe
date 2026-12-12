"""Frozen signal-boundary keyframe selection, without model or image decoding."""
from __future__ import annotations
import hashlib
import json
import math


def build_segment_plan(episodes, *, per_episode=2, seed=20261212):
    if type(per_episode) is not int or not 1 <= per_episode <= 8 or type(seed) is not int:
        raise ValueError('bounded integer selection and seed required')
    rows, seen = [], set()
    for record in sorted(episodes, key=lambda row: row['episode_id']):
        eid, length = record['episode_id'], record['source_frames']
        if type(eid) is not int or eid < 0 or eid in seen or type(length) is not int or length < 2 or record['split'] not in ('development', 'validation', 'test'):
            raise ValueError('unique episode IDs, source length and split required')
        seen.add(eid)
        segments = record['segments']
        if type(segments) is not list or not segments:
            raise ValueError('segments required')
        episode_rows, previous, previous_time = [], 0, None
        for index, segment in enumerate(segments):
            a, b = segment['start_frame'], segment['end_frame']
            ts, te = segment['start_s'], segment['end_s']
            if type(a) is not int or type(b) is not int or a != previous or not a < b < length:
                raise ValueError('contiguous ordered source-frame segments required')
            if any(type(v) not in (int, float) or not math.isfinite(v) for v in (ts, te)) or not 0 <= ts < te:
                raise ValueError('finite increasing source timestamps required')
            if previous_time is not None and ts != previous_time:
                raise ValueError('segment boundary timestamps are not contiguous')
            previous = b
            previous_time = te
            # Boundary frames are deliberate observations: an interior end belongs
            # to the following [start,end) segment, not claimed as inside this one.
            roles = {'start_boundary': a, 'middle': (a + b) // 2, 'end_boundary': b}
            indices = sorted(set(roles.values()))
            key = f'{seed}:{eid}:{index}:{a}:{b}'
            episode_rows.append({'episode_id': eid, 'split': record['split'], 'segment_index': index,
                'source_frames': length, 'start_frame': a, 'end_frame': b, 'start_s': ts, 'end_s': te,
                'role_frame_ids': roles, 'unique_frame_ids': indices, 'duplicate_roles_removed': 3 - len(indices),
                'selection_hash': hashlib.sha256(key.encode('ascii')).hexdigest(),
                'source_segment_sha256': hashlib.sha256(json.dumps(segment, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest(),
                'boundary_semantics': 'source boundary views; interior end is next segment start; no semantic truth label',
                'selected_for_vlm': False})
        if previous != length - 1:
            raise ValueError('last source endpoint omitted')
        selected = {r['segment_index'] for r in sorted(episode_rows, key=lambda r: (r['selection_hash'], r['segment_index']))[:per_episode]}
        for row in episode_rows:
            row['selected_for_vlm'] = row['segment_index'] in selected
        rows.extend(episode_rows)
    return {'schema_version': 'signal-keyframes-v1', 'seed': seed, 'maximum_segments_per_episode': per_episode,
            'selection_method': 'smallest SHA256(seed:episode:segment_index:start:end) per episode before model inference',
            'episodes': len(seen), 'candidate_segments': len(rows), 'selected_segments': sum(r['selected_for_vlm'] for r in rows),
            'unselected_status': 'not annotated by this VLM run', 'segments': rows}
