"""Stream and PTS-check the fixed coffee camera, retaining one bounded block."""
from __future__ import annotations
import hashlib
import numpy as np
from .completion_assets import ROOT, resource_info
from .coffee_source import episode_splits


def iter_coffee_chunks(groups, *, chunk_size=50, episode_ids=None, max_chunks_per_episode=None):
    import av
    from .dense_tracking import chunk_ranges
    if len(groups) != 50 or [g['episode_id'] for g in groups] != list(range(50)):
        raise ValueError('fixed fifty episode groups required')
    selected = list(range(50)) if episode_ids is None else list(episode_ids)
    if len(set(selected)) != len(selected) or any(type(x) is not int or not 0 <= x < 50 for x in selected):
        raise ValueError('unique episode IDs 0..49 required')
    if max_chunks_per_episode is not None and (type(max_chunks_per_episode) is not int or not 1 <= max_chunks_per_episode <= 22):
        raise ValueError('explicit bounded development probe limit required')
    ranges = chunk_ranges(1100, chunk_size)
    selected_ranges = ranges if max_chunks_per_episode is None else ranges[:max_chunks_per_episode]
    wanted = {(eid, a): b for eid in selected for a, b in selected_ranges}
    splits = episode_splits()
    path = ROOT / resource_info('coffee')['directory'] / 'videos/observation.images.cam_high/chunk-000/file-000.mp4'
    previous, decoded, frames, metadata, current = None, 0, [], [], None
    with av.open(str(path)) as container:
        for index, frame in enumerate(container.decode(video=0)):
            if index >= 55000 or frame.pts is None or frame.time_base is None:
                raise ValueError('source frame count/PTS mismatch')
            decoded += 1
            eid, local = divmod(index, 1100)
            group = groups[eid]
            pts = float(frame.pts * frame.time_base)
            if (previous is not None and pts <= previous) or abs(pts - (group['video_start_s'] + group['timestamps_s'][local])) > .002:
                raise ValueError('source PTS/table alignment mismatch')
            previous = pts
            start = local // chunk_size * chunk_size
            key = (eid, start)
            if key not in wanted:
                continue
            if current is None:
                current = key
            if current != key:
                raise ValueError('unexpected incomplete decode block')
            rgb = frame.to_ndarray(format='rgb24')
            if rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8:
                raise ValueError('source RGB contract differs')
            frames.append(rgb)
            metadata.append({'episode_id': eid, 'split': splits[eid], 'frame_id': local,
                'global_frame_index': index, 'video_pts_s': pts,
                'episode_timestamp_s': float(group['timestamps_s'][local]),
                'rgb_sha256': hashlib.sha256(rgb.tobytes(order='C')).hexdigest()})
            if local + 1 == wanted[key]:
                yield eid, start, metadata, frames
                frames, metadata, current = [], [], None
    if decoded != 55000 or frames:
        raise ValueError('source did not terminate at complete fifty-episode boundary')
