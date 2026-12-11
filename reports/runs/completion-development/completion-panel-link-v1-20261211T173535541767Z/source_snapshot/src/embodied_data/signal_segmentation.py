"""Automatic native-state boundary candidates, not labeled physical actions.

Gripper indices follow the fixed source schema (6 and 13). Their units, open/
closed calibration, FK and contact truth are unknown. Derivatives use actual dt;
joint channels stay separate rather than mixing unknown units into one norm.
"""
from __future__ import annotations
import hashlib
import json
import math
import numpy as np
from .trajectory_quality import numeric

GRIPPERS = (6, 13)
JOINTS = tuple(i for i in range(14) if i not in GRIPPERS)


def _signal(times, state):
    t, x = numeric(times, 1, 'timestamps'), numeric(state, 2, 'state')
    if len(t) < 3 or x.shape != (len(t), 14) or np.any(np.diff(t) <= 0):
        raise ValueError('strict increasing seconds and N by 14 native state required')
    with np.errstate(over='ignore', divide='ignore', invalid='ignore'):
        speed = np.abs(np.diff(x, axis=0) / np.diff(t)[:, None])
    if not np.isfinite(speed).all():
        raise ValueError('native derivative overflow')
    return t, x, speed


def fit_thresholds(episodes, *, quantile=.9, low_ratio=.25):
    """Fit channel-wise nonzero speed quantiles using development groups only."""
    if type(quantile) not in (int, float) or not .5 <= quantile < 1 or type(low_ratio) not in (int, float) or not 0 < low_ratio < 1:
        raise ValueError('invalid development quantile or hysteresis ratio')
    if not episodes:
        raise ValueError('development episodes required')
    by_id = {}
    for row in episodes:
        eid = row['episode_id']
        if type(eid) is not int or eid < 0 or eid in by_id or row.get('split') != 'development':
            raise ValueError('unique development-only group identity required')
        by_id[eid] = _signal(row['timestamps_s'], row['state'])
    digest = hashlib.sha256()
    speeds = []
    for eid, (times, state, speed) in sorted(by_id.items()):
        digest.update(str(eid).encode() + b'\0')
        for array in (times, state):
            canonical = np.asarray(array, dtype='<f8', order='C')
            digest.update(str(canonical.shape).encode() + b'\0' + canonical.tobytes())
        speeds.append(speed)
    combined = np.concatenate(speeds)
    channels = []
    for channel in range(14):
        moving = combined[:, channel][combined[:, channel] > 1e-12]
        high = float(np.quantile(moving, quantile)) if len(moving) else None
        channels.append({'channel': channel, 'high_native_per_s': high,
                         'low_native_per_s': high * low_ratio if high is not None else None,
                         'positive_velocity_intervals': int(len(moving))})
    return {'fit_split': 'development', 'fit_groups': len(by_id),
            'fit_intervals': int(len(combined)), 'fit_input_sha256': digest.hexdigest(),
            'quantile': quantile, 'low_ratio': low_ratio, 'channels': channels,
            'units': 'native state units unknown, divided by actual seconds',
            'meaning': 'statistical boundary candidate thresholds; not open/closed or physical limits'}


def segment_signals(times, state, fit, *, minimum_separation_s=.25):
    t, _, speed = _signal(times, state)
    if type(minimum_separation_s) not in (int, float) or not math.isfinite(minimum_separation_s) or minimum_separation_s <= 0:
        raise ValueError('positive finite boundary separation required')
    if fit.get('fit_split') != 'development' or len(fit.get('channels', [])) != 14:
        raise ValueError('frozen development channel thresholds required')
    candidates, unavailable = [], []

    def add(index, channel, kind, velocity):
        candidates.append({'frame_index': index, 'timestamp_s': float(t[index]),
                           'channel': channel, 'kind': kind,
                           'speed_native_per_s': float(velocity),
                           'physical_state': 'unknown'})

    for channel, threshold in enumerate(fit['channels']):
        if threshold.get('channel') != channel:
            raise ValueError('threshold channel ordering differs')
        high, low = threshold['high_native_per_s'], threshold['low_native_per_s']
        if high is None or low is None:
            if high is not None or low is not None:
                raise ValueError('inconsistent unknown threshold')
            unavailable.append(channel)
            continue
        if type(high) not in (int, float) or type(low) not in (int, float) or not math.isfinite(high) or not math.isfinite(low) or not 0 < low < high:
            raise ValueError('finite positive channel thresholds required')
        values = speed[:, channel]
        if channel in GRIPPERS:
            moving = False
            for interval, value in enumerate(values):
                if not moving and value >= high:
                    add(interval, channel, 'gripper_change_left_censored' if interval == 0 else 'gripper_change_onset', value)
                    moving = True
                elif moving and value <= low:
                    add(interval, channel, 'gripper_change_offset', value)
                    moving = False
            if moving:
                add(len(t)-1, channel, 'gripper_change_right_censored', values[-1])
        else:
            for interval in range(1, len(values)-1):
                left, value, right = values[interval-1:interval+2]
                # Strict-left/non-strict-right selects the start of a plateau.
                if value > left and value >= right and value >= high:
                    add(interval+1, channel, 'joint_speed_local_maximum', value)
                elif value < left and value <= right and value <= low and max(left, right) >= high:
                    add(interval+1, channel, 'joint_speed_local_minimum', value)
    candidates.sort(key=lambda c: (c['frame_index'], c['channel'], c['kind']))
    boundaries = [{'frame_index': 0, 'timestamp_s': float(t[0]), 'candidate_indices': [], 'endpoint': True}]
    for candidate_index, candidate in enumerate(candidates):
        index = candidate['frame_index']
        if index == len(t)-1:
            continue
        if float(t[index]) - boundaries[-1]['timestamp_s'] >= minimum_separation_s:
            boundaries.append({'frame_index': index, 'timestamp_s': float(t[index]), 'candidate_indices': [], 'endpoint': False})
        boundaries[-1]['candidate_indices'].append(candidate_index)
    # Source endpoints are always retained, even for a short last interval.
    boundaries.append({'frame_index': len(t)-1, 'timestamp_s': float(t[-1]),
                       'candidate_indices': [i for i, c in enumerate(candidates) if c['frame_index'] == len(t)-1], 'endpoint': True})
    segments = [{'start_frame': a['frame_index'], 'end_frame': b['frame_index'],
                 'start_s': a['timestamp_s'], 'end_s': b['timestamp_s'],
                 'interval_semantics': '[start,end), final segment includes source endpoint' if i == len(boundaries)-2 else '[start,end)',
                 'atomic_action_label': 'unknown', 'decision': 'retain_pending_review'}
                for i, (a, b) in enumerate(zip(boundaries, boundaries[1:]))]
    return {'candidates': candidates, 'boundaries': boundaries, 'segments': segments,
            'source_frames': len(t), 'unavailable_threshold_channels': unavailable,
            'minimum_separation_s': minimum_separation_s,
            'method': 'gripper native-change hysteresis plus per-joint speed local extrema; chronological minimum-gap merge',
            'semantic_action_accuracy': None, 'physical_open_closed_calibration': None,
            'units': 'unknown native units; not XYZ m/s', 'human_review': 'pending'}
