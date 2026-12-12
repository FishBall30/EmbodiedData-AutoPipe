"""Bounded dense-frame tracking contracts, independent of model loading.

IDs describe model tracks and a frozen mask-IoU boundary association. They are
not independently verified physical identities. Missing masks stay missing.
"""
from __future__ import annotations
import hashlib
import math
import numpy as np

LABELS = ('cup', 'robot gripper', 'coffee capsule')
DIRECTIONS = ('forward', 'backward')


def chunk_ranges(length, size=50):
    if type(length) is not int or length < 1 or type(size) is not int or not 2 <= size <= 64:
        raise ValueError('positive frame count and block size 2..64 required')
    return [(a, min(a + size, length)) for a in range(0, length, size)]


def binary_iou(a, b):
    if a is None or b is None:
        return None
    if type(a) is not np.ndarray or type(b) is not np.ndarray or a.dtype != bool or b.dtype != bool or a.shape != b.shape or a.ndim != 2:
        raise ValueError('equal two-dimensional Boolean masks required')
    union = int(np.count_nonzero(a | b))
    return int(np.count_nonzero(a & b)) / union if union else None


def mask_box(mask):
    rows, columns = np.nonzero(mask)
    return [int(columns.min()), int(rows.min()), int(columns.max()) + 1, int(rows.max()) + 1] if len(rows) else None


def select_boxes(detections, shape):
    if type(detections) is not list:
        raise ValueError('detection list required')
    selected = {}
    for row in detections:
        if type(row) is not dict or row.get('label') not in LABELS:
            raise ValueError('known detector candidate class required')
        score, box = row.get('score'), row.get('box_xyxy')
        if type(score) not in (int, float) or not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError('finite detector score required')
        if type(box) is not list or len(box) != 4 or any(type(x) not in (int, float) or not math.isfinite(x) for x in box):
            raise ValueError('four finite box coordinates required')
        x1, y1, x2, y2 = box
        if not 0 <= x1 < x2 <= shape[1] or not 0 <= y1 < y2 <= shape[0]:
            raise ValueError('box outside frame')
        previous = selected.get(row['label'])
        if previous is None or score > previous['score']:
            selected[row['label']] = row
    return [label for label in LABELS if label in selected], selected


def track_chunk(frames, endpoint_detections, tracker):
    """Two fresh bounded SAM sessions; no cross-block hidden model memory."""
    if type(frames) is not list or not 1 <= len(frames) <= 64:
        raise ValueError('bounded frame list 1..64 required')
    if type(frames[0]) is not np.ndarray:
        raise ValueError('RGB arrays required')
    shape = frames[0].shape
    if len(shape) != 3 or shape[2] != 3 or any(type(f) is not np.ndarray or f.dtype != np.uint8 or f.shape != shape for f in frames):
        raise ValueError('equal RGB uint8 frames required')
    if set(endpoint_detections) != set(DIRECTIONS):
        raise ValueError('both actual endpoint detections required')
    masks, identities, calls = {}, {}, {}
    for direction in DIRECTIONS:
        active, selected = select_boxes(endpoint_detections[direction], shape)
        identities[direction] = {label: i + 1 for i, label in enumerate(active)}
        masks[direction] = {label: [None] * len(frames) for label in LABELS}
        calls[direction] = {'model_frames': 0, 'active_objects': len(active)}
        if not active:
            continue
        order = list(range(len(frames))) if direction == 'forward' else list(reversed(range(len(frames))))
        result = tracker.track_boxes([frames[i] for i in order], [selected[label]['box_xyxy'] for label in active])
        if len(result) != len(frames):
            raise ValueError('tracker dropped a source frame')
        for position, row in enumerate(result):
            if type(row.get('sample_index')) is not int or row['sample_index'] != position:
                raise ValueError('tracker frame order mismatch')
            objects = row['objects']
            if len(objects) != len(active) or any(type(o.get('object_id')) is not int for o in objects) or [o['object_id'] for o in objects] != list(range(1, len(active) + 1)):
                raise ValueError('tracker object IDs differ from prompted IDs')
            for label, obj in zip(active, objects, strict=True):
                mask = obj['mask']
                if type(mask) is not np.ndarray or mask.dtype != bool or mask.shape != shape[:2]:
                    raise ValueError('invalid tracker mask')
                masks[direction][label][order[position]] = mask
        calls[direction]['model_frames'] = len(result)
    return {'masks': masks, 'sam_clip_object_ids': identities, 'calls': calls}


class BoundaryAssociator:
    """Chronological adjacent-block linking, separately for both SAM directions."""
    def __init__(self, episode_id, threshold=.1):
        if type(episode_id) is not int or episode_id < 0 or type(threshold) not in (int, float) or not 0 < threshold <= 1:
            raise ValueError('episode and positive boundary IoU gate required')
        self.episode_id, self.threshold = episode_id, threshold
        self.next_start = 0
        self.previous = {direction: {} for direction in DIRECTIONS}
        self.serial = {direction: 0 for direction in DIRECTIONS}

    def restore_completed_block(self, block, packed):
        """Restore the exact last saved masks/IDs after byte-verified recovery."""
        if block['episode_id'] != self.episode_id or block['start_frame'] != self.next_start:
            raise ValueError('recovered block does not continue this episode')
        count = block['end_frame_exclusive'] - block['start_frame']
        height, width = [int(x) for x in packed['height_width']]
        for direction in DIRECTIONS:
            present = packed[direction + '_present']
            values = packed[direction + '_packed']
            if present.shape != (count, len(LABELS)) or present.dtype != bool or values.dtype != np.uint8 or values.shape != (count, len(LABELS), (height * width + 7) // 8):
                raise ValueError('recovered packed mask dimensions differ')
            for column, label in enumerate(LABELS):
                link = block['boundary_associations'][direction][label]
                if link['track_id'] is None:
                    if present[:, column].any(): raise ValueError('missing track has saved masks')
                    self.previous[direction][label] = None
                else:
                    if not present[:, column].all(): raise ValueError('active clip track lacks per-frame mask')
                    mask = np.unpackbits(values[-1, column], count=height * width, bitorder='little').reshape(height, width).astype(bool)
                    self.previous[direction][label] = {'last_mask': mask, 'track_id': link['track_id']}
        counts = block['association_serial_after']
        if set(counts) != set(DIRECTIONS) or any(type(x) is not int or x < self.serial[d] for d, x in counts.items()):
            raise ValueError('recovered trajectory counters reversed')
        self.serial = dict(counts)
        self.next_start = block['end_frame_exclusive']

    def associate(self, start, tracked):
        if type(start) is not int or start != self.next_start:
            raise ValueError('blocks must be contiguous and chronological')
        lengths = {len(tracked['masks'][d][label]) for d in DIRECTIONS for label in LABELS}
        if len(lengths) != 1 or not next(iter(lengths)):
            raise ValueError('equal nonempty mask sequence lengths required')
        count = lengths.pop()
        output = {}
        for direction in DIRECTIONS:
            output[direction] = {}
            for label in LABELS:
                sequence = tracked['masks'][direction][label]
                local_id = tracked['sam_clip_object_ids'][direction].get(label)
                prior = self.previous[direction].get(label)
                overlap = binary_iou(prior['last_mask'], sequence[0]) if prior else None
                candidate_id = f'episode-{self.episode_id:03d}/class-{LABELS.index(label)}'
                if local_id is None:
                    row = {'candidate_class_id': candidate_id, 'sam_clip_object_id': None,
                           'clip_track_id': None, 'track_id': None, 'boundary_iou': overlap,
                           'association': 'missing_endpoint_detection'}
                    self.previous[direction][label] = None
                else:
                    linked = prior is not None and overlap is not None and overlap >= self.threshold
                    if linked:
                        track_id = prior['track_id']
                    else:
                        self.serial[direction] += 1
                        track_id = f'episode-{self.episode_id:03d}/{direction}/track-{self.serial[direction]:04d}'
                    row = {'candidate_class_id': candidate_id, 'sam_clip_object_id': local_id,
                           'clip_track_id': f'episode-{self.episode_id:03d}/block-{start:04d}/{direction}/sam-{local_id}',
                           'track_id': track_id, 'boundary_iou': overlap,
                           'association': 'adjacent_mask_iou_link' if linked else 'new_fragment',
                           'previous_track_id': prior['track_id'] if prior else None}
                    self.previous[direction][label] = {'last_mask': sequence[-1], 'track_id': track_id}
                output[direction][label] = row
        self.next_start += count
        return output


def summarize_frames(start, metadata, tracked, associations, consistency_threshold=.3):
    if type(consistency_threshold) not in (int, float) or not 0 <= consistency_threshold <= 1:
        raise ValueError('consistency threshold must be a probability')
    count = len(metadata)
    rows = []
    for offset, meta in enumerate(metadata):
        if meta['frame_id'] != start + offset:
            raise ValueError('source metadata frame order mismatch')
        objects = []
        for label in LABELS:
            views = {}
            for direction in DIRECTIONS:
                mask = tracked['masks'][direction][label][offset]
                views[direction] = {**associations[direction][label],
                    'status': 'missing' if mask is None else 'predicted_nonempty' if mask.any() else 'predicted_empty',
                    'area_pixels': int(mask.sum()) if mask is not None else None,
                    'box_xyxy': mask_box(mask) if mask is not None else None,
                    'boolean_mask_sha256': hashlib.sha256(mask.tobytes(order='C')).hexdigest() if mask is not None else None}
            value = binary_iou(tracked['masks']['forward'][label][offset], tracked['masks']['backward'][label][offset])
            objects.append({'label': label, 'views': views, 'bidirectional_iou': value,
                            'comparison_kind': 'block_endpoint_anchor' if offset in (0, count - 1) else 'propagation_only',
                            'low_consistency_candidate': value < consistency_threshold if value is not None else None})
        rows.append({**meta, 'objects': objects})
    return rows


def pack_masks(tracked, shape):
    """Little-endian packed masks plus presence; zero is not used for missing."""
    count = len(tracked['masks']['forward'][LABELS[0]])
    arrays = {}
    for direction in DIRECTIONS:
        dense = np.zeros((count, len(LABELS), *shape), dtype=bool)
        present = np.zeros((count, len(LABELS)), dtype=bool)
        for column, label in enumerate(LABELS):
            for index, mask in enumerate(tracked['masks'][direction][label]):
                if mask is not None:
                    dense[index, column] = mask
                    present[index, column] = True
        arrays[direction + '_present'] = present
        arrays[direction + '_packed'] = np.packbits(dense.reshape(count, len(LABELS), -1), axis=-1, bitorder='little')
    arrays['height_width'] = np.asarray(shape, dtype=np.int64)
    return arrays
