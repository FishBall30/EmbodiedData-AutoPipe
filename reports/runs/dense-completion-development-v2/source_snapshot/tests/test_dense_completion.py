"""Hand-oracle controls for dense tracking, source frames and exact recovery."""
from __future__ import annotations
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from embodied_data.dense_tracking import chunk_ranges, binary_iou, track_chunk, BoundaryAssociator, summarize_frames, pack_masks, LABELS
from embodied_data.segment_frames import build_segment_plan
from embodied_data.incremental_outputs import atomic_json, commit_unit, verify_unit, recover_prefix
from embodied_data.dense_source import iter_coffee_chunks


def detection(label='cup', box=None):
    return {'label': label, 'score': .8, 'box_xyxy': box or [0., 0., 2., 2.]}


class PixelTracker:
    """Explicit synthetic backend, no weights or model inference."""
    def __init__(self): self.calls = []
    def track_boxes(self, frames, boxes):
        self.calls.append([int(frame[0, 0, 0]) for frame in frames])
        return [{'sample_index': i, 'objects': [{'object_id': column + 1,
                 'mask': frame[:, :, 0] > 0} for column in range(len(boxes))]} for i, frame in enumerate(frames)]


def frames(n=3):
    result = []
    for i in range(n):
        rgb = np.zeros((3, 4, 3), np.uint8); rgb[:2, :2] = i + 1; result.append(rgb)
    return result


def tracked(n=3, include=True):
    return track_chunk(frames(n), {d: [detection()] if include else [] for d in ('forward', 'backward')}, PixelTracker())


def episode(eid=0, bounds=(0, 2, 5), split='development'):
    return {'episode_id': eid, 'source_frames': bounds[-1] + 1, 'split': split,
            'segments': [{'start_frame': a, 'end_frame': b, 'start_s': a / 50., 'end_s': b / 50.}
                         for a, b in zip(bounds, bounds[1:])]}


class DenseTrackingTests(unittest.TestCase):
    def test_exact_dense_coverage_with_remainder(self):
        for length in (1, 49, 50, 51, 1100):
            covered = [i for a, b in chunk_ranges(length) for i in range(a, b)]
            self.assertEqual(covered, list(range(length)))
        self.assertEqual(len(chunk_ranges(1100)), 22)
        for length, size in ((True, 50), (0, 50), (2, True), (100, 65)):
            with self.assertRaises(ValueError): chunk_ranges(length, size)

    def test_reverse_predictions_restore_actual_source_order(self):
        backend = PixelTracker(); f = frames()
        output = track_chunk(f, {'forward': [detection()], 'backward': [detection()]}, backend)
        self.assertEqual(backend.calls, [[1, 2, 3], [3, 2, 1]])
        for i in range(3):
            self.assertTrue(np.array_equal(output['masks']['forward']['cup'][i], f[i][:, :, 0] > 0))
            self.assertTrue(np.array_equal(output['masks']['backward']['cup'][i], f[i][:, :, 0] > 0))

    def test_missing_detection_never_becomes_black_predicted_mask(self):
        backend = PixelTracker()
        output = track_chunk(frames(), {'forward': [], 'backward': []}, backend)
        self.assertEqual(backend.calls, [])
        associations = BoundaryAssociator(2).associate(0, output)
        rows = summarize_frames(0, [{'frame_id': i} for i in range(3)], output, associations)
        self.assertEqual(len(rows), 3)
        for row in rows:
            self.assertEqual(len(row['objects']), 3)
            for obj in row['objects']:
                self.assertIsNone(obj['bidirectional_iou'])
                self.assertTrue(all(v['status'] == 'missing' and v['track_id'] is None for v in obj['views'].values()))
        packed = pack_masks(output, (3, 4))
        self.assertFalse(packed['forward_present'].any())

    def test_block_identity_association_is_direction_specific(self):
        state = BoundaryAssociator(7)
        first = state.associate(0, tracked())
        second = state.associate(3, tracked())
        for direction in ('forward', 'backward'):
            self.assertEqual(first[direction]['cup']['track_id'], second[direction]['cup']['track_id'])
            self.assertNotEqual(first[direction]['cup']['clip_track_id'], second[direction]['cup']['clip_track_id'])
            self.assertEqual(second[direction]['cup']['association'], 'adjacent_mask_iou_link')
        self.assertNotEqual(first['forward']['cup']['track_id'], first['backward']['cup']['track_id'])

    def test_low_iou_and_missing_break_ids_without_relabeling_source(self):
        state = BoundaryAssociator(1)
        first = state.associate(0, tracked())
        far = tracked()
        for direction in ('forward', 'backward'):
            for m in far['masks'][direction]['cup']: m[:] = False; m[2, 3] = True
        second = state.associate(3, far)
        self.assertNotEqual(first['forward']['cup']['track_id'], second['forward']['cup']['track_id'])
        self.assertEqual(second['forward']['cup']['boundary_iou'], 0.)
        absent = state.associate(6, tracked(include=False))
        final = state.associate(9, tracked())
        self.assertIsNone(absent['forward']['cup']['track_id'])
        self.assertIsNone(final['forward']['cup']['previous_track_id'])
        self.assertEqual(first['forward']['cup']['candidate_class_id'], final['forward']['cup']['candidate_class_id'])

    def test_iou_hand_oracle_and_empty_undefined(self):
        a = np.array([[1, 1], [0, 0]], bool); b = np.array([[0, 1], [1, 0]], bool)
        self.assertEqual(binary_iou(a, b), 1 / 3)
        self.assertIsNone(binary_iou(np.zeros((2, 2), bool), np.zeros((2, 2), bool)))
        self.assertIsNone(binary_iou(None, b))

    def test_packed_masks_round_trip_preserves_missing_vs_empty(self):
        value = tracked()
        value['masks']['forward']['cup'][1][:] = False
        packed = pack_masks(value, (3, 4))
        decoded = np.unpackbits(packed['forward_packed'], axis=-1, count=12, bitorder='little').reshape(3, 3, 3, 4).astype(bool)
        self.assertTrue(packed['forward_present'][:, 0].all())
        self.assertFalse(packed['forward_present'][:, 1:].any())
        self.assertFalse(decoded[1, 0].any())
        self.assertTrue(np.array_equal(decoded[0, 0], value['masks']['forward']['cup'][0]))

    def test_restore_prefix_produces_same_next_ids_and_masks(self):
        original = BoundaryAssociator(3); value = tracked()
        links = original.associate(0, value)
        block = {'episode_id': 3, 'start_frame': 0, 'end_frame_exclusive': 3,
                 'boundary_associations': links, 'association_serial_after': dict(original.serial)}
        resumed = BoundaryAssociator(3)
        resumed.restore_completed_block(block, pack_masks(value, (3, 4)))
        self.assertEqual(original.associate(3, tracked()), resumed.associate(3, tracked()))
        with self.assertRaises(ValueError): resumed.associate(99, tracked())

    def test_tracker_drops_frame_or_object_is_rejected(self):
        class Bad(PixelTracker):
            def track_boxes(self, frames, boxes): return super().track_boxes(frames, boxes)[:-1]
        with self.assertRaises(ValueError): track_chunk(frames(), {'forward': [detection()], 'backward': []}, Bad())
        with self.assertRaises(ValueError): track_chunk(frames(), {'forward': [detection(box=[0., 0., 9., 2.])], 'backward': []}, PixelTracker())

    def test_boolean_object_id_is_not_integer_one(self):
        class Bad(PixelTracker):
            def track_boxes(self, frames, boxes):
                result = super().track_boxes(frames, boxes); result[0]['objects'][0]['object_id'] = True; return result
        with self.assertRaises(ValueError): track_chunk(frames(), {'forward': [detection()], 'backward': []}, Bad())
        with self.assertRaises(ValueError): track_chunk(['not RGB'], {'forward': [], 'backward': []}, PixelTracker())


class SegmentSelectionTests(unittest.TestCase):
    def test_all_segments_manifest_and_fixed_per_episode_subset(self):
        rows = [episode(2, (0, 2, 5, 7, 10)), episode(0, (0, 1, 3, 5))]
        plan = build_segment_plan(rows, per_episode=2)
        self.assertEqual(plan['candidate_segments'], 7)
        self.assertEqual(plan['selected_segments'], 4)
        self.assertEqual(plan, build_segment_plan(list(reversed(rows)), per_episode=2))
        for eid in (0, 2):
            e = [r for r in plan['segments'] if r['episode_id'] == eid]
            expected = {r['segment_index'] for r in sorted(e, key=lambda r: r['selection_hash'])[:2]}
            self.assertEqual({r['segment_index'] for r in e if r['selected_for_vlm']}, expected)

    def test_short_segment_deduplicates_role_frames(self):
        row = build_segment_plan([episode(bounds=(0, 1))])['segments'][0]
        self.assertEqual(row['role_frame_ids'], {'start_boundary': 0, 'middle': 0, 'end_boundary': 1})
        self.assertEqual(row['unique_frame_ids'], [0, 1])
        self.assertEqual(row['duplicate_roles_removed'], 1)

    def test_corrupt_gap_overlap_bool_and_endpoint_rejected(self):
        variants = []
        for key, val in (('start_frame', 1), ('end_frame', 0), ('start_frame', True), ('end_s', float('nan'))):
            e = episode(); e['segments'][0][key] = val; variants.append(e)
        e = episode(); e['source_frames'] += 1; variants.append(e)
        for row in variants:
            with self.assertRaises(ValueError): build_segment_plan([row])
        with self.assertRaises(ValueError): build_segment_plan([episode(), episode()])

    def test_selection_does_not_use_action_labels(self):
        e = episode(bounds=(0, 2, 4, 6, 8))
        original = build_segment_plan([e])
        for row in e['segments']: row['atomic_action_label'] = 'invented optimistic outcome'
        changed = build_segment_plan([e])
        self.assertEqual([r['selected_for_vlm'] for r in original['segments']], [r['selected_for_vlm'] for r in changed['segments']])

    def test_timestamp_boundary_gap_rejected(self):
        row = episode(); row['segments'][1]['start_s'] += .001
        with self.assertRaises(ValueError): build_segment_plan([row])


class IncrementalRecoveryTests(unittest.TestCase):
    def fixture(self, root):
        source, output = root / 'old', root / 'new'
        source.mkdir(); output.mkdir()
        identity = {'model': 'synthetic control', 'source': 1}
        atomic_json(source / 'execution_identity.json', identity); atomic_json(source / 'owner.json', {'pid': 10})
        return source, output, identity

    def test_complete_failed_model_result_is_kept_without_success_selection(self):
        with tempfile.TemporaryDirectory() as temp:
            source, output, identity = self.fixture(Path(temp))
            one = source / 'one'; one.mkdir(); atomic_json(one / 'raw.json', {'valid': False, 'raw': 'malformed model result'})
            commit_unit(one)
            two = source / 'two'; two.mkdir(); (two / 'raw.json.writing').write_bytes(b'partial')
            result = recover_prefix(source, output, ['one', 'two'], identity, owner_alive=lambda _: False)
            self.assertEqual(result['completed_units'], ['one'])
            self.assertEqual((output / 'one/raw.json').read_bytes(), (one / 'raw.json').read_bytes())
            self.assertFalse((output / 'two').exists())
            self.assertEqual(len(result['partial_units_preserved_at_source']), 1)
            self.assertTrue((two / 'raw.json.writing').exists())

    def test_digest_tamper_and_incomplete_unit_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp); (p / 'raw.txt').write_text('first'); commit_unit(p)
            (p / 'raw.txt').write_text('changed')
            with self.assertRaises(ValueError): verify_unit(p)
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp); (p / 'partial.writing').write_bytes(b'incomplete')
            with self.assertRaises(ValueError): commit_unit(p)

    def test_live_owner_and_nonprefix_history_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            source, output, identity = self.fixture(Path(temp))
            with self.assertRaises(ValueError): recover_prefix(source, output, [], identity, owner_alive=lambda _: True)
            two = source / 'two'; two.mkdir(); (two / 'raw').write_text('done'); commit_unit(two)
            with self.assertRaises(ValueError): recover_prefix(source, output, ['one', 'two'], identity, owner_alive=lambda _: False)

    def test_changed_source_identity_and_path_escape_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            source, output, identity = self.fixture(Path(temp))
            with self.assertRaises(ValueError): recover_prefix(source, output, [], {'model': 'different'}, owner_alive=lambda _: False)
            with self.assertRaises(ValueError): recover_prefix(source, output, ['../escape'], identity, owner_alive=lambda _: False)

    def test_atomic_immutable_output_cannot_be_replaced(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / 'result.json'; atomic_json(p, {'x': 1})
            with self.assertRaises(FileExistsError): atomic_json(p, {'x': 2})
            self.assertEqual(json.loads(p.read_text()), {'x': 1})

    def test_unexpected_completed_unit_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            source, output, identity = self.fixture(Path(temp))
            p = source / 'unknown'; p.mkdir(); (p / 'raw').write_text('done'); commit_unit(p)
            with self.assertRaises(ValueError): recover_prefix(source, output, [], identity, owner_alive=lambda _: False)


class SourcePTSControls(unittest.TestCase):
    def module(self, invalid_index=None):
        class Frame:
            time_base = 1 / 50
            def __init__(self, index): self.index = index; self.pts = index + (5 if index == invalid_index else 0)
            def to_ndarray(self, format):
                assert format == 'rgb24'
                return np.full((480, 640, 3), self.index % 256, np.uint8)
        class Container:
            def __enter__(self): return self
            def __exit__(self, *args): return None
            def decode(self, video): return (Frame(i) for i in range(55000))
        return types.SimpleNamespace(open=lambda _: Container())

    def groups(self):
        return [{'episode_id': eid, 'video_start_s': eid * 22., 'timestamps_s': np.arange(1100) / 50.} for eid in range(50)]

    def test_cross_episode_global_offset_and_every_frame_once(self):
        with patch.dict(sys.modules, {'av': self.module()}):
            chunks = list(iter_coffee_chunks(self.groups(), episode_ids=[37], max_chunks_per_episode=2))
        self.assertEqual([c[1] for c in chunks], [0, 50])
        metadata = [r for _, _, rows, _ in chunks for r in rows]
        self.assertEqual([r['global_frame_index'] for r in metadata], list(range(37 * 1100, 37 * 1100 + 100)))
        self.assertEqual([r['frame_id'] for r in metadata], list(range(100)))
        self.assertEqual(int(chunks[0][3][0][0, 0, 0]), 37 * 1100 % 256)

    def test_bad_pts_in_unselected_episode_still_rejected(self):
        with patch.dict(sys.modules, {'av': self.module(invalid_index=17)}):
            with self.assertRaises(ValueError): list(iter_coffee_chunks(self.groups(), episode_ids=[37], max_chunks_per_episode=1))


if __name__ == '__main__': unittest.main()
