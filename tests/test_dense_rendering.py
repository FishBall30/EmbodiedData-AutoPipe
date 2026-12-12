"""Hand-oracle CPU controls; never loads a model or claims mask ground truth."""
from pathlib import Path
import hashlib
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import render_dense_bridge as renderer


def fixture():
    mask = np.array([[True, False, True], [False, False, True]], bool)
    packed = np.zeros((1, 3, 1), np.uint8)
    packed[0, 0] = np.packbits(mask.reshape(-1), bitorder='little')
    arrays = {'height_width': np.array([2, 3])}
    for d in renderer.DIRECTIONS:
        arrays[d + '_present'] = np.array([[True, True, False]])
        arrays[d + '_packed'] = packed.copy()
    objects = []
    for label, value in zip(renderer.LABELS, (mask, np.zeros_like(mask), None)):
        view = {'status': 'missing' if value is None else 'predicted_nonempty' if value.any() else 'predicted_empty',
            'boolean_mask_sha256': None if value is None else hashlib.sha256(value.tobytes()).hexdigest()}
        objects.append({'label': label, 'views': {d: dict(view) for d in renderer.DIRECTIONS}})
    return arrays, mask, {'objects': objects}


class DenseRenderingTests(unittest.TestCase):
    def test_exact_unpack_empty_missing(self):
        arrays, mask, frame = fixture(); actual = renderer.frame_masks(arrays, 0, (2, 3))
        for d in renderer.DIRECTIONS:
            np.testing.assert_array_equal(actual[d]['cup'], mask)
            self.assertFalse(actual[d]['robot gripper'].any())
            self.assertIsNone(actual[d]['coffee capsule'])
        renderer.verify_frame_masks(actual, frame)

    def test_invalid_shape_offset_dtype_and_width(self):
        arrays, _, _ = fixture()
        for offset, shape in ((0, (3, 2)), (1, (2, 3)), (True, (2, 3))):
            with self.subTest(offset=offset, shape=shape), self.assertRaises(ValueError): renderer.frame_masks(arrays, offset, shape)
        arrays['forward_present'] = arrays['forward_present'].astype(np.uint8)
        with self.assertRaises(ValueError): renderer.frame_masks(arrays, 0, (2, 3))
        arrays, _, _ = fixture(); arrays['forward_packed'] = np.zeros((1, 3, 2), np.uint8)
        with self.assertRaises(ValueError): renderer.frame_masks(arrays, 0, (2, 3))

    def test_changed_mask_missing_or_class_order_rejected(self):
        arrays, _, frame = fixture(); masks = renderer.frame_masks(arrays, 0, (2, 3))
        masks['forward']['cup'][0, 0] = False
        with self.assertRaisesRegex(ValueError, 'status/hash'): renderer.verify_frame_masks(masks, frame)
        masks = renderer.frame_masks(arrays, 0, (2, 3)); masks['forward']['coffee capsule'] = np.zeros((2, 3), bool)
        with self.assertRaisesRegex(ValueError, 'status/hash'): renderer.verify_frame_masks(masks, frame)
        frame['objects'].reverse()
        with self.assertRaisesRegex(ValueError, 'candidate classes'): renderer.verify_frame_masks(masks, frame)

    def test_missing_overlay_preserves_source_pixels(self):
        rgb = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
        np.testing.assert_array_equal(np.asarray(renderer.overlay(rgb, {k: None for k in renderer.LABELS})), rgb)

    def test_paths_and_archived_git_bytes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); report = root / 'reports/run.json'; report.parent.mkdir(); report.write_bytes(b'{}')
            for name in ('../outside.json', str(root.parent / 'outside.json')):
                with self.assertRaises(ValueError): renderer.member(root, name)
            with patch.object(renderer.subprocess, 'check_output', return_value=b'{"changed":true}'):
                with self.assertRaisesRegex(ValueError, 'committed Git blob'): renderer.archived_json(root, report)

    def test_raw_artifact_change_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); path = root / 'raw.json'; path.write_bytes(b'original')
            info = {'artifacts_sha256': {'raw.json': renderer.sha(path)}}
            self.assertEqual(renderer.verified_member(root, info, 'raw.json'), path)
            path.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'changed'): renderer.verified_member(root, info, 'raw.json')

    def test_probe_failed_or_dirty_receipt_is_not_formal(self):
        good = {'status': 'completed', 'exit_code': 0, 'working_tree_clean': True, 'source_unchanged_during_run': True, 'phase': 'dense'}
        for key, value in (('phase', 'dense_probe'), ('status', 'failed'), ('exit_code', 1), ('working_tree_clean', False), ('source_unchanged_during_run', False)):
            with self.subTest(key=key), patch.object(renderer, 'archived_json', return_value=({**good, key: value}, {})):
                with self.assertRaisesRegex(ValueError, 'completed clean unchanged'): renderer.open_stage(ROOT, ROOT / 'reports/fake.json', ('dense',))

    def test_formal_requires_vlm_before_making_output(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); output = root / 'reports/figures/new'
            args = ['renderer', '--repo-root', str(root), '--dense-run', 'absent.json', '--prepare-run', 'absent.json', '--output-dir', str(output)]
            with patch.object(sys, 'argv', args), self.assertRaises(SystemExit) as error: renderer.main()
            self.assertEqual(error.exception.code, 2); self.assertFalse(output.exists())


if __name__ == '__main__': unittest.main()
