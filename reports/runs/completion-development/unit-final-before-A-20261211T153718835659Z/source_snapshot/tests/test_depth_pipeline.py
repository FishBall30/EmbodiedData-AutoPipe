from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
import run_depth


class DepthPipelineTests(unittest.TestCase):
    def test_config_validation(self):
        original = json.loads((ROOT/'configs/day5.json').read_text())
        invalid = [{'schema_version':True},{'frame_indices':[0,120]},
            {'episode_indices':[False,*range(1,10)]},{'rgb_edge_threshold':False},
            {'depth_edge_threshold':float('nan')},{'edge_tolerance_pixels':1.5},
            {'source_geometry_policy':'assume meters'},{'unexpected':1}]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'config.json'
            for changes in invalid:
                value = deepcopy(original); value.update(changes)
                path.write_text(json.dumps(value))
                with self.subTest(changes=changes), self.assertRaises(ValueError): run_depth.load_config(path)

    def test_output_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp); (path/'sentinel').write_text('keep')
            with self.assertRaises(ValueError): run_depth.run('synthetic',path,ROOT/'configs/day5.json')
            self.assertEqual((path/'sentinel').read_text(),'keep')

    def test_source_path_is_local_and_resolved(self):
        for path in (ROOT/'reports/source',ROOT/'data/processed',ROOT/'data/processed/../../reports'):
            with self.subTest(path=path),self.assertRaises(ValueError): run_depth.local_directory(path)

    def test_review_hash_tamper_rejected_before_model(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)
            (path/'fake').write_text('not source')
            with patch.object(run_depth,'local_directory',return_value=path):
                with self.assertRaisesRegex(ValueError,'frozen Day4'):run_depth.validate_review(path)

    def test_synthetic_run_is_model_free_and_matches_oracle(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'out'
            result=run_depth.run('synthetic',path,ROOT/'configs/day5.json')
            self.assertFalse(result['model_inference_performed'])
            self.assertTrue(result['all_synthetic_checks_passed'])
            self.assertIsNone(result['source_metric_depth_accuracy'])
            self.assertEqual(len(json.loads((path/'edge_benchmark.json').read_text())),5)

    def test_panel_has_four_original_size_views(self):
        rgb=np.zeros((64,128,3),dtype=np.uint8)
        depth=np.arange(8192,dtype=np.float32).reshape(64,128)
        settings=run_depth.load_config(ROOT/'configs/day5.json')
        panel=run_depth.panel(rgb,[depth>4000],depth,settings,'synthetic test')
        self.assertEqual(panel.size,(256,232))


if __name__=='__main__':unittest.main()
