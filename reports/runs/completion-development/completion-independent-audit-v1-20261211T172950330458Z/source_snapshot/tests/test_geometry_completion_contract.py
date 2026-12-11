"""Synthetic CLI integration: invalid GT never breaks independent RGBD or bridges pairs."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
spec=importlib.util.spec_from_file_location('geometry_completion_tested_cli',ROOT/'scripts/run_geometry_completion.py')
cli=importlib.util.module_from_spec(spec);spec.loader.exec_module(cli)
from embodied_data.geometry import COORDINATE_FRAME,validate_calibration


class GeometryCompletionContractTests(unittest.TestCase):
    def test_invalid_then_valid_current_does_not_bridge_previous_pose(self):
        relative=np.arange(1,26,dtype=np.float32).reshape(5,5)
        metric=1/(relative.astype(float)*.1+1)
        camera=validate_calibration({'camera_model':'pinhole','width':5,'height':5,'K':[[5,0,2],[0,5,2],[0,0,1]],'distortion_model':'none','pixel_convention':'integer_center','coordinate_frame':COORDINATE_FRAME})
        class Reader:
            scenes=['test/000001'];assets={'fixture':True}
            def __enter__(self):return self
            def __exit__(self,*args):return None
            def selection(self,count):return [{'scene':self.scenes[0],'image_id':i,'split':'calibration'if i<2 else'heldout'}for i in range(6)]
            def load(self,item,*,allow_invalid_pose):
                if not allow_invalid_pose:raise AssertionError('explicit availability required')
                invalid=item['image_id']==2
                return {**item,'rgb':np.zeros((5,5,3),dtype=np.uint8),'metric_depth_m':metric,'calibration':camera,'depth_scale_mm':1,
                        'camera_frame':COORDINATE_FRAME,'ground_truth_provenance':'independent synthetic fixture, no real model',
                        'objects':[{'object_id':1,'instance_index':0,'visible_box_xyxy':[0,0,5,5],'visible_mask':np.ones((5,5),dtype=bool),
                                    'rotation_m2c':None if invalid else np.eye(3),'translation_m2c_m':np.zeros(3),
                                    'rotation_annotation_normalization':{'status':'not_evaluable'if invalid else'available'}}]}
            def verify_unchanged(self):return True
        class Depth:
            def infer(self,rgb):return relative.copy()
            def metadata(self):return {'synthetic_stub':True}
            def verify_unchanged(self):return True
        class Sam(Depth):
            def __init__(self,*args):pass
            def track_boxes(self,frames,boxes):return [{'objects':[{'mask':np.ones((5,5),dtype=bool)}]}]
        with tempfile.TemporaryDirectory()as folder:
            task_root=Path(folder);(task_root/'configs').mkdir()
            (task_root/'configs/completion.json').write_text(json.dumps({'cpu_threads':cli.CPU_THREADS,'geometry':{'maximum_cloud_points':1000,'icp_max_iterations':30,'icp_max_correspondence_m':.08,'icp_trim_fraction':.8}}),encoding='utf-8')
            output=task_root/'data/processed/result'
            with patch.multiple(cli,ROOT=task_root,BopReader=Reader,CompletionDepthEstimator=Depth,BoxSam2Tracker=Sam),patch.object(sys,'argv',['run_geometry_completion.py','--output',str(output)]),contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(),0)
            poses=json.loads((output/'pose.json').read_text())
            self.assertEqual([(p['previous_image_id'],p['image_id'],p['status'])for p in poses],[(1,2,'not_evaluable'),(2,3,'not_evaluable'),(3,4,'evaluated'),(4,5,'evaluated')])
            summary=json.loads((output/'summary.json').read_text())
            self.assertEqual(summary['sam_conditional_segmentation']['instances'],4)
            self.assertEqual(summary['relative_pose']['evaluated_pairs'],2)
            self.assertEqual(summary['relative_pose']['excluded_pairs'],2)
            self.assertEqual(summary['frame_count'],6)


if __name__=='__main__':unittest.main()
