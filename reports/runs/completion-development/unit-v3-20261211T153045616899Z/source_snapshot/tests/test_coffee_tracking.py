import importlib.util
from pathlib import Path
import sys
import unittest
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
SPEC=importlib.util.spec_from_file_location('coffee_vision_cli',ROOT/'scripts/run_coffee_vision.py')
pipeline=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(pipeline)

class FakeTracker:
    """Only tests orchestration; does not pretend to be SAM inference."""
    def __init__(self):self.calls=[]
    def track_boxes(self,frames,boxes):
        self.calls.append({'length':len(frames),'boxes':boxes})
        result=[]
        for i in range(len(frames)):
            objects=[]
            for j,box in enumerate(boxes):
                mask=np.zeros((10,10),dtype=bool);x1,y1,x2,y2=map(int,box);mask[y1:y2,x1:x2]=True
                objects.append({'object_id':j+1,'mask':mask})
            result.append({'sample_index':i,'objects':objects})
        return result

def detection(label,box):return {'label':label,'score':.8,'box_xyxy':box}
class TrackingOrchestrationTests(unittest.TestCase):
    def test_late_object_admitted_by_redetection(self):
        frames=[np.zeros((10,10,3),dtype=np.uint8)for _ in range(5)]
        detections={'0':[],'2':[detection('cup',[1,1,3,3])],'4':[detection('cup',[5,5,8,8])]}
        tracker=FakeTracker();masks,events=pipeline.track_direction(tracker,frames,detections,['cup'])
        self.assertEqual(set(masks['cup']),{2,3,4})
        self.assertTrue(next(e for e in events if e['sample_index']==2)['newly_initialized'])
        self.assertTrue(masks['cup'][4][6,6]);self.assertFalse(masks['cup'][4][1,1])
    def test_endpoint_only_detection_is_preserved(self):
        frames=[np.zeros((10,10,3),dtype=np.uint8)for _ in range(5)]
        detections={'0':[],'2':[],'4':[detection('cup',[1,1,3,3])]}
        masks,events=pipeline.track_direction(FakeTracker(),frames,detections,['cup'])
        self.assertEqual(set(masks['cup']),{4})
    def test_missing_redetection_is_recorded_with_fallback(self):
        frames=[np.zeros((10,10,3),dtype=np.uint8)for _ in range(5)]
        detections={'0':[detection('cup',[1,1,3,3])],'2':[],'4':[]}
        masks,events=pipeline.track_direction(FakeTracker(),frames,detections,['cup'])
        self.assertEqual(set(masks['cup']),set(range(5)))
        self.assertEqual(events[1]['prompt_source'],'tracked_mask_bbox')
        self.assertTrue(events[1]['redetection_missing_candidate'])
if __name__=='__main__':unittest.main()
