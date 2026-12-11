import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from embodied_data.completion_benchmark import *

def original():
    mask=np.zeros((5,10,200),dtype=bool);mask[:,:,10:20]=True
    return {'timestamps_s':np.arange(1100)/50,'state':np.column_stack((np.arange(1100)*.001,np.ones(1100))),
            'masks':mask,'reverse_masks':mask.copy(),'task':'coffee','expected_task':'coffee'}

class InjectionTests(unittest.TestCase):
    def test_exactly_twenty_percent_test_original_groups(self):
        chosen=selected_test_episodes();splits=episode_splits()
        self.assertEqual(len(chosen),2);self.assertTrue(all(splits[e]=='test'for e in chosen))
    def test_edits_have_independent_bytes_and_original_unchanged(self):
        source=original();before=bundle_hash(source)
        for kind in TYPES:
            changed,manifest=inject(source,kind)
            self.assertEqual(manifest['expected_edit_labels'],[kind])
            self.assertNotEqual(bundle_hash(changed),before)
            self.assertEqual(bundle_hash(source),before)
        self.assertEqual(detect(source)['labels'],[])
    def test_five_manually_constructed_changes_are_detected(self):
        for kind in TYPES:
            modified,_=inject(original(),kind)
            self.assertIn(kind,detect(modified)['labels'])
    def test_missing_masks_are_excluded_not_fake_success(self):
        source=original();source['masks']=None
        with self.assertRaises(ValueError):inject(source,'mask_drift')
        self.assertEqual(detect(source)['not_evaluable'],['mask_drift'])
    def test_hand_confusion_oracle_keeps_false_positive_and_miss(self):
        cases=[{'expected_edit_labels':['frame_drop'],'predicted':{'labels':['frame_drop'],'not_evaluable':[]}},
               {'expected_edit_labels':['frame_drop'],'predicted':{'labels':[],'not_evaluable':[]}},
               {'expected_edit_labels':[],'predicted':{'labels':['frame_drop'],'not_evaluable':[]}},
               {'expected_edit_labels':[],'predicted':{'labels':[],'not_evaluable':[]}}]
        counts=confusion(cases)['by_type']['frame_drop']
        self.assertEqual([counts[k]for k in ('tp','fp','fn','tn')],[1,1,1,1])
        self.assertEqual(counts['precision'],.5);self.assertEqual(counts['recall'],.5)

if __name__=='__main__':unittest.main()
