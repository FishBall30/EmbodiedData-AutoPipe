import json
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from embodied_data.semantic_quality import *

def sample():
    return {"scene":{"task":"move cup","lighting":"unknown","occlusion":"low"},
            "objects":[{"name":"cup","material":"unknown","position":"center","evidence_frames":[0,1]}],
            "segments":[{"start_frame":0,"end_frame":1,"action":"move","object":"cup","gripper":"changing","description":"candidate motion"}],"relations":[]}

class SemanticTests(unittest.TestCase):
    def test_valid_schema_and_no_json_repair(self):
        value=sample();self.assertEqual(parse_semantics(json.dumps(value)),value)
        for text in ('```json\n'+json.dumps(value)+'\n```','{"scene":{},"scene":{}}',json.dumps(value)+' trailing'):
            with self.assertRaises(ValueError):parse_semantics(text)
    def test_bounds_unknown_names_and_boolean_time(self):
        for field,value in (("end_frame",5),("start_frame",True),("object","unobserved")):
            data=sample();data['segments'][0][field]=value
            with self.assertRaises(ValueError):parse_semantics(json.dumps(data))
    def test_signal_is_candidate_only(self):
        result=signal_consistency(sample(),[[0]*14,[0]*14],[0,1])
        self.assertEqual(result[0]['status'],'candidate_conflict')
        self.assertIsNone(result[0]['physical_grasp_truth'])
        data=sample();data['segments'][0]['gripper']='closed'
        self.assertEqual(signal_consistency(data,[[0]*14,[0]*14],[0,1])[0]['status'],'not_evaluable')
    def test_priority_recovery_retained(self):
        result=value_priority(1,3,recovery_candidate=True)
        self.assertAlmostEqual(result['review_priority'],1)
        self.assertEqual(result['decision'],'retain_pending_review')
    def test_matrix_unknown_and_rare_counts(self):
        row=dict(phase='unknown',object_material='cup:unknown',position='center',occlusion='unknown',lighting='bright_proxy')
        matrix=diversity_matrix([row,row])
        self.assertEqual(matrix['observed_cells'],1)
        self.assertEqual(matrix['unknown_counts']['object_material'],2)
        self.assertEqual(matrix['rare_cell_review_candidates'],[])

if __name__=='__main__':unittest.main()
