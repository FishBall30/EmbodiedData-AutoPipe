import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from embodied_data.trajectory_quality import *

class TrajectoryTests(unittest.TestCase):
    def test_irregular_time_constant_velocity(self):
        t=np.array([0.,.2,.7,1.5,2.])
        result=kinematics(t,np.column_stack((2*t,-t)),unit="m")
        np.testing.assert_allclose(result["velocity"]["values"],[[2,-1]]*4,atol=1e-12)
        np.testing.assert_allclose(result["acceleration"]["values"],0,atol=1e-12)
        self.assertTrue(result["physical_translation"])
    def test_quadratic_midpoint_derivatives(self):
        t=np.array([0.,1.,2.,3.,4.]);q=(3*t*t)[:,None]
        result=kinematics(t,q,unit="rad")
        np.testing.assert_allclose(result["velocity"]["values"],[[3],[9],[15],[21]])
        np.testing.assert_allclose(result["acceleration"]["values"],6)
        np.testing.assert_allclose(result["jerk"]["values"],0)
        self.assertFalse(result["physical_translation"])
    def test_idle_recovery_kept_and_entropy_not_quality(self):
        result=idle_candidates([0,1,2,3],[[0,0]]*4,unit="unknown",step_norm_threshold=.01,recovery_segments=[(1,2)])
        self.assertEqual(len(result),1);self.assertTrue(result[0]["recovery_protected"])
        self.assertEqual(result[0]["decision"],"retain_pending_review")
        self.assertEqual(trajectory_entropy([[0,0],[1,0],[0,0]])["entropy_bits"],1.)
    def test_contact_is_plane_cue_not_collision(self):
        result=plane_contact_cues([[0,0,-.01],[0,0,0],[0,0,.1]],[0,0,1],0)
        self.assertEqual(result["negative_side_beyond_tolerance_count"],1)
        self.assertEqual(result["near_plane_count"],1)
        self.assertIsNone(result["physical_collision_confirmed"])
    def test_density_excludes_whole_training_episode(self):
        fit=FeatureDensity([[1,0],[1,0],[0,1],[0,1]],[1,1,2,2],split="development",k=1,quantile=.95)
        self.assertEqual(fit.fit_distances,[1,1,1,1])
        self.assertEqual(fit.score([[1,0]])[0]["knn_cosine_distance"],0)
        self.assertTrue(fit.score([[-1,-1]])[0]["low_density_candidate"])
        with self.assertRaises(ValueError):FeatureDensity([[1,0],[0,1]],[1,2],split="test")
    def test_bad_time_units_and_numeric(self):
        for times,values in (([0,0],[[0],[1]]),([0,1],[[True],[0]]),([0,1],[[float('nan')],[0]])):
            with self.assertRaises(ValueError):kinematics(times,values,unit="m")
        with self.assertRaises(ValueError):kinematics([0,1],[[0],[1]],unit="cm")

if __name__=="__main__":unittest.main()
