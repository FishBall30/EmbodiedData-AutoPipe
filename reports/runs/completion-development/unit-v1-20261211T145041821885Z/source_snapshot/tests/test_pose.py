import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from embodied_data.pose import rigid_alignment, icp, transform_points, oriented_box, pose_error, rotation_from_sixd


class PoseTests(unittest.TestCase):
    def setUp(self):
        self.cloud = np.array([[0,0,0], [1,0,0], [0,2,0], [0,0,3], [1,1,2]], dtype=float)
        self.R = np.array([[0,-1,0],[1,0,0],[0,0,1]], dtype=float)
        self.t = np.array([.3,-.2,.4])

    def test_known_correspondences_recover_hand_transform(self):
        target = np.array([[.3,-.2,.4],[.3,.8,.4],[-1.7,-.2,.4],[.3,-.2,3.4],[-.7,.8,2.4]])
        result = rigid_alignment(self.cloud, target, unit="m")
        np.testing.assert_allclose(result["rotation"], self.R, atol=1e-12)
        np.testing.assert_allclose(result["translation_m"], self.t, atol=1e-12)
        self.assertLess(result["rmse_m"], 1e-12)

    def test_icp_small_translation_without_correspondence_oracle(self):
        # Point spacing greatly exceeds the initial displacement.
        target = self.cloud + [.02,-.01,.03]
        result = icp(self.cloud, target, unit="m", max_correspondence_m=.1, trim_fraction=1)
        np.testing.assert_allclose(result["translation_m"], [.02,-.01,.03], atol=1e-12)
        self.assertTrue(result["converged"])
        self.assertEqual(result["inliers"], 5)

    def test_icp_insufficient_match_reports_failure_not_perfect_fit(self):
        result = icp(self.cloud, self.cloud+20, unit="m")
        self.assertEqual(result["reason"], "insufficient_correspondences")
        self.assertFalse(result["converged"])
        self.assertIsNone(result["inlier_rmse_m"])

    def test_degenerate_and_bad_inputs(self):
        for value in ([[0,0,0],[1,0,0],[2,0,0]], [[0,0,0]]*3):
            with self.assertRaises(ValueError): rigid_alignment(value, value, unit="m")
        for value in ([[True,0,0],[0,1,0],[0,0,1]], [[float("nan"),0,0],[0,1,0],[0,0,1]]):
            with self.assertRaises(ValueError): rigid_alignment(value, value, unit="m")
        with self.assertRaises(ValueError): rigid_alignment(self.cloud, self.cloud, unit="relative")
        with self.assertRaises(ValueError): transform_points(self.cloud, np.diag([1,1,-1]), self.t, unit="m")

    def test_sixd_is_not_defined_for_every_input(self):
        np.testing.assert_allclose(rotation_from_sixd([1,0,0,0,1,0]), np.eye(3))
        for invalid in ([0]*6, [1,0,0,2,0,0], [True,0,0,0,1,0]):
            with self.assertRaises(ValueError): rotation_from_sixd(invalid)

    def test_symmetric_obb_declares_orientation_ambiguity(self):
        cube = np.array([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)])
        result = oriented_box(cube, unit="m")
        self.assertTrue(result["orientation_ambiguous"])
        self.assertFalse(result["semantic_pose"])
        np.testing.assert_allclose(result["center_m"], [0,0,0])

    def test_pose_error_hand_angle_and_distance(self):
        error = pose_error(self.R, [.3,.4,0], np.eye(3), [0,0,0], unit="m")
        self.assertAlmostEqual(error["rotation_error_deg"], 90.)
        self.assertAlmostEqual(error["translation_error_m"], .5)


if __name__ == "__main__": unittest.main()
