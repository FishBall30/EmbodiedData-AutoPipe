import unittest
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import numpy as np
from embodied_data.depth_quality import (depth_statistics, normalized_relative,
    edge_agreement, edges, dilate)


class DepthQualityTests(unittest.TestCase):
    def test_analytic_step_and_one_pixel_tolerance(self):
        depth = np.zeros((4, 7)); depth[:, 3:] = 9
        rgb = np.zeros((4, 7, 3), dtype=np.uint8); rgb[:, 4:] = 255
        exact = edge_agreement(rgb, depth, tolerance=0)
        near = edge_agreement(rgb, depth, tolerance=1)
        self.assertEqual(exact['depth_to_rgb_fraction'], 0)
        self.assertEqual(near['depth_to_rgb_fraction'], 1)
        self.assertEqual(near['depth_edge_pixels'], 4)

    def test_no_wraparound(self):
        mask = np.zeros((3, 5), dtype=bool); mask[1, 0] = True
        self.assertFalse(dilate(mask, 1)[:, -1].any())
        self.assertEqual(int(dilate(mask, 1).sum()), 6)

    def test_flat_is_null_not_perfect(self):
        result = edge_agreement(np.zeros((3, 3, 3), dtype=np.uint8), np.ones((3, 3)))
        self.assertIsNone(result['depth_to_rgb_fraction'])
        self.assertIsNone(result['rgb_to_depth_fraction'])

    def test_texture_only(self):
        rgb = np.zeros((3, 4, 3), dtype=np.uint8); rgb[:, 2:] = 255
        result = edge_agreement(rgb, np.ones((3, 4)))
        self.assertIsNone(result['depth_to_rgb_fraction'])
        self.assertEqual(result['rgb_to_depth_fraction'], 0)

    def test_affine_display_invariance(self):
        a = np.arange(12).reshape(3, 4)
        np.testing.assert_allclose(normalized_relative(a), normalized_relative(a*7+30))

    def test_empty_mask_and_quantiles(self):
        a = np.array([[1, 2], [3, 4]])
        self.assertEqual(depth_statistics(a)['median'], 2.5)
        self.assertIsNone(depth_statistics(a, np.zeros_like(a, dtype=bool))['median'])

    def test_invalid_depth(self):
        for value in ([], [[True]], [[float('nan')]], [[float('inf')]], ['2']):
            with self.subTest(value=value), self.assertRaises(ValueError):
                normalized_relative(value)

    def test_signed_relative_values_are_preserved(self):
        self.assertEqual(depth_statistics([[-2, 0, 1]])['negative_pixels'], 1)
        self.assertEqual(depth_statistics([[-2, 0, 1]])['min'], -2)

    def test_extreme_finite_values_stay_finite(self):
        with np.errstate(all='raise'):
            np.testing.assert_array_equal(normalized_relative([[-1e308,1e308]]), [[0,1]])
            self.assertEqual(depth_statistics([[1e308,1e308]])['median'], 1e308)
        with self.assertRaises(ValueError): normalized_relative([[True,2]])

    def test_invalid_masks_and_settings(self):
        for mask in (np.zeros((2, 3), dtype=bool), [[1]]):
            with self.assertRaises(ValueError): depth_statistics([[1]], mask)
        for threshold in (0, -1, True, float('nan'), 2):
            with self.assertRaises(ValueError): edges([[0, 1]], threshold)
        for radius in (True, -1, 5, .5):
            with self.assertRaises(ValueError): dilate(np.ones((1, 1), dtype=bool), radius)
        with self.assertRaises(ValueError): edge_agreement(np.zeros((2, 2, 3)), np.ones((2, 2)))


if __name__ == '__main__': unittest.main()
