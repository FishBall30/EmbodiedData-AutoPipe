from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from embodied_data.bop_source import fit_inverse_depth,apply_inverse_depth

class BopCalibrationTests(unittest.TestCase):
    def test_two_parameter_calibration_then_heldout_formula(self):
        x=np.array([[1.,2.],[3.,4.]])
        fit=fit_inverse_depth([x],[1/(2*x+.5)],split='calibration',pixel_stride=1)
        self.assertAlmostEqual(fit['a'],2);self.assertAlmostEqual(fit['b'],.5)
        prediction,counts=apply_inverse_depth(np.array([[5.,6.]]),fit)
        np.testing.assert_allclose(prediction,[[1/10.5,1/12.5]])
        self.assertEqual(counts['valid_pixels'],2)
    def test_reject_heldout_fit_and_constant_single_anchor(self):
        with self.assertRaises(ValueError):fit_inverse_depth([np.ones((2,2))],[np.ones((2,2))],split='heldout')
        with self.assertRaises(ValueError):fit_inverse_depth([np.ones((2,2))],[np.ones((2,2))],split='calibration',pixel_stride=1)
    def test_negative_inverse_kept_as_invalid_with_coverage(self):
        prediction,counts=apply_inverse_depth([[-1,0,1]],{'a':1.,'b':0.})
        np.testing.assert_array_equal(prediction,[[0,0,1]])
        self.assertEqual(counts['invalid_inverse_pixels'],2)

if __name__=='__main__':unittest.main()
