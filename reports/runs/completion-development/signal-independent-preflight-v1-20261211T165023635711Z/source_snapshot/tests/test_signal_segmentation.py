import copy
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from embodied_data.signal_segmentation import fit_thresholds, segment_signals


def thresholds(high=2., low=.5):
    return {'fit_split': 'development', 'channels': [{'channel': i, 'high_native_per_s': high, 'low_native_per_s': low} for i in range(14)]}


class SignalSegmentationTests(unittest.TestCase):
    def test_irregular_dt_hand_boundaries_and_no_action_claim(self):
        t = [0., 1., 3., 4., 6.]
        x = np.zeros((5, 14)); x[:, 6] = [0, 0, 4, 4, 4]
        x[:, 0] = [0, 1, 7, 8, 8]  # |v| = 1,3,1,0; maximum ends at t=3.
        result = segment_signals(t, x, thresholds(), minimum_separation_s=.1)
        self.assertEqual([b['timestamp_s'] for b in result['boundaries']], [0, 1, 3, 6])
        self.assertEqual([(c['kind'], c['timestamp_s']) for c in result['candidates']],
                         [('gripper_change_onset', 1), ('joint_speed_local_maximum', 3), ('gripper_change_offset', 3)])
        self.assertTrue(all(s['atomic_action_label'] == 'unknown' for s in result['segments']))
        self.assertIsNone(result['physical_open_closed_calibration'])

    def test_local_minimum_and_plateau_tie(self):
        x = np.zeros((6, 14)); x[:, 0] = [0, 3, 3, 6, 9, 9]
        result = segment_signals(range(6), x, thresholds(), minimum_separation_s=.1)
        self.assertEqual([(c['kind'], c['frame_index']) for c in result['candidates']],
                         [('joint_speed_local_minimum', 2), ('joint_speed_local_maximum', 3)])

    def test_full_cover_static_and_minimum_gap_merge(self):
        result = segment_signals([0, 1, 2], np.zeros((3, 14)), thresholds())
        self.assertEqual([(s['start_frame'], s['end_frame']) for s in result['segments']], [(0, 2)])
        x = np.zeros((5, 14)); x[:, 6] = [0, 0, 4, 4, 4]
        result = segment_signals([0, 1, 2, 3, 4], x, thresholds(), minimum_separation_s=1.5)
        self.assertEqual([b['frame_index'] for b in result['boundaries']], [0, 2, 4])
        self.assertEqual(sum(len(b['candidate_indices']) for b in result['boundaries']), len(result['candidates']))

    def test_fit_independent_quantile_order_and_holdout_rejection(self):
        x = np.zeros((3, 14)); x[:, 6] = [0, 1, 3]
        a = {'episode_id': 3, 'split': 'development', 'timestamps_s': [0, 1, 2], 'state': x}
        b = {**a, 'episode_id': 9}
        fit = fit_thresholds([a, b], quantile=.5)
        self.assertAlmostEqual(fit['channels'][6]['high_native_per_s'], 1.5)
        self.assertEqual(fit, fit_thresholds([b, a], quantile=.5))
        self.assertIsNone(fit['channels'][0]['high_native_per_s'])
        for rows in ([a, a], [{**a, 'split': 'test'}], []):
            with self.assertRaises(ValueError): fit_thresholds(rows)

    def test_frozen_fit_not_changed_by_test_signal(self):
        x = np.zeros((3, 14)); x[:, 6] = [0, 1, 3]
        fit = fit_thresholds([{'episode_id': 0, 'split': 'development', 'timestamps_s': [0, 1, 2], 'state': x}])
        old = copy.deepcopy(fit)
        output = segment_signals([0, 1, 2], x * 100, fit)
        self.assertEqual(fit, old)
        self.assertIn(0, output['unavailable_threshold_channels'])

    def test_crop_endpoints_are_censored_not_known_action_changes(self):
        x = np.zeros((3, 14)); x[:, 6] = [0, 3, 6]
        output = segment_signals([0, 1, 2], x, thresholds())
        self.assertEqual([c['kind'] for c in output['candidates']],
                         ['gripper_change_left_censored', 'gripper_change_right_censored'])
        self.assertEqual([b['frame_index'] for b in output['boundaries']], [0, 2])

    def test_reject_invalid_dimensions_time_bool_and_thresholds(self):
        x = np.zeros((3, 14))
        for t, values in (([0, 0, 1], x), ([0, True, 2], x), ([0, 1, 2], x[:, :13]), ([0, 1, 2], np.full((3, 14), np.nan))):
            with self.assertRaises(ValueError): segment_signals(t, values, thresholds())
        for high in (True, float('inf'), 0):
            with self.assertRaises(ValueError): segment_signals([0, 1, 2], x, thresholds(high=high))


if __name__ == '__main__': unittest.main()
