import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from embodied_data.interview_algorithms import *


class AlgorithmsTests(unittest.TestCase):
    def test_matrix_boundaries(self):
        matrix = [[1,2,3],[4,5,6],[7,8,9]]
        self.assertEqual(rotate_square(matrix), [[7,4,1],[8,5,2],[9,6,3]])
        self.assertEqual(matrix[0], [1,2,3])
        self.assertEqual(spiral_order(matrix), [1,2,3,6,9,8,7,4,5])
        for value in ([], [[]], [[1]], [[1,2,3]], [[1],[2],[3]]):
            self.assertEqual(len(spiral_order(value)), sum(len(row) for row in value))

    def test_container_exhaustive_pair_oracle(self):
        rng = np.random.default_rng(3)
        for length in range(10):
            values = rng.integers(0, 10, length).tolist()
            oracle = max((min(values[i],values[j])*(j-i) for i in range(length) for j in range(i+1,length)), default=0)
            self.assertEqual(max_water(values), oracle)

    def test_prefix_sum_negative_and_zero(self):
        for values in ([1,1,1], [0,0,0], [1,-1,0,2,-2]):
            for target in (-1,0,1,2):
                oracle = sum(sum(values[i:j]) == target for i in range(len(values)) for j in range(i+1,len(values)+1))
                self.assertEqual(count_subarrays(values, target), oracle)

    def test_queue_interleaving(self):
        queue = TwoStackQueue()
        for value in (1,2): queue.push(value)
        self.assertEqual(queue.pop(),1)
        queue.push(3)
        self.assertEqual(queue.peek(),2)
        self.assertEqual([queue.pop(),queue.pop()],[2,3])
        self.assertTrue(queue.empty())
        with self.assertRaises(IndexError): queue.pop()

    def test_iou_and_nms_independent_area_oracle(self):
        self.assertAlmostEqual(box_iou([0,0,2,2],[1,1,3,3]), 1/7)
        self.assertEqual(box_iou([0,0,1,1],[1,0,2,1]), 0)
        self.assertIsNone(box_iou([0,0,0,0],[0,0,0,0]))
        self.assertEqual(nms([[0,0,2,2],[0,0,2,2],[4,4,6,6]],[.9,.9,.8]),[0,2])

    def test_filter_and_graph(self):
        np.testing.assert_array_equal(median_filter([1,1,50,1,1]), [1,1,1,1,1])
        graph = {"a":["b","c"],"b":["d"],"c":["e"],"d":["e"],"e":[],"f":[]}
        self.assertEqual(bfs_shortest_path(graph,"a","e"),["a","c","e"])
        self.assertIsNone(bfs_shortest_path(graph,"a","f"))
        self.assertEqual(bfs_shortest_path(graph,"a","a"),["a"])

    def test_convolution_hand_calculation_channels_and_stride(self):
        x = np.arange(1,10).reshape(1,1,3,3)
        weight = np.array([[[[1,0],[0,-1]]]])
        np.testing.assert_array_equal(conv2d_numpy(x, weight), -4*np.ones((1,1,2,2)))
        np.testing.assert_array_equal(conv2d_numpy(np.concatenate([x,x],axis=1),np.ones((1,2,2,2)),[1],stride=2),[[[[25]]]])
        np.testing.assert_array_equal(conv2d_numpy([[[[2]]]], [[[[3]]]], [1], padding=1), [[[[1,1,1],[1,7,1],[1,1,1]]]])

    def test_invalid_shapes_and_values(self):
        with self.assertRaises(ValueError): rotate_square([[1,2]])
        with self.assertRaises(ValueError): max_water([1,-1])
        with self.assertRaises(ValueError): nms([[1,0,0,1]],[1])
        with self.assertRaises(ValueError): median_filter([1,2],2)
        with self.assertRaises(ValueError): conv2d_numpy(np.ones((1,1,2,2)),np.ones((1,2,1,1)))


if __name__ == "__main__": unittest.main()
