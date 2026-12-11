import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from embodied_data.coffee_source import episode_splits, sample_indices

class CoffeeSourceTests(unittest.TestCase):
    def test_split_is_exact_disjoint_and_stable(self):
        groups=episode_splits()
        self.assertEqual(groups,episode_splits())
        self.assertEqual(set(groups),set(range(50)))
        self.assertEqual([list(groups.values()).count(name) for name in ("development","validation","test")],[30,10,10])
        self.assertNotEqual(groups,episode_splits(1))
    def test_samples_match_predeclared_endpoints(self):
        self.assertEqual(sample_indices(1100),[0,274,549,824,1099])
        self.assertEqual(sample_indices(2,2),[0,1])
        for length,count in ((1,5),(5,6),(True,2),(5,1)):
            with self.assertRaises(ValueError): sample_indices(length,count)

if __name__=="__main__":unittest.main()
