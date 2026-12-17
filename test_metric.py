import unittest
import numpy as np
from fcdtm import score, sample_indices


class MetricTest(unittest.TestCase):
    def test_means(self):
        args = ([[2, 4], [0, 0]], [1, 0], [[4, 4], [2, 8]],
                [.75, .25], [[1, 0], [0, 1]], [1, 0])
        self.assertEqual(score(*args), {"HardPL": 11., "SoftPL": 6.})
        missing = score(*args[:3], [0., 0.], *args[4:])
        self.assertTrue(all(np.isnan(x) for x in missing.values()))
        with self.assertRaises(ValueError):
            score(args[0], [0, 0], *args[2:])

    def test_sampling(self):
        ix = sample_indices(np.ones(3000, bool), 42)
        self.assertEqual(len(set(ix)), 2048)
        np.testing.assert_array_equal(ix, sample_indices(np.ones(3000, bool), 42))

    def test_tie_and_guard(self):
        out = score([[0]], [1], [[1]], [.5], [[1], [0]], [0, 0])
        self.assertTrue(np.isnan(out["HardPL"]))
        self.assertAlmostEqual(out["SoftPL"], 1e7)
