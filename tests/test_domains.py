import unittest
from experimental.domains import quantile


class QuantileTest(unittest.TestCase):
    def test_linear_interpolation_and_ties(self):
        self.assertAlmostEqual(quantile([10, 0], .33), 3.3)
        self.assertAlmostEqual(quantile([10, 0], .67), 6.7)
        self.assertEqual(quantile([1, 1, 1], .33), 1)
