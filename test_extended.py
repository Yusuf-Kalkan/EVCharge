import itertools
import unittest

import numpy as np
from scipy.sparse import csc_matrix

from extended import Scenario, solve_nominal, solve_robust, solve_single_upgrade_loss


class ExtendedModelTest(unittest.TestCase):
    def setUp(self):
        self.a = Scenario(3, csc_matrix([[1, 0, 1, 0], [0, 1, 0, 1]]),
                          np.array([9., 3.]), 0.)
        self.b = Scenario(8, csc_matrix([[0, 1, 1, 0], [1, 0, 0, 1]]),
                          np.array([8., 4.]), 0.)

    def test_robust_matches_exhaustive_shared_plan(self):
        cases = [self.a, self.b]
        refs = [solve_nominal(case, 1)[1] for case in cases]
        selected, ratio, _ = solve_robust(cases, refs, 1)
        expected = max(min(case.gain([j])/ref for case, ref in zip(cases, refs))
                       for j in range(4))
        self.assertAlmostEqual(ratio, expected)
        self.assertEqual(list(selected), [2])

    def test_single_loss_matches_exhaustive(self):
        case = Scenario(5, csc_matrix([[1, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]),
                        np.array([15., 9., 5.]), 0.)
        nominal, upper, _ = solve_nominal(case, 2)
        picks, result, _ = solve_single_upgrade_loss(case, nominal, upper, 2)
        expected = max(min(case.gain([a]), case.gain([b]))
                       for a, b in itertools.combinations(range(4), 2))
        self.assertEqual(len(picks), 2)
        self.assertAlmostEqual(result, expected)


if __name__ == "__main__":
    unittest.main()
