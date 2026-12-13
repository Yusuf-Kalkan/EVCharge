"""Check exact search and LP bounds against brute force on small instances."""
import itertools
import math
import unittest

import numpy as np
from depth import compress, solve_budget_branch_bound, gain, heuristic, lp_relaxation


class ModelTest(unittest.TestCase):
    def test_small_seeded_cases(self):
        rng = np.random.default_rng(335)
        for trial in range(24):
            a = rng.random((10, 7)) < .35
            a[0,0] = True
            w = rng.integers(1, 21, 10).astype(float)
            count_model = trial % 2 == 0
            costs = np.ones(7, int) if count_model else rng.integers(1, 5, 7)
            budget = 4
            unique, weights = compress(a, w)
            start = heuristic(unique, weights, costs, budget, density=True)
            upper, _, _ = lp_relaxation(unique, weights, costs, budget)
            picks, found, _, _ = solve_budget_branch_bound(unique, weights, costs, budget, start, upper)
            brute = max(gain(a, w, sel) for n in range(8)
                        for sel in itertools.combinations(range(7), n)
                        if sum(costs[list(sel)]) <= budget)
            self.assertAlmostEqual(found, brute)
            self.assertAlmostEqual(gain(a, w, picks), brute)
            self.assertGreaterEqual(upper + 1e-7, brute)
            if count_model:
                self.assertGreaterEqual(gain(unique, weights, start) + 1e-7, (1-1/math.e)*brute)

    def test_equal_cost_lp_can_be_fractional(self):
        edges = tuple(itertools.combinations(range(4), 2))
        a = np.array([[j in edge for j in range(4)] for edge in edges])
        w = np.ones(6)
        costs = np.ones(4, dtype=int)
        upper, fractional, _ = lp_relaxation(a, w, costs, 2)
        picks = heuristic(a, w, costs, 2, density=False)
        self.assertAlmostEqual(upper, 6)
        self.assertEqual(fractional, 4)
        self.assertAlmostEqual(solve_budget_branch_bound(a, w, costs, 2, picks, upper)[1], 5)

    def test_fractional_lp_is_strict_upper_bound(self):
        a = np.array([[1],[1]], dtype=bool)
        w = np.array([7., 3.])
        c = np.array([2])
        upper, fractional, _ = lp_relaxation(a, w, c, 1)
        self.assertAlmostEqual(upper, 5)
        self.assertEqual(fractional, 1)
        self.assertEqual(solve_budget_branch_bound(a, w, c, 1, (), upper)[1], 0)


if __name__ == "__main__":
    unittest.main()
