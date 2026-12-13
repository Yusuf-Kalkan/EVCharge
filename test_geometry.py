"""Regression test for shared geometry and inclusion at the radius boundary."""
import unittest

import numpy as np

from depth import within
from evcover.geometry import EARTH, coverage, xyz


class GeometryTest(unittest.TestCase):
    def test_sparse_and_dense_match_direct_chord(self):
        left = xyz([[36.6, 30.6], [36.8, 30.9], [37., 31.]])
        right = xyz([[36.6, 30.64], [36.8, 30.95], [36.99, 31.02]])
        for radius in (3, 5, 8):
            direct = np.linalg.norm(left[:, None] - right[None, :], axis=2)
            expected = 2*EARTH*np.arcsin(direct/2) <= radius
            np.testing.assert_array_equal(coverage(left, right, radius).toarray(), expected)
            np.testing.assert_array_equal(within(left, right, radius), expected)

    def test_exact_boundary_and_either_side(self):
        radius = 5.0
        deltas = np.degrees(np.array([radius - 1e-6, radius, radius + 1e-6])/EARTH)
        source = xyz([[0, 0]])
        targets = xyz([[0, x] for x in deltas])
        np.testing.assert_array_equal(within(source, targets, radius), [[True, True, False]])
