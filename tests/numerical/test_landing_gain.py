"""A small independent Riccati regression for the shared calculation."""
import unittest
import numpy as np
from scipy.linalg import solve_discrete_are
from dr_tailsitter.execution.landing import pointwise_gain


class LandingGainTests(unittest.TestCase):
    def test_riccati_feedback(self):
        a = np.array([[1.0, 0.1], [0.0, 1.0]])
        b = np.array([[0.005], [0.1]])
        q, r = np.eye(2), np.array([[0.4]])
        p = solve_discrete_are(a, b, q, r)
        gain = pointwise_gain(a, b, q, r)
        np.testing.assert_allclose((r + b.T @ p @ b) @ gain, b.T @ p @ a, rtol=1e-12, atol=1e-12)
        self.assertLess(np.max(np.abs(np.linalg.eigvals(a - b @ gain))), 1.0)
