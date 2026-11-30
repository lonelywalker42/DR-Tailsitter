"""Endpoint constraints survive arbitrary free spline coordinates."""
import unittest
import numpy as np
from dr_tailsitter.reference.flat_spline import basis_matrix, endpoint_elimination, endpoint_values


class FlatSplineTests(unittest.TestCase):
    def test_endpoint_elimination(self):
        rng = np.random.default_rng(42)
        for direction in ("forward", "backward"):
            for intervals in (8, 12):
                with self.subTest(direction=direction, intervals=intervals):
                    v, gamma, null = endpoint_elimination(direction, interval_count=intervals)
                    start, end = endpoint_values(direction)
                    for i, particular in enumerate((v, gamma)):
                        coeff = particular + null @ rng.normal(size=null.shape[1])
                        for order in range(5):
                            matrix = basis_matrix([0., 1.], order, interval_count=intervals)
                            expected = np.array([start[i], end[i]]) if order == 0 else np.zeros(2)
                            # Scale the roundoff tolerance by the derivative row norm.
                            residual = matrix @ coeff - expected
                            scale = np.maximum(1., np.linalg.norm(matrix, axis=1) * np.linalg.norm(coeff))
                            np.testing.assert_allclose(residual / scale, 0., rtol=0., atol=1e-12)
