"""Independent forward/inverse and branch-local differentiation checks."""
import unittest
import numpy as np
from dr_tailsitter.aircraft.physics import PhysicsAdapter, PhysicsConfig
from dr_tailsitter.aircraft.inverse import reconstruct, alpha_roots
from dr_tailsitter.aircraft.implicit import FIELDS
from dr_tailsitter.aircraft.dynamics import planning_rhs, execution_rhs
from dr_tailsitter.ocp.derivatives import physical_rows


def query(p, x, anchor=None):
    return p.reference(x[0], x[1], x[2:4], x[4:6], x[6:8], x[8:10],
                       branch_anchor=anchor)


def outputs(q):
    return np.array([getattr(q.result, name) for name in FIELDS])


class InverseConsistencyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = PhysicsAdapter.from_project_root(config=PhysicsConfig(implicit_kernel_enabled=True))
        cls.x = np.array([18., .02, .01, .8, .02, -.015, .004, .003, .0005, -.0004])

    def checked_query(self, x, anchor=None):
        q = query(self.p, x, anchor)
        self.assertTrue(q.model_valid, q.to_dict())
        self.assertTrue(np.isfinite(outputs(q)).all(), q.to_dict())
        return q

    def test_inverse_forward_back_substitution(self):
        p = self.p
        for x in (np.array([18., 0., 0., 1., 0., 0., 0., 0., 0., 0.]), self.x):
            with self.subTest(x=x.tolist()):
                q = self.checked_query(x)
                a = q.result
                roots = alpha_roots(x[:2], x[2:4], p.params, p.aero)
                self.assertTrue(any(abs(root.alpha_rad - a.alpha_rad) < 1e-7 for root in roots))
                self.assertLess(a.root_residual_N, 1e-6)
                expected = np.array([p.params.g*x[2], p.params.g*x[3]/x[0], a.q_radps, a.qdot_radps2])
                actual = planning_rhs(np.r_[x[:2], a.theta_rad, a.q_radps],
                                      np.array([a.thrust_N, a.tau_Nm]), p.params, p.aero)
                np.testing.assert_allclose(actual, expected, atol=1e-7, rtol=1e-7)
                self.assertTrue(q.feasible, q.to_dict())
                state = np.r_[x[:2], a.theta_rad, a.q_radps, a.thrust_N, a.delta_e_rad]
                command = np.array([a.thrust_command_N, a.delta_command_rad])
                np.testing.assert_allclose(execution_rhs(state, command, None, p.params, p.aero),
                                           np.r_[expected, a.thrust_dot_Nps, a.delta_edot_radps],
                                           atol=1e-7, rtol=1e-7)

    def test_jet_and_implicit_kernel_agree(self):
        p, x = self.p, self.x
        q = self.checked_query(x)
        explicit = reconstruct(x[:2], x[2:4], x[4:6], x[6:8], x[8:10],
                               q.result.anchor(), p.params, p.aero, constraints=p.inverse_constraints)
        self.assertTrue(explicit.model_valid, explicit.reason)
        np.testing.assert_allclose([getattr(explicit, name) for name in FIELDS], outputs(q),
                                   rtol=2e-7, atol=2e-8)

    def finite_differences(self, transform):
        x = self.x.copy()
        q = self.checked_query(x)
        anchor = q.result.anchor()
        cols = []
        # A central stencil on one regular root, away from elevator table kinks.
        for i in range(x.size):
            d = np.zeros_like(x)
            d[i] = 2e-5 * max(1., abs(x[i]))
            plus, minus = self.checked_query(x+d, anchor), self.checked_query(x-d, anchor)
            for candidate in (plus, minus):
                self.assertEqual(candidate.result.branch_id, anchor.branch_id)
                self.assertLess(abs(candidate.result.alpha_rad - anchor.alpha_rad), .01)
                self.assertEqual(np.searchsorted(self.p.aero.elevator_rad, candidate.result.delta_e_rad),
                                 np.searchsorted(self.p.aero.elevator_rad, q.result.delta_e_rad))
            cols.append((transform(x+d, plus) - transform(x-d, minus))/(2*d[i]))
        return q, np.column_stack(cols)

    def test_implicit_jacobian_against_branch_local_differences(self):
        q, fd = self.finite_differences(lambda x, q: outputs(q))
        analytic = self.p.implicit_kernel().jacobian(q, self.x)
        self.assertEqual(analytic.shape, (len(FIELDS), 10))
        np.testing.assert_allclose(analytic, fd, rtol=2e-4, atol=2e-5)

    def test_constraint_jacobian_against_branch_local_differences(self):
        q, fd = self.finite_differences(lambda x, q: physical_rows(self.p, x, q)[0])
        margins, analytic = physical_rows(self.p, self.x, q)
        self.assertEqual(analytic.shape, (len(self.p.constraint_names())+2, 10))
        self.assertTrue(np.isfinite(margins).all())
        np.testing.assert_allclose(analytic, fd, rtol=2e-4, atol=2e-5)

    def test_invalid_query_is_not_feasible(self):
        for v in (0., float("nan")):
            x = self.x.copy()
            x[0] = v
            q = query(self.p, x)
            self.assertFalse(q.feasible)
            self.assertFalse(q.model_valid)
