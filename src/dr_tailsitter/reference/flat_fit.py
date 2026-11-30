"""Least-squares fit of a flat-spline decision to sampled V(t), gamma(t) (initial guesses only).

The spline keeps the exact endpoint elimination of reference.flat_spline (values and the 1st..4th
derivatives of V and gamma fixed at both ends), so only the free coefficients are fitted. The fit
is an INITIAL GUESS for a flat NLP; it is never reported as a flat optimum or as a smoothed
collocation result. The fit residuals are returned so that a re-fit error is not mistaken for a
refinement effect.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from dr_tailsitter.reference.flat_spline import (GAMMA_FREE_SCALE, TIME_DECISION_SCALE, VELOCITY_FREE_SCALE, basis_matrix,
                                   decision_count, endpoint_elimination)


def fit_flat_decision(normalized_times, V, gamma, duration_s: float, direction: str, intervals: int, *,
                      regularization: float = 0.0, gamma_weight: float = 1.0) -> tuple[np.ndarray, dict[str, Any]]:
    """Decision q (interval count `intervals`) whose V and gamma best fit the samples in least squares.

    gamma_weight scales the gamma residual (rad) relative to V (m/s); regularization adds a ridge on the free
    coordinates (decision units). Returns (q, fit report with max/RMS residuals in m/s and deg).
    """
    s = np.asarray(normalized_times, float)
    v, g = np.asarray(V, float), np.asarray(gamma, float)
    M = int(intervals)
    decision_count(M)
    vp, gp, null = endpoint_elimination(direction, interval_count=M)
    B = basis_matrix(np.clip(s, 0.0, 1.0), 0, interval_count=M)
    A = B@null
    nf = null.shape[1]

    def solve(rhs, scale, weight):
        lhs = A*scale*weight
        b = (rhs)*weight
        if regularization > 0:
            lhs = np.vstack([lhs, np.sqrt(regularization)*np.eye(nf)])
            b = np.r_[b, np.zeros(nf)]
        return np.linalg.lstsq(lhs, b, rcond=None)[0]

    av = solve(v-B@vp, VELOCITY_FREE_SCALE, 1.0)
    ag = solve(g-B@gp, GAMMA_FREE_SCALE, float(gamma_weight))
    q = np.r_[av, ag, float(duration_s)/TIME_DECISION_SCALE, 0.0]
    fv = B@(vp+null@(av*VELOCITY_FREE_SCALE))
    fg = B@(gp+null@(ag*GAMMA_FREE_SCALE))
    report = dict(intervals=M, samples=int(s.size), regularization=float(regularization),
                  V_max_abs_mps=float(np.max(np.abs(fv-v))), V_rms_mps=float(np.sqrt(np.mean((fv-v)**2))),
                  gamma_max_abs_deg=float(np.degrees(np.max(np.abs(fg-g)))),
                  gamma_rms_deg=float(np.degrees(np.sqrt(np.mean((fg-g)**2)))))
    return q, report


__all__ = ['fit_flat_decision']
