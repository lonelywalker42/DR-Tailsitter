"""Solver entry point for the reference OCP: SciPy SLSQP behind the NLPProblem contract.

The sequential reference OCP (ocp.solve) solves its NLP through solve_nlp. The
lifted transcription (ocp.lifted) calls CasADi's bundled IPOPT directly
and does not use this registry. Other backends (internal SQP, COBYQA,
trust-constr, cyipopt, SNOPT) were removed on 2026-10-28; no pipeline used them
(tag archive/pre-restructure-20261028).
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from dr_tailsitter.solvers import scipy_slsqp
from dr_tailsitter.solvers.interfaces import NLPProblem, NLPResult

SUPPORTED = ("SLSQP",)


def canonical_method(method: str | None) -> str:
    """Normalize a solver name; empty means SLSQP."""
    if method is None or str(method).strip() == "":
        return "SLSQP"
    return str(method).strip().upper()


def solve_nlp(
    problem: NLPProblem,
    *,
    method: str | None = None,
    callback: Callable[[np.ndarray], None] | None = None,
) -> NLPResult:
    """Solve with the requested backend; only SLSQP is supported."""
    canonical = canonical_method(method)
    if canonical not in SUPPORTED:
        raise ValueError(f"unsupported solver {method!r}; supported: {', '.join(SUPPORTED)}")
    return scipy_slsqp.solve(problem, callback=callback)
