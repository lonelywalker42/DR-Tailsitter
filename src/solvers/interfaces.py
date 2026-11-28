# ============================================================================
# 中文注释： NLP 问题/结果契约：NLPProblem/NLPResult/ConstraintSpec。
# ============================================================================

"""Solver-agnostic NLP problem and result contracts for `src.solvers`.

The research algorithms (``planning/ocp.py`` and friends) express their
trajectory-optimization residual ``min f(x) s.t. c_eq(x)=0, c_ineq(x)<=0,
lo<=x<=hi`` once here.  Backends (scipy SLSQP, IPOPT, SNOPT, and the
self-contained internal SQP) translate this same contract to their native
calling convention, so the solver may be selected at run time through the
registry without changing the mathematical problem.

Sign/domain conventions (kept consistent with the paper-one codebase):

* equality constraints ``c_eq`` are enforced to ``0``;
* inequality constraints ``c_ineq`` and return scalars/arrays that must be
  *upper-bounded by zero* (``c_ineq(x) <= 0``);
* the objective and all constraint callbacks are plain Python callables over
  a 1-D float array ``x`` of length ``problem.n``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional, Tuple

import numpy as np


class SolverUnavailableError(RuntimeError):
    """Raised when a requested solver backend is not usable in this process.

    ``detail`` explains exactly what is missing and how to make the solver
    available (for example "install cyipopt from a wheel / provide the IPOPT
    library" or "SNOPT is a closed-source library with no free redistribution
    and must be provided by the user").
    """

    def __init__(self, method: str, detail: str) -> None:
        """保存后端名称和不可用原因，供调用方显示修复指引。"""
        self.method = method
        self.detail = detail
        super().__init__(f"solver {method!r} unavailable: {detail}")


@dataclass(frozen=True)
class ConstraintSpec:
    """One equality or inequality constraint group for the NLP."""

    kind: str  # 'eq' or 'ineq'
    fun: Callable[[np.ndarray], Any]  # returns scalar or 1-D array
    jac: Optional[Callable[[np.ndarray], np.ndarray]] = None
    size: Optional[int] = None  # number of scalar equations/inequalities (None=infer)

    def __post_init__(self) -> None:
        """Validate kind field."""
        if self.kind not in {"eq", "ineq"}:
            raise ValueError("ConstraintSpec.kind must be 'eq' or 'ineq'")
        if not callable(self.fun):
            raise TypeError("ConstraintSpec.fun must be callable")
        if self.jac is not None and not callable(self.jac):
            raise TypeError("ConstraintSpec.jac must be callable when supplied")

    def n_rows(self, x: np.ndarray) -> int:
        """Evaluate length of the residual at a probe point."""
        value = np.asarray(self.fun(x), dtype=float).reshape(-1)
        return int(value.size)


@dataclass(frozen=True)
class NLPProblem:
    """A complete nonlinear program to hand to any ``src.solvers`` backend.

    Fields are kept backend-neutral: callable objective/jacobian/constraints,
    a (lo, hi) bound list, an initial guess, and solver-agnostic metadata.
    """

    n: int
    objective: Callable[[np.ndarray], float]
    x0: np.ndarray
    bounds: Tuple[Tuple[float, float], ...] = ()  # length n; empty -> (-inf, inf)
    objective_jacobian: Optional[Callable[[np.ndarray], np.ndarray]] = None
    constraints: Tuple[ConstraintSpec, ...] = ()
    name: str = "nlp"
    options: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate dimensions and normalize arrays."""
        n = int(self.n)
        if n <= 0:
            raise ValueError("NLP dimension n must be positive")
        x0 = np.asarray(self.x0, dtype=float).reshape(-1)
        if x0.size != n:
            raise ValueError(f"x0 has size {x0.size} but problem.n is {n}")
        object.__setattr__(self, "x0", x0)
        bounds = tuple(self.bounds) or tuple((float("-inf"), float("inf")) for _ in range(n))
        if len(bounds) != n:
            raise ValueError(f"bounds must have length {n}")
        parsed: list[Tuple[float, float]] = []
        for lo, hi in bounds:
            lo = float(lo)
            hi = float(hi)
            if not np.isfinite(lo) and not np.isfinite(hi):
                lo, hi = -np.inf, np.inf
            parsed.append((lo, hi))
        object.__setattr__(self, "bounds", tuple(parsed))

    # -- convenience ---------------------------------------------------------
    def objective_value(self, x: np.ndarray) -> float:
        """Objective value."""
        return float(self.objective(np.asarray(x, dtype=float).reshape(-1)))

    def max_constraint_violation(self, x: np.ndarray) -> float:
        """Best-effort ``max(0, <=)`` infeasibility at ``x``.

        This is a diagnostic summary only; it never affects the solve.  If a
        constraint callback cannot be evaluated (for example a stub physics
        object in a contract test), ``nan`` is returned rather than raising or
        claiming feasibility.
        """
        x = np.asarray(x, dtype=float).reshape(-1)
        worst = 0.0
        for spec in self.constraints:
            try:
                value = np.asarray(spec.fun(x), dtype=float).reshape(-1)
            except Exception:
                return float("nan")
            if spec.kind == "eq":
                norm = float(np.max(np.abs(value))) if value.size else 0.0
            else:
                norm = float(np.max(np.maximum(value, 0.0))) if value.size else 0.0
            if not np.isfinite(norm):
                return float("nan")
            worst = max(worst, norm)
        return worst


@dataclass
class NLPResult:
    """Uniform result object returned by every ``src.solvers`` backend.

    Attribute surface mirrors ``scipy.optimize.OptimizeResult`` for the fields
    the existing ``solve_ocp`` downstream path consumed, plus solver-neutral
    convergence diagnostics.
    """

    x: np.ndarray
    fun: float
    success: bool
    status: int
    message: str
    nit: int
    nfev: Optional[int] = None
    njev: Optional[int] = None
    method: str = "slsqp"
    max_constraint_violation: float = 0.0
    iteration_history: list[dict[str, Any]] = field(default_factory=list)
    raw: Any = None
    extra: dict[str, Any] = field(default_factory=dict)

    def __getattr__(self, item: str) -> Any:
        """Allow attribute access into ``extra`` for compatibility."""
        if item == "extra":
            raise AttributeError(item)
        extra = object.__getattribute__(self, "extra")
        if isinstance(extra, dict) and item in extra:
            return extra[item]
        raise AttributeError(item)

    def to_dict(self) -> dict[str, Any]:
        """Dict."""
        return {
            "method": self.method,
            "x": np.asarray(self.x, dtype=float).reshape(-1).tolist(),
            "fun": float(self.fun),
            "success": bool(self.success),
            "status": int(self.status),
            "message": str(self.message),
            "nit": int(self.nit),
            "nfev": None if self.nfev is None else int(self.nfev),
            "njev": None if self.njev is None else int(self.njev),
            "max_constraint_violation": float(self.max_constraint_violation),
            "iterations": [dict(entry) for entry in self.iteration_history],
            "extra": dict(self.extra),
        }
