# ============================================================================
# 中文注释： SLSQP 后端（默认；经 _scipy_minimize 接缝可注入）。
# ============================================================================

"""SLSQP backend: ``scipy.optimize.minimize(method='SLSQP')``.

This is the paper-one default local NLP solver and the regression reference:
the backend reproduces exactly the call shape the historical ``solve_ocp``
used (objective, jac when analytic, bounds, one equality and one inequality
constraint group, callback, SLSQP options) so switching the primary solve
through the registry keeps SLSQP behavior byte-for-byte.
"""

from __future__ import annotations

from contextlib import nullcontext
import time
from typing import Any, Callable

import numpy as np

from dr_tailsitter.solvers.interfaces import ConstraintSpec, NLPProblem, NLPResult


def _scipy_list(constraints: tuple) -> list[dict]:
    """将统一的 NLP 约束转换为 SciPy SLSQP 约定的字典列表。"""
    result: list[dict] = []
    for spec in constraints:
        assert isinstance(spec, ConstraintSpec)
        if spec.kind == "eq":
            body: dict[str, Any] = {
                "type": "eq", "fun": spec.fun,
            }
        else:
            # 项目接口采用 c(x) <= 0，而 SciPy 旧式 ineq 要求 fun(x) >= 0。
            # 同步反转雅可比，保证函数值与一阶导数的方向一致。
            body = {
                "type": "ineq", "fun": lambda x, fun=spec.fun: -np.asarray(fun(x), dtype=float),
            }
        if spec.jac is not None:
            body["jac"] = spec.jac if spec.kind == "eq" else (
                lambda x, jac=spec.jac: -np.asarray(jac(x), dtype=float)
            )
        result.append(body)
    return result


def _common_options(problem: NLPProblem) -> dict:
    """从问题配置提取 SLSQP 选项，并填入稳定的默认值。"""
    opts = dict(problem.options)
    maxiter = int(opts.pop("maxiter", 1000))
    ftol = float(opts.pop("ftol", 1e-9))
    disp = bool(opts.pop("disp", False))
    return {"maxiter": maxiter, "ftol": ftol, "disp": disp}


def solve(problem: NLPProblem, *, callback: Callable[[np.ndarray], None] | None = None) -> NLPResult:
    """调用 SciPy SLSQP 求解，并将返回值规范化为 ``NLPResult``。

    The scipy minimize callable is resolved through ``problem.options`` when a
    ``"_scipy_minimize"`` override is supplied (the research OCP injects its
    patchable ``load_minimize`` seam here); otherwise scipy's own
    ``minimize`` is used.  This keeps the solver-agnostic call path while
    allowing a scipy-compatible solver to be substituted.
    """
    override = problem.options.get("_scipy_minimize")
    if override is not None:
        minimize = override
    else:
        from scipy.optimize import minimize

    t0 = time.perf_counter()

    with nullcontext():
        optimizer = minimize(
            problem.objective,
            np.asarray(problem.x0, dtype=float).reshape(-1),
            method="SLSQP",
            jac=problem.objective_jacobian if problem.objective_jacobian is not None else None,
            bounds=problem.bounds,
            constraints=_scipy_list(problem.constraints),
            callback=callback,
            options=_common_options(problem),
        )
    wall_s = time.perf_counter() - t0
    x = np.asarray(optimizer.x, dtype=float).reshape(-1)
    return NLPResult(
        x=x,
        fun=float(optimizer.fun) if np.isfinite(optimizer.fun) else float("nan"),
        success=bool(optimizer.success),
        status=int(optimizer.status),
        message=str(optimizer.message),
        nit=int(getattr(optimizer, "nit", 0)),
        nfev=None if getattr(optimizer, "nfev", None) is None else int(optimizer.nfev),
        njev=None if getattr(optimizer, "njev", None) is None else int(optimizer.njev),
        method="SLSQP",
        max_constraint_violation=problem.max_constraint_violation(x),
        raw=optimizer,
        extra={
            "solver_wall_s": wall_s,
            "solver_method": "SLSQP",
            # normalized scalar availability so downstream code reads uniformly:
            **{k: getattr(optimizer, k) for k in ("fun",) },
        },
    )


def available() -> bool:
    """检查当前 Python 环境是否能导入 SciPy SLSQP。"""
    try:
        from scipy.optimize import minimize  # noqa: F401
        return True
    except Exception:
        return False
