"""Solve loop for the sequential transcription: feasibility recovery, SLSQP, exchange rounds, audit.

Split from planning/ocp.py on 2026-10-28 without changing any computation.
"""
from __future__ import annotations

import math
from contextlib import nullcontext
from typing import Any, Iterable, Mapping

import numpy as np

from dr_tailsitter.capability.demand import DemandTemplate
from dr_tailsitter.reference.flat_spline import decision_count as flat_spline_decision_count
from dr_tailsitter.aircraft.physics import PhysicsAdapter
from dr_tailsitter.reference.objectives import OBJECTIVE_UNITS
from dr_tailsitter.reference.path import ReferencePath
from dr_tailsitter.ocp.separation import SeparationResult
from dr_tailsitter.utils.telemetry import OCPCancelled, OCPTelemetry, OCPTimeBudgetExceeded
from dr_tailsitter.solvers.interfaces import ConstraintSpec, NLPProblem
from dr_tailsitter.solvers.registry import canonical_method, solve_nlp


from dr_tailsitter.ocp.audit import audit_candidate
from dr_tailsitter.ocp.config import OCPConfig, OCPResult
from dr_tailsitter.ocp.transcription import DirectTranscription, FixedCoordinateMap, ReducedNLP, initial_decision, load_minimize, physics_cache_stats


def _solver_timing_fields(
    problem: DirectTranscription,
    parameterization: str,
    callback_wall_s: float | None,
    solver_wall_s: float,
) -> dict[str, Any]:
    """Solver timing fields."""
    if parameterization != "flat_spline":
        return {
            "solver_non_callback_wall_s": None if callback_wall_s is None else max(0.0, solver_wall_s - callback_wall_s),
            "jacobian_extra_wall_s": None,
            "jacobian_extra_scope": "not_isolated_from_SLSQP_solver_remainder",
        }
    extra = float(getattr(problem, "_inequality_jacobian_exclusive_wall_total_s", 0.0))
    return {
        "solver_non_callback_wall_s": None if callback_wall_s is None else max(0.0, solver_wall_s - callback_wall_s - extra),
        "jacobian_extra_wall_s": extra,
        "jacobian_extra_scope": "cumulative controlled-difference assembly excluding measured inequality callback calls",
        "inequality_jacobian_call_count": int(getattr(problem, "_inequality_jacobian_call_count", 0)),
        "last_inequality_jacobian_timing": dict(getattr(problem, "_last_inequality_jacobian_timing", {})),
        "last_inequality_jacobian_columns": list(getattr(problem, "_last_inequality_jacobian_report", [])),
    }


def _interrupted_result(
    cfg: OCPConfig,
    status: str,
    error: BaseException,
    telemetry: OCPTelemetry | None,
    history: list[dict[str, Any]],
    decision: np.ndarray | None = None,
    *,
    solver_reports: list[dict[str, Any]] | None = None,
    physics: PhysicsAdapter | None = None,
    reference: ReferencePath | None = None,
    audit: Mapping[str, Any] | None = None,
    separation: SeparationResult | None = None,
    primary_objective: float | None = None,
    finalize_telemetry: bool = True,
) -> OCPResult:
    """Interrupted result."""
    details: dict[str, Any] = {
        "exception_type": type(error).__name__,
        "exception_message": str(error),
        "solver_reports": list(solver_reports or []),
    }
    if telemetry is not None and finalize_telemetry:
        details["telemetry"] = telemetry.finish(
            status,
            details={"exception_type": type(error).__name__},
            cache_stats={} if physics is None else physics_cache_stats(physics),
        )
    return OCPResult(
        cfg.direction, cfg.mode, status, primary_objective, str(error), False, None, reference,
        exchange_history=history,
        separation=separation,
        audit=dict(audit or {}),
        diagnostics=details,
        decision_vector=None if decision is None else np.asarray(decision, dtype=float).copy(),
    )


def recover_feasible_seed(
    problem: DirectTranscription,
    initial_q: np.ndarray,
    config: OCPConfig,
    telemetry: OCPTelemetry | None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Minimize one common violation slack before optimizing the primary cost.

    Every original equality, physical, task and reserve row stays in the
    problem.  The slack is temporary and is never part of the returned
    reference or its acceptance test.
    """

    from time import perf_counter

    started = perf_counter()
    coordinates = FixedCoordinateMap(config, len(np.asarray(initial_q).reshape(-1)))
    reduced_problem = ReducedNLP(problem, coordinates)
    q_start = coordinates.canonicalize(initial_q)
    x_start = coordinates.reduce(q_start)
    initial_equality = reduced_problem.equality(x_start)
    initial_inequality = reduced_problem.inequality(x_start)
    initial_eq = float(np.max(np.abs(initial_equality))) if initial_equality.size else 0.0
    initial_violation = max(0.0, -float(np.min(initial_inequality))) if initial_inequality.size else 0.0
    bounds_violation = max((
        max(
            0.0,
            0.0 if lower is None else float(lower) - float(value),
            0.0 if upper is None else float(value) - float(upper),
        )
        for value, (lower, upper) in zip(x_start, reduced_problem.bounds())
    ), default=0.0)
    # This only bypasses the auxiliary slack problem. The subsequent primary
    # NLP still receives every original equality, inequality and box bound,
    # and the independent candidate audit retains its own acceptance gate.
    recovery_skip_tolerance = max(1e-10, min(float(config.feasibility_tolerance), 1e-6))
    if (
        np.all(np.isfinite(q_start))
        and np.all(np.isfinite(initial_equality))
        and np.all(np.isfinite(initial_inequality))
        and max(initial_eq, initial_violation, bounds_violation) <= recovery_skip_tolerance
    ):
        strictly_feasible = max(initial_eq, initial_violation, bounds_violation) <= 1e-10
        return q_start, {
            "stage": "feasibility_recovery", "solver_method": (
                "skipped_feasible_seed" if strictly_feasible else "skipped_within_feasibility_tolerance"
            ),
            "success": True, "status": 0, "message": (
                "initial seed satisfies the original constraints and bounds"
                if strictly_feasible else
                "auxiliary recovery skipped; primary solver retains all original constraints"
            ),
            "nit": 0, "nfev": 0, "njev": 0,
            "solver_wall_s": max(0.0, perf_counter() - started),
            "initial_common_slack": initial_violation, "returned_common_slack": 0.0,
            "initial_equality_max_abs": initial_eq, "final_equality_max_abs": initial_eq,
            "initial_inequality_max_violation": initial_violation,
            "final_inequality_max_violation": initial_violation,
            "initial_bound_max_violation": bounds_violation,
            "recovery_skip_tolerance": recovery_skip_tolerance,
            "original_constraints_exactly_feasible": strictly_feasible,
            "solver_decision_dimension": int(x_start.size),
            "fixed_coordinate_indices": sorted(coordinates.fixed),
            "improved_feasibility_merit": False,
            "temporary_slack_discarded": True,
        }
    initial_slack = initial_violation + max(1e-6, 0.1 * initial_violation)
    augmented_start = np.r_[x_start, initial_slack]

    def reduced_decision(values: np.ndarray) -> np.ndarray:
        """Map a reduced decision vector to full NLP coordinates."""
        return np.asarray(values[:-1], dtype=float)

    eq_constraint: dict[str, Any] = {
        "type": "eq", "fun": lambda values: reduced_problem.equality(reduced_decision(values)),
    }
    ineq_constraint: dict[str, Any] = {
        "type": "ineq", "fun": lambda values: reduced_problem.inequality(reduced_decision(values)) + float(values[-1]),
    }
    if config.parameterization == "flat_spline":
        eq_constraint["jac"] = lambda values: np.column_stack((
            reduced_problem.equality_jacobian(reduced_decision(values)),
            np.zeros(len(reduced_problem.equality(reduced_decision(values))), dtype=float),
        ))
        ineq_constraint["jac"] = lambda values: np.column_stack((
            reduced_problem.inequality_jacobian(reduced_decision(values)),
            np.ones(len(reduced_problem.inequality(reduced_decision(values))), dtype=float),
        ))
    recovery = load_minimize()(
        lambda values: float(values[-1]),
        augmented_start,
        method="SLSQP",
        jac=lambda values: np.r_[np.zeros(len(values) - 1, dtype=float), 1.0],
        bounds=[*reduced_problem.bounds(), (0.0, None)],
        # A free terminal height with free time leaves no equality row.
        constraints=(eq_constraint, ineq_constraint) if initial_equality.size else (ineq_constraint,),
        callback=None if telemetry is None else lambda _values: telemetry.check_budget(),
        options={
            "maxiter": int(config.feasibility_max_iter),
            "ftol": float(config.feasibility_ftol), "disp": False,
        },
    )
    candidate = np.asarray(recovery.x, dtype=float).reshape(-1)
    if candidate.size != x_start.size + 1 or not np.all(np.isfinite(candidate)):
        candidate = augmented_start
    recovered_q = coordinates.expand(candidate[:-1])
    final_equality = reduced_problem.equality(candidate[:-1])
    final_inequality = reduced_problem.inequality(candidate[:-1])
    final_eq = float(np.max(np.abs(final_equality))) if final_equality.size else 0.0
    final_violation = max(0.0, -float(np.min(final_inequality))) if final_inequality.size else 0.0
    initial_merit = initial_eq + initial_violation
    final_merit = final_eq + final_violation
    accepted = bool(final_merit < initial_merit - 1e-12 or (final_merit <= 1e-12 and initial_merit <= 1e-12))
    report = {
        "stage": "feasibility_recovery", "solver_method": "SLSQP_epigraph_slack",
        "success": bool(recovery.success), "status": int(getattr(recovery, "status", -1)),
        "message": str(recovery.message), "nit": int(getattr(recovery, "nit", 0)),
        "nfev": int(getattr(recovery, "nfev", 0)), "njev": int(getattr(recovery, "njev", 0)),
        "solver_wall_s": max(0.0, perf_counter() - started),
        "initial_common_slack": float(initial_slack),
        "returned_common_slack": float(candidate[-1]),
        "initial_equality_max_abs": initial_eq, "final_equality_max_abs": final_eq,
        "initial_inequality_max_violation": initial_violation,
        "final_inequality_max_violation": final_violation,
        "initial_bound_max_violation": bounds_violation,
        "solver_decision_dimension": int(x_start.size + 1),
        "fixed_coordinate_indices": sorted(coordinates.fixed),
        "improved_feasibility_merit": accepted,
        "temporary_slack_discarded": True,
    }
    return (recovered_q if accepted else q_start), report


def solve_ocp(
    physics: PhysicsAdapter,
    demand: DemandTemplate,
    *,
    config: OCPConfig | None = None,
    initial_q: np.ndarray | None = None,
    initial_path_times: Iterable[float] = (),
    initial_exchange_witnesses: Iterable[tuple[float, np.ndarray]] = (),
    telemetry: OCPTelemetry | None = None,
    finalize_telemetry: bool = True,
) -> OCPResult:
    """以直接转录构造 NLP 并求解单向过渡轨迹，按需加入同一时刻储备见证约束。

    平坦输出样条系数与自由终端时间组成有限维决策变量；动力学由微分平坦逆映射消去，
    物理约束经网格/交换见证离散化，并在求解后执行连续参考重建和稠密审计。
    """

    cfg = config or OCPConfig()
    if cfg.direction not in {"forward", "backward"}:
        raise ValueError("direction must be forward or backward")
    known_witnesses: list[tuple[float, np.ndarray]] = []
    known_path_times: list[float] = sorted({float(sigma) for sigma in initial_path_times})
    if any(not math.isfinite(sigma) or sigma < 0.0 or sigma > 1.0 for sigma in known_path_times):
        raise ValueError("initial path witness times must lie in [0, 1]")
    for sigma_raw, point_raw in initial_exchange_witnesses:
        sigma = float(sigma_raw)
        point = np.asarray(point_raw, dtype=float).reshape(2)
        if not math.isfinite(sigma) or sigma < 0.0 or sigma > 1.0:
            raise ValueError("initial exchange witness times must lie in [0, 1]")
        if not np.all(np.isfinite(point)) or not demand.contains(point):
            raise ValueError("initial exchange witness points must lie in the demand set")
        if not any(abs(sigma - old_sigma) <= 1e-10 and np.linalg.norm(point - old_point) <= 1e-10
                   for old_sigma, old_point in known_witnesses):
            known_witnesses.append((sigma, point))
    if known_witnesses and cfg.mode not in {"PR", "R-ball", "R-demand"}:
        raise ValueError("initial exchange witnesses require a demand reserve mode")
    # R-demand's fixed cuts are attached at every node by
    # _witness_inequality; known_witnesses holds only same-time cuts.
    q0 = initial_decision(physics, cfg) if initial_q is None else np.asarray(initial_q, dtype=float).reshape(-1)
    expected_dimension = flat_spline_decision_count(cfg.spline_intervals) if cfg.parameterization == "flat_spline" else 12 * int(cfg.mesh_points) + 2
    if q0.size != expected_dimension:
        raise ValueError("initial_q has an incompatible decision dimension")
    coordinates = FixedCoordinateMap(cfg, expected_dimension)
    q0 = coordinates.canonicalize(q0)
    history: list[dict[str, Any]] = []
    solver_reports: list[dict[str, Any]] = []
    latest_reference: ReferencePath | None = None
    latest_sep: SeparationResult | None = None
    latest_audit: dict[str, Any] = {}
    latest_solver: Any = None
    if telemetry is not None:
        try:
            telemetry.set_context(stage="setup", mesh_points=cfg.mesh_points, exchange_round=0)
            telemetry.accepted_iteration(0, q0, cache_stats=physics_cache_stats(physics))
        except OCPTimeBudgetExceeded as error:
            return _interrupted_result(cfg, "time_budget_exceeded", error, telemetry, history, q0, solver_reports=solver_reports, physics=physics, finalize_telemetry=finalize_telemetry)
        except OCPCancelled as error:
            return _interrupted_result(cfg, "cancelled", error, telemetry, history, q0, solver_reports=solver_reports, physics=physics, finalize_telemetry=finalize_telemetry)
    iteration_offset = 0 if telemetry is None else telemetry.iteration
    exchange_limit = max(1, int(cfg.max_exchange_rounds))
    for exchange_round in range(exchange_limit):
        if telemetry is not None:
            telemetry.set_context(stage="solver", mesh_points=cfg.mesh_points, exchange_round=exchange_round)
        problem = DirectTranscription(
            physics, demand, cfg, extra_witnesses=known_witnesses,
            extra_path_times=known_path_times,
            telemetry=telemetry, exchange_round=exchange_round,
        )
        reduced_problem = ReducedNLP(problem, coordinates)
        if cfg.feasibility_recovery:
            if telemetry is not None:
                telemetry.set_context(stage="feasibility_recovery", mesh_points=cfg.mesh_points, exchange_round=exchange_round)
            try:
                q0, recovery_report = recover_feasible_seed(problem, q0, cfg, telemetry)
                recovery_report["exchange_round"] = int(exchange_round)
                solver_reports.append(recovery_report)
                if telemetry is not None:
                    telemetry.check_budget()
            except OCPTimeBudgetExceeded as error:
                return _interrupted_result(cfg, "time_budget_exceeded", error, telemetry, history, q0, solver_reports=solver_reports, physics=physics, finalize_telemetry=finalize_telemetry)
            except OCPCancelled as error:
                return _interrupted_result(cfg, "cancelled", error, telemetry, history, q0, solver_reports=solver_reports, physics=physics, finalize_telemetry=finalize_telemetry)
            except Exception as error:
                solver_reports.append({"stage": "feasibility_recovery", "exchange_round": int(exchange_round), "success": False, "message": f"{type(error).__name__}: {error}"})
        if telemetry is not None:
            telemetry.set_context(stage="solver", mesh_points=cfg.mesh_points, exchange_round=exchange_round)
        solver_started = __import__("time").perf_counter()
        callback_wall_before = 0.0 if telemetry is None else telemetry.solver_callback_wall_total_s
        round_iterations = 0

        def iteration_callback(q_iteration: np.ndarray) -> None:
            """Solver iteration callback recording telemetry."""
            nonlocal round_iterations
            if telemetry is None:
                return
            telemetry.check_budget()
            round_iterations += 1
            full_iteration = coordinates.expand(q_iteration)
            metrics = problem.metrics_at(full_iteration)
            telemetry.accepted_iteration(
                iteration_offset + round_iterations,
                full_iteration,
                primary_objective=metrics.get("objective"),
                metrics=metrics,
                cache_stats=problem.cache_stats(),
            )

        try:
            if telemetry is not None:
                telemetry.check_budget()
            solver_scope = nullcontext() if telemetry is None else telemetry.measure(
                "solver_primary_inclusive", cache_stats_provider=problem.cache_stats,
                persist_start=True,
            )
            is_flat = cfg.parameterization == "flat_spline"
            reduced_bounds = [
                (float("-inf") if lo is None else float(lo), float("inf") if hi is None else float(hi))
                for lo, hi in reduced_problem.bounds()
            ]
            solver_options: dict[str, Any] = {
                "maxiter": int(cfg.max_iter), "ftol": float(cfg.ftol), "disp": False,
            }
            if canonical_method(cfg.solver) == "SLSQP":
                # Patchable SLSQP seam: the OCP resolves its scipy minimize
                # callable here, so a scipy-compatible primary solver can be
                # substituted (performance-contract tests inject a stub via
                # ocp.load_minimize) while the solver-agnostic path is kept.
                solver_options["_scipy_minimize"] = load_minimize()

            def nlp_inequality(values: np.ndarray) -> np.ndarray:
                """将 OCP 正可行裕度转换为 NLP 的非正违反残差。"""
                return -np.asarray(reduced_problem.inequality(values), dtype=float)

            def nlp_inequality_jacobian(values: np.ndarray) -> np.ndarray:
                """与不等式残差同步反号，遵守 NLP 的 c(x)<=0 合约。"""
                return -np.asarray(reduced_problem.inequality_jacobian(values), dtype=float)

            nlp_problem = NLPProblem(
                n=int(coordinates.free_indices.size),
                objective=reduced_problem.objective,
                x0=coordinates.reduce(q0),
                bounds=tuple(reduced_bounds),
                objective_jacobian=reduced_problem.objective_jacobian if is_flat else None,
                constraints=tuple(
                    spec for spec in (
                        ConstraintSpec("eq", reduced_problem.equality,
                                       jac=reduced_problem.equality_jacobian if is_flat else None),
                        ConstraintSpec("ineq", nlp_inequality,
                                       jac=nlp_inequality_jacobian if is_flat else None),
                    )
                    # A flat spline with free terminal height and free time has no equality row.
                    if spec.kind != "eq" or not (
                        is_flat and not cfg.enforce_terminal_height and cfg.fixed_transition_time_s is None
                    )
                ),
                options=solver_options,
                name=f"tailsitter-ocp-{cfg.direction}-{cfg.mode}-{cfg.parameterization}",
            )
            with solver_scope:
                solver = solve_nlp(nlp_problem, method=cfg.solver, callback=iteration_callback)
            if telemetry is not None:
                telemetry.check_budget()
        except OCPTimeBudgetExceeded as error:
            return _interrupted_result(cfg, "time_budget_exceeded", error, telemetry, history, telemetry.last_decision if telemetry else q0, solver_reports=solver_reports, physics=physics, finalize_telemetry=finalize_telemetry)
        except OCPCancelled as error:
            return _interrupted_result(cfg, "cancelled", error, telemetry, history, telemetry.last_decision if telemetry else q0, solver_reports=solver_reports, physics=physics, finalize_telemetry=finalize_telemetry)
        except Exception as error:
            return _interrupted_result(cfg, "numerical_failure", error, telemetry, history, telemetry.last_decision if telemetry else q0, solver_reports=solver_reports, physics=physics, finalize_telemetry=finalize_telemetry)
        latest_solver = solver
        solver_x = np.asarray(solver.x, dtype=float).reshape(-1)
        q_solution = coordinates.expand(solver_x) if solver_x.size == coordinates.free_indices.size and np.all(np.isfinite(solver_x)) else q0.copy()
        nit = int(getattr(solver, "nit", 0))
        solver_wall_s = max(0.0, __import__("time").perf_counter() - solver_started)
        callback_wall_s = None if telemetry is None else max(
            0.0, telemetry.solver_callback_wall_total_s - callback_wall_before,
        )
        solver_reports.append({
            "stage": "primary",
            "exchange_round": int(exchange_round),
            "method": str(cfg.solver),
            "status": int(getattr(solver, "status", 0)),
            "success": bool(solver.success),
            "message": str(solver.message),
            "nit": nit,
            "nfev": None if getattr(solver, "nfev", None) is None else int(solver.nfev),
            "njev": None if getattr(solver, "njev", None) is None else int(solver.njev),
            "solver_decision_dimension": int(coordinates.free_indices.size),
            "fixed_coordinate_indices": sorted(coordinates.fixed),
            "solver_wall_s": solver_wall_s,
            "solver_callback_wall_s": callback_wall_s,
            **_solver_timing_fields(problem, cfg.parameterization, callback_wall_s, solver_wall_s),
            "cache_stats": problem.cache_stats(),
        })
        iteration_offset += max(nit, 0)
        if telemetry is not None:
            try:
                telemetry.accepted_iteration(
                    iteration_offset,
                    q_solution,
                    primary_objective=float(solver.fun) / cfg.primary_solver_factor if np.isfinite(solver.fun) else None,
                    metrics=problem.metrics_at(q_solution),
                    cache_stats=problem.cache_stats(),
                )
                telemetry.check_budget()
            except OCPTimeBudgetExceeded as error:
                return _interrupted_result(cfg, "time_budget_exceeded", error, telemetry, history, q_solution, solver_reports=solver_reports, physics=physics, finalize_telemetry=finalize_telemetry)
            except OCPCancelled as error:
                return _interrupted_result(cfg, "cancelled", error, telemetry, history, q_solution, solver_reports=solver_reports, physics=physics, finalize_telemetry=finalize_telemetry)
            except Exception as error:
                return _interrupted_result(cfg, "numerical_failure", error, telemetry, history, q_solution, solver_reports=solver_reports, physics=physics, finalize_telemetry=finalize_telemetry)
        latest_reference = problem.reference_from_q(
            q_solution,
            planner_status="solver_candidate" if not bool(solver.success) else "solver_returned_success",
            evaluate_inverse=True,
            metadata={"solver_round": int(exchange_round), "solver_method": str(cfg.solver)},
        )
        try:
            if telemetry is not None:
                telemetry.set_context(stage="independent_audit", mesh_points=cfg.mesh_points, exchange_round=exchange_round)
                telemetry.check_budget()
            audit_scope = nullcontext() if telemetry is None else telemetry.measure(
                "independent_audit", cache_stats_provider=lambda: physics_cache_stats(physics),
                persist_start=True,
            )
            with audit_scope:
                latest_audit, latest_sep = audit_candidate(
                    latest_reference, physics, demand, cfg, candidate_q=q_solution,
                    reported_objective=problem.primary_objective_value(q_solution),
                    path_witness_times=known_path_times,
                )
            if telemetry is not None:
                telemetry.check_budget()
        except OCPTimeBudgetExceeded as error:
            return _interrupted_result(cfg, "time_budget_exceeded", error, telemetry, history, q_solution, solver_reports=solver_reports, physics=physics, finalize_telemetry=finalize_telemetry)
        except OCPCancelled as error:
            return _interrupted_result(cfg, "cancelled", error, telemetry, history, q_solution, solver_reports=solver_reports, physics=physics, finalize_telemetry=finalize_telemetry)
        except Exception as error:
            return _interrupted_result(cfg, "numerical_failure", error, telemetry, history, q_solution, solver_reports=solver_reports, physics=physics, reference=latest_reference, audit=latest_audit, separation=latest_sep, finalize_telemetry=finalize_telemetry)
        worst = None if latest_sep is None else latest_sep.worst
        history.append({
            "round": int(exchange_round),
            "solver_success": bool(solver.success),
            "solver_message": str(solver.message),
            "objective": float(solver.fun) / cfg.primary_solver_factor if np.isfinite(solver.fun) else None,
            "solver_objective": float(solver.fun) if np.isfinite(solver.fun) else None,
            "iterations": int(getattr(solver, "nit", 0)),
            "separation_status": None if latest_sep is None else latest_sep.status,
            "separation_max_violation": None if latest_sep is None else latest_sep.max_violation,
            "audit_passed": bool(latest_audit.get("passed", False)),
            "height_passed": bool(latest_audit.get("height_task", {}).get("passed", False)),
            "complete_physical_status": latest_audit.get("continuous_physical_audit", {}).get("status"),
            "added_witness": None,
            "added_path_witnesses": [],
        })
        if bool(solver.success) and bool(latest_audit.get("passed", False)) and (latest_sep is None or latest_sep.passed):
            break
        path_candidates: list[dict[str, Any]] = []
        height = latest_audit.get("height_task", {})
        if cfg.maximum_height_limit_m is not None and height.get("maximum_height_m", -math.inf) > cfg.maximum_height_limit_m + 1e-6:
            path_candidates.append({
                "family": "height_upper", "time_s": float(height["maximum_time_s"]),
                "value": float(height["maximum_height_m"]),
            })
        if cfg.minimum_height_limit_m is not None and height.get("minimum_height_m", math.inf) < cfg.minimum_height_limit_m - 1e-6:
            path_candidates.append({
                "family": "height_lower", "time_s": float(height["minimum_time_s"]),
                "value": float(height["minimum_height_m"]),
            })
        physical = latest_audit.get("continuous_physical_audit", {})
        if physical.get("worst_time_s") is not None and float(physical.get("max_constraint", -math.inf)) > 1e-7:
            path_candidates.append({
                "family": "complete_Xi", "time_s": float(physical["worst_time_s"]),
                "value": float(physical["max_constraint"]),
                "constraint_id": physical.get("worst_constraint"),
            })
        pending_path: list[dict[str, Any]] = []
        for candidate in path_candidates:
            sigma = float(np.clip(
                (candidate["time_s"] - float(latest_reference.times_s[0])) / max(float(latest_reference.Tf_s), 1e-12),
                0.0, 1.0,
            ))
            if any(abs(sigma - old_sigma) <= 1e-10 for old_sigma in known_path_times):
                continue
            pending_path.append({**candidate, "sigma": sigma})
        pending_demand: dict[str, Any] | None = None
        if worst is not None and worst.violated and latest_reference is not None:
            sigma = (float(worst.time_s) - float(latest_reference.times_s[0])) / max(float(latest_reference.Tf_s), 1e-12)
            candidate = np.asarray(worst.demand_point, dtype=float)
            duplicate = any(abs(float(sigma) - old_sigma) <= 1e-10 and np.linalg.norm(candidate - old_point) <= 1e-10 for old_sigma, old_point in known_witnesses)
            if not duplicate:
                pending_demand = {"sigma": float(np.clip(sigma, 0.0, 1.0)), "time_s": float(worst.time_s), "demand_point": candidate.tolist(), "constraint_id": worst.active_constraint}
        if exchange_round + 1 < exchange_limit and (pending_path or pending_demand is not None):
            known_path_times.extend(row["sigma"] for row in pending_path)
            known_path_times.sort()
            history[-1]["added_path_witnesses"] = pending_path
            if pending_demand is not None:
                known_witnesses.append((pending_demand["sigma"], np.asarray(pending_demand["demand_point"], dtype=float)))
                history[-1]["added_witness"] = pending_demand
            q0 = q_solution
            continue
        history[-1]["pending_path_witnesses"] = pending_path
        history[-1]["pending_demand_witness"] = pending_demand
        break
    if latest_solver is None:
        return OCPResult(cfg.direction, cfg.mode, "solver_failure", None, "no solver result", False, None, exchange_history=history)
    selected_q = q_solution.copy()
    primary_objective = problem.primary_objective_value(selected_q)
    primary_best_value = primary_objective
    secondary_accepted = False
    secondary_audit: dict[str, Any] = {}
    if cfg.secondary_objective_kind != "none" and bool(latest_solver.success) and bool(latest_audit.get("passed", False)):
        tolerance = cfg.primary_tolerance
        assert tolerance is not None
        if telemetry is not None:
            try:
                telemetry.set_context(stage="secondary_objective", mesh_points=cfg.mesh_points, exchange_round=len(history) - 1)
                telemetry.check_budget()
            except OCPTimeBudgetExceeded as error:
                return _interrupted_result(
                    cfg, "time_budget_exceeded", error, telemetry, history, selected_q,
                    solver_reports=solver_reports, physics=physics, reference=latest_reference,
                    audit=latest_audit, separation=latest_sep, primary_objective=primary_objective,
                    finalize_telemetry=finalize_telemetry,
                )
            except OCPCancelled as error:
                return _interrupted_result(
                    cfg, "cancelled", error, telemetry, history, selected_q,
                    solver_reports=solver_reports, physics=physics, reference=latest_reference,
                    audit=latest_audit, separation=latest_sep, primary_objective=primary_objective,
                    finalize_telemetry=finalize_telemetry,
                )
        secondary_problem = DirectTranscription(
            physics, demand, cfg, extra_witnesses=known_witnesses,
            extra_path_times=known_path_times,
            telemetry=telemetry, exchange_round=max(0, len(history) - 1),
            objective_stage="secondary", primary_best=primary_objective,
        )
        reduced_secondary = ReducedNLP(secondary_problem, coordinates)
        secondary_started = __import__("time").perf_counter()
        secondary_callback_wall_before = 0.0 if telemetry is None else telemetry.solver_callback_wall_total_s
        secondary_iterations = 0

        def secondary_callback(q_iteration: np.ndarray) -> None:
            """Secondary-objective solver callback."""
            nonlocal secondary_iterations
            if telemetry is None:
                return
            telemetry.check_budget()
            secondary_iterations += 1
            full_iteration = coordinates.expand(q_iteration)
            row_metrics = secondary_problem.metrics_at(full_iteration)
            primary_value = secondary_problem.primary_objective_value(full_iteration)
            telemetry.accepted_iteration(
                iteration_offset + secondary_iterations,
                full_iteration,
                primary_objective=primary_value,
                metrics={
                    "primary_objective": primary_value,
                    "secondary_objective": row_metrics.get("objective"),
                    "equality_max_abs": row_metrics.get("equality_max_abs"),
                    "inequality_max_violation": row_metrics.get("inequality_max_violation"),
                },
                cache_stats=secondary_problem.cache_stats(),
            )

        try:
            secondary_scope = nullcontext() if telemetry is None else telemetry.measure(
                "solver_secondary_inclusive", cache_stats_provider=secondary_problem.cache_stats,
                persist_start=True,
            )
            with secondary_scope:
                secondary_solver = load_minimize()(
                    reduced_secondary.objective,
                    coordinates.reduce(selected_q),
                    method="SLSQP",
                    jac=reduced_secondary.objective_jacobian if cfg.parameterization == "flat_spline" else None,
                    bounds=reduced_secondary.bounds(),
                    constraints=(
                        {
                            "type": "eq", "fun": reduced_secondary.equality,
                            **({"jac": reduced_secondary.equality_jacobian} if cfg.parameterization == "flat_spline" else {}),
                        },
                        {
                            "type": "ineq", "fun": reduced_secondary.inequality,
                            **({"jac": reduced_secondary.inequality_jacobian} if cfg.parameterization == "flat_spline" else {}),
                        },
                    ),
                    callback=secondary_callback,
                    options={"maxiter": int(cfg.max_iter), "ftol": float(cfg.ftol), "disp": False},
                )
            if telemetry is not None:
                telemetry.check_budget()
        except OCPTimeBudgetExceeded as error:
            return _interrupted_result(
                cfg, "time_budget_exceeded", error, telemetry, history, selected_q,
                solver_reports=solver_reports, physics=physics, reference=latest_reference,
                audit=latest_audit, separation=latest_sep, primary_objective=primary_objective,
                finalize_telemetry=finalize_telemetry,
            )
        except OCPCancelled as error:
            return _interrupted_result(
                cfg, "cancelled", error, telemetry, history, selected_q,
                solver_reports=solver_reports, physics=physics, reference=latest_reference,
                audit=latest_audit, separation=latest_sep, primary_objective=primary_objective,
                finalize_telemetry=finalize_telemetry,
            )
        except Exception as error:
            secondary_solver = None
            secondary_wall_s = max(0.0, __import__("time").perf_counter() - secondary_started)
            secondary_callback_wall_s = None if telemetry is None else max(
                0.0, telemetry.solver_callback_wall_total_s - secondary_callback_wall_before,
            )
            solver_reports.append({
                "stage": "secondary", "exchange_round": max(0, len(history) - 1),
                "status": "exception", "success": False, "nit": 0,
                "nfev": None, "njev": None, "candidate_audited": False,
                "candidate_accepted": False, "primary_objective": None,
                "secondary_objective": None,
                "exception_type": type(error).__name__,
                "message": f"{type(error).__name__}: {error}",
                "solver_wall_s": secondary_wall_s,
                "solver_callback_wall_s": secondary_callback_wall_s,
                **_solver_timing_fields(secondary_problem, cfg.parameterization, secondary_callback_wall_s, secondary_wall_s),
                "cache_stats": secondary_problem.cache_stats(),
            })
        if secondary_solver is not None:
            secondary_primary: float | None = None
            raw_secondary_status = getattr(secondary_solver, "status", None)
            secondary_wall_s = max(0.0, __import__("time").perf_counter() - secondary_started)
            secondary_callback_wall_s = None if telemetry is None else max(
                0.0, telemetry.solver_callback_wall_total_s - secondary_callback_wall_before,
            )
            solver_reports.append({
                "stage": "secondary",
                "exchange_round": max(0, len(history) - 1),
                "status": raw_secondary_status if isinstance(raw_secondary_status, (str, int, float)) else None,
                "success": bool(secondary_solver.success),
                "message": str(secondary_solver.message),
                "nit": int(getattr(secondary_solver, "nit", 0) or 0),
                "nfev": None if getattr(secondary_solver, "nfev", None) is None else int(secondary_solver.nfev),
                "njev": None if getattr(secondary_solver, "njev", None) is None else int(secondary_solver.njev),
                "solver_decision_dimension": int(coordinates.free_indices.size),
                "fixed_coordinate_indices": sorted(coordinates.fixed),
                "solver_wall_s": secondary_wall_s,
                "solver_callback_wall_s": secondary_callback_wall_s,
                **_solver_timing_fields(secondary_problem, cfg.parameterization, secondary_callback_wall_s, secondary_wall_s),
                "cache_stats": secondary_problem.cache_stats(),
            })
            try:
                secondary_x = np.asarray(secondary_solver.x, dtype=float).reshape(-1)
                if secondary_x.size != coordinates.free_indices.size or not np.all(np.isfinite(secondary_x)):
                    raise ValueError("secondary solver returned a nonfinite decision vector")
                secondary_q = coordinates.expand(secondary_x)
                secondary_primary = secondary_problem.primary_objective_value(secondary_q)
                within_primary_tolerance = secondary_primary <= primary_objective + float(tolerance) + 1e-10
                if bool(secondary_solver.success) and within_primary_tolerance:
                    secondary_reference = secondary_problem.reference_from_q(
                        secondary_q,
                        planner_status="secondary_objective_candidate",
                        evaluate_inverse=True,
                        metadata={"solver_round": len(history) - 1, "solver_method": "SLSQP", "objective_stage": "secondary"},
                    )
                    if telemetry is not None:
                        telemetry.set_context(stage="secondary_audit", mesh_points=cfg.mesh_points, exchange_round=max(0, len(history) - 1))
                        telemetry.check_budget()
                    secondary_audit_scope = nullcontext() if telemetry is None else telemetry.measure(
                        "secondary_independent_audit", cache_stats_provider=secondary_problem.cache_stats,
                        persist_start=True,
                    )
                    with secondary_audit_scope:
                        secondary_audit, secondary_sep = audit_candidate(
                            secondary_reference, physics, demand, cfg, candidate_q=secondary_q,
                            reported_objective=secondary_primary, primary_best=primary_objective,
                            path_witness_times=known_path_times,
                        )
                    if telemetry is not None:
                        telemetry.check_budget()
                    if secondary_audit.get("passed", False) and (secondary_sep is None or secondary_sep.passed):
                        selected_q = secondary_q
                        primary_objective = secondary_primary
                        latest_reference = secondary_reference
                        latest_audit = secondary_audit
                        latest_sep = secondary_sep
                        secondary_accepted = True
            except OCPTimeBudgetExceeded as error:
                return _interrupted_result(
                    cfg, "time_budget_exceeded", error, telemetry, history, selected_q,
                    solver_reports=solver_reports, physics=physics, reference=latest_reference,
                    audit=latest_audit, separation=latest_sep, primary_objective=primary_best_value,
                    finalize_telemetry=finalize_telemetry,
                )
            except OCPCancelled as error:
                return _interrupted_result(
                    cfg, "cancelled", error, telemetry, history, selected_q,
                    solver_reports=solver_reports, physics=physics, reference=latest_reference,
                    audit=latest_audit, separation=latest_sep, primary_objective=primary_best_value,
                    finalize_telemetry=finalize_telemetry,
                )
            except Exception as error:
                secondary_audit = {"passed": False, "status": "secondary_candidate_rejected", "error": f"{type(error).__name__}: {error}"}
                solver_reports[-1]["secondary_error"] = secondary_audit["error"]
            solver_reports[-1]["candidate_audited"] = bool(secondary_audit.get("passed", False))
            solver_reports[-1]["candidate_accepted"] = bool(secondary_accepted)
            solver_reports[-1]["primary_objective"] = (
                float(secondary_primary)
                if secondary_primary is not None and math.isfinite(float(secondary_primary)) else None
            )
            raw_secondary_fun = getattr(secondary_solver, "fun", None)
            try:
                secondary_fun = float(raw_secondary_fun)
            except (TypeError, ValueError):
                secondary_fun = math.nan
            solver_reports[-1]["secondary_objective"] = secondary_fun if math.isfinite(secondary_fun) else None
    solver_success = bool(latest_solver.success)
    if not solver_success:
        status = "solver_iteration_limit" if "iteration" in str(latest_solver.message).lower() or int(getattr(latest_solver, "nit", 0)) >= int(cfg.max_iter) else "solver_failure"
    elif not latest_audit.get("passed", False):
        status = "candidate_audit_failed"
    else:
        status = "success"
    diagnostics = {
        "decision_dimension": int(len(selected_q)),
        "solver_decision_dimension": int(coordinates.free_indices.size),
        "fixed_coordinate_indices": sorted(coordinates.fixed),
        "parameterization": str(cfg.parameterization),
        "exchange_witness_count": int(len(known_witnesses)),
        "path_witness_count": int(len(known_path_times)),
        "path_witness_times": [float(sigma) for sigma in known_path_times],
        "exchange_witnesses": [
            {"sigma": float(sigma), "demand_point": point.tolist()}
            for sigma, point in known_witnesses
        ],
        "constraint_contract": "OCP feasibility margins m_j>=0; NLP receives c_j=-m_j<=0; SciPy SLSQP receives -c_j=m_j>=0",
        "optimality_status": "local numerical candidate only; no global certificate",
        "solver_reports": solver_reports,
        "nfev_total": sum(int(row["nfev"]) for row in solver_reports if row.get("nfev") is not None),
        "njev_total": sum(int(row["njev"]) for row in solver_reports if row.get("njev") is not None),
        "inverse_cache": physics_cache_stats(physics),
        "objective_contract": {
            "primary_kind": cfg.objective_kind,
            "primary_value": float(primary_objective),
            "primary_best_before_secondary": float(primary_best_value),
            "secondary_kind": cfg.secondary_objective_kind,
            "secondary_accepted": secondary_accepted,
            "legacy_mixed_unit_weights_applied": False,
            "primary_time_tolerance_s": cfg.primary_time_tolerance_s,
            "primary_height_drop_tolerance_m": cfg.primary_height_drop_tolerance_m,
            "primary_height_integral_tolerance_m2s": cfg.primary_height_integral_tolerance_m2s,
            "primary_unit": OBJECTIVE_UNITS[cfg.objective_kind],
            "solver_objective": float(primary_objective * cfg.primary_solver_factor),
            "raw_to_solver_factor": cfg.primary_solver_factor,
            "height_integral_order": cfg.height_integral_order,
            "height_integral_scale_m2s": cfg.height_integral_scale_m2s,
            "height_integral_weight": cfg.height_integral_weight,
            "deprecated_weight_warning": "objective_time_weight, objective_ell_weight and objective_jerk_weight have no effect; use explicit objective_kind and height_integral_weight",
        },
    }
    if telemetry is not None and finalize_telemetry:
        diagnostics["telemetry"] = telemetry.finish(status, cache_stats=physics_cache_stats(physics))
    return OCPResult(
        cfg.direction, cfg.mode, status,
        float(primary_objective),
        str(latest_solver.message), solver_success,
        sum(int(row.get("nit", 0) or 0) for row in solver_reports),
        latest_reference, history, latest_sep, latest_audit,
        diagnostics=diagnostics,
        decision_vector=selected_q,
    )
