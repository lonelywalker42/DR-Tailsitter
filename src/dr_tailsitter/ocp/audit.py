"""Independent audit of an OCP candidate: dense physical grid, task contract, height task and integrals.

Split from planning/ocp.py on 2026-10-28 without changing any computation.
"""
from __future__ import annotations

import math
from typing import Any, Iterable

import numpy as np

from dr_tailsitter.capability.demand import DemandTemplate
from dr_tailsitter.reference.flat_spline import decision_count as flat_spline_decision_count
from dr_tailsitter.aircraft.physics import PhysicsAdapter
from dr_tailsitter.reference.objectives import OBJECTIVE_UNITS, reference_height_integral
from dr_tailsitter.reference.path import ReferencePath
from dr_tailsitter.ocp.separation import SeparationResult, separate_reference


from dr_tailsitter.ocp.config import OCPConfig
from dr_tailsitter.ocp.transcription import direction_endpoints


def audit_candidate(
    reference: ReferencePath,
    physics: PhysicsAdapter,
    demand: DemandTemplate,
    config: OCPConfig,
    *,
    candidate_q: np.ndarray | None = None,
    reported_objective: float | None = None,
    primary_best: float | None = None,
    path_witness_times: Iterable[float] = (),
) -> tuple[dict[str, Any], SeparationResult | None]:
    """Audit candidate."""
    residual = reference.dynamics_residual()
    node_feasible = bool(reference.success)
    dense_count = int(config.dense_physical_grid_count) if int(config.dense_physical_grid_count) > 0 else max(17, 4 * len(reference.times_s) + 1)
    witness_sigmas = tuple(float(value) for value in path_witness_times)
    audit_times = independent_audit_times(reference, dense_count, extra_normalized_times=witness_sigmas)
    height_samples = reference.samples_at_times(audit_times, include_inverse=False)
    height_values = np.asarray([sample["h_m"] for sample in height_samples], dtype=float)
    lowest_index = int(np.argmin(height_values))
    highest_index = int(np.argmax(height_values))
    height_audit = {
        "sample_count": int(audit_times.size),
        "grid_kind": "shifted_uniform_segment_local_with_flat_state_and_height_extrema",
        "path_witness_count": len(witness_sigmas),
        "initial_height_m": float(height_values[0]),
        "terminal_height_m": float(height_values[-1]),
        "minimum_height_m": float(np.min(height_values)),
        "minimum_time_s": float(audit_times[lowest_index]),
        "maximum_height_m": float(np.max(height_values)),
        "maximum_time_s": float(audit_times[highest_index]),
        "maximum_height_drop_m": float(max(0.0, float(config.initial_height_m) - float(np.min(height_values)))),
        "minimum_height_limit_m": config.minimum_height_limit_m,
        "maximum_height_limit_m": config.maximum_height_limit_m,
        "height_path_constraints_enforced": bool(config.enforce_height_bounds),
        "terminal_height_constraint_enforced": bool(config.enforce_terminal_height),
        "terminal_height_tolerance_m": 1e-4,
    }
    floor = -math.inf if config.minimum_height_limit_m is None else config.minimum_height_limit_m
    ceiling = math.inf if config.maximum_height_limit_m is None else config.maximum_height_limit_m
    height_audit["passed"] = bool(
        np.all(np.isfinite(height_values))
        and height_audit["minimum_height_m"] >= floor - 1e-6
        and height_audit["maximum_height_m"] <= ceiling + 1e-6
        and (not config.enforce_terminal_height
             or abs(height_audit["terminal_height_m"] - float(config.initial_height_m)) <= height_audit["terminal_height_tolerance_m"])
    )
    integral = reference_height_integral(reference, order=config.height_integral_order)
    integral_check = reference_height_integral(reference, order=2 * config.height_integral_order)
    integral_error = abs(integral["J_h_m2s"] - integral_check["J_h_m2s"])
    integral_tolerance = 1e-7 + 1e-8 * abs(integral_check["J_h_m2s"])
    integral.update({
        "independent_check": integral_check,
        "absolute_error_m2s": integral_error,
        "absolute_tolerance_m2s": integral_tolerance,
        "passed": bool(integral_error <= integral_tolerance),
    })
    physical_dense = dense_physical_audit(
        reference, physics, count=dense_count, times=audit_times,
        normalized_dynamics_tolerance=max(float(config.continuous_residual_tolerance), 1.5e-2),
    )
    separation = None
    if config.mode in {"center_feasible", "R-ball", "PR", "R-demand"}:
        separation = separate_reference(
            reference, physics, demand, np.asarray(config.W, dtype=float),
            mu=float(config.demand_mu), radius_profile=config.reserve_radius_profile, dense_count=int(config.exchange_dense_count),
            boundary_count=max(16, int(config.exchange_boundary_count)),
            tolerance=float(config.feasibility_tolerance),
            time_refinement_rounds=int(config.exchange_time_refinement_rounds),
            center_only=config.mode == "center_feasible",
            times_s=audit_times if config.mode == "center_feasible" else None,
        )
    dense_residual = dict(residual.get("continuous_dense", {}))
    position_residual = dict(residual.get("continuous_position_defect", {}))
    residual_pass = bool(
        residual.get("status") == "ok"
        and float(position_residual.get("max_normalized", math.inf)) <= float(config.continuous_residual_tolerance)
        and dense_residual.get("status") == "ok"
        and float(dense_residual.get("max_normalized", math.inf)) <= float(config.continuous_residual_tolerance)
    )
    physical_dense_pass = bool(physical_dense.get("status") == "passed")
    # center_feasible is audited at the reference center only.  The full demand-set audit
    # belongs to PR/R-demand and must not be retrofitted onto this baseline.
    separation_pass = True if separation is None else bool(separation.passed)
    task_contract = task_contract_audit(
        reference, config, candidate_q=candidate_q, reported_objective=reported_objective,
        primary_best=primary_best, audit_times=audit_times, height_values=height_values,
    )
    execution_dynamics = dict(physical_dense.get("execution_dynamics", {}))
    execution_dynamics_pass = execution_dynamics.get("status") == "passed"
    audit = {
        "passed": bool(
            node_feasible and residual_pass and physical_dense_pass and execution_dynamics_pass
            and separation_pass and height_audit["passed"] and task_contract.get("passed", False)
            and (config.objective_kind not in ("minimum_height_deviation_integral", "time_plus_weighted_height_integral")
                 or integral["passed"])
        ),
        "node_physical_feasible": node_feasible,
        "continuous_physical_audit": physical_dense,
        "continuous_physical_passed": physical_dense_pass,
        "complete_execution_dynamics_audit": execution_dynamics,
        "complete_execution_dynamics_passed": bool(execution_dynamics_pass),
        "dynamics_residual": residual,
        "continuous_position_passed": bool(position_residual.get("max_normalized", math.inf) <= float(config.continuous_residual_tolerance)),
        "continuous_residual_passed": bool(dense_residual.get("status") == "ok" and float(dense_residual.get("max_normalized", math.inf)) <= float(config.continuous_residual_tolerance)),
        "demand_separation_passed": separation_pass,
        "height_task": height_audit,
        "height_integral": integral,
        "task_contract": task_contract,
        "formal_optimality_claim": False,
        "solver_is_local_numerical_method": True,
    }
    return audit, separation


def independent_audit_times(
    reference: ReferencePath,
    count: int,
    *,
    extra_normalized_times: Iterable[float] = (),
) -> np.ndarray:
    """Return shifted/segment-local samples, state/height extrema and path cuts."""

    start = float(reference.times_s[0])
    end = float(reference.times_s[-1])
    if not math.isfinite(start) or not math.isfinite(end) or end <= start:
        return np.asarray([], dtype=float)
    count = max(2, int(count))
    uniform = np.linspace(start, end, count)
    step = (end - start) / (count - 1)
    shifted = start + (np.arange(count - 1, dtype=float) + 0.5) * step
    fractions = np.asarray([0.211324865405187, 0.5, 0.788675134594813], dtype=float)
    segment_local = np.concatenate([
        float(left) + (float(right) - float(left)) * fractions
        for left, right in zip(reference.times_s[:-1], reference.times_s[1:])
    ]) if len(reference.times_s) > 1 else np.asarray([], dtype=float)
    sigmas = np.asarray(tuple(extra_normalized_times), dtype=float).reshape(-1)
    if not np.all(np.isfinite(sigmas)) or np.any(sigmas < 0.0) or np.any(sigmas > 1.0):
        raise ValueError("independent audit path times must lie in [0, 1]")
    path_times = start + (end - start) * sigmas
    coarse = np.unique(np.r_[uniform, shifted, np.asarray(reference.times_s, dtype=float), segment_local, path_times])
    extrema_getter = getattr(reference.continuous_flat_path, "height_extrema_times", None)
    if callable(extrema_getter):
        relative_extrema = np.asarray(extrema_getter(), dtype=float).reshape(-1)
        if np.all(np.isfinite(relative_extrema)):
            coarse = np.unique(np.r_[coarse, start + relative_extrema])
    state_extrema_getter = getattr(reference.continuous_flat_path, "state_extrema_times", None)
    if callable(state_extrema_getter):
        relative_extrema = np.asarray(state_extrema_getter(), dtype=float).reshape(-1)
        if np.all(np.isfinite(relative_extrema)):
            coarse = np.unique(np.r_[coarse, start + relative_extrema])
    coarse_samples = reference.samples_at_times(coarse, include_inverse=False)
    vertical_rate = np.asarray([
        float(sample["V_mps"]) * math.sin(float(sample["gamma_rad"]))
        for sample in coarse_samples
    ], dtype=float)
    extrema: list[float] = []
    for index in range(len(coarse) - 1):
        left_value = float(vertical_rate[index])
        right_value = float(vertical_rate[index + 1])
        if left_value == 0.0:
            extrema.append(float(coarse[index]))
            continue
        if right_value == 0.0:
            extrema.append(float(coarse[index + 1]))
            continue
        if left_value * right_value >= 0.0:
            continue
        lo, hi, flo = float(coarse[index]), float(coarse[index + 1]), left_value
        for _ in range(48):
            mid = 0.5 * (lo + hi)
            sample = reference.samples_at_times([mid], include_inverse=False)[0]
            fmid = float(sample["V_mps"]) * math.sin(float(sample["gamma_rad"]))
            if abs(fmid) <= 1e-12 or hi - lo <= 1e-10:
                lo = hi = mid
                break
            if flo * fmid < 0.0:
                hi = mid
            else:
                lo, flo = mid, fmid
        extrema.append(0.5 * (lo + hi))
    return np.unique(np.r_[coarse, np.asarray(extrema, dtype=float)])


def audit_branch_anchor(reference: ReferencePath, time_s: float) -> Any | None:
    """Match continuous inverse replay to the left node's selected branch."""

    if not reference.points or len(reference.times_s) < 2:
        return None
    index = min(max(int(np.searchsorted(reference.times_s, time_s, side="right") - 1), 0), len(reference.times_s) - 2)
    if index >= len(reference.points):
        return None
    result = getattr(getattr(reference.points[index], "query", None), "result", None)
    anchor_builder = None if result is None else getattr(result, "anchor", None)
    if result is None or not bool(getattr(result, "model_valid", False)) or not callable(anchor_builder):
        return None
    return anchor_builder()


def task_contract_audit(
    reference: ReferencePath,
    config: OCPConfig,
    *,
    candidate_q: np.ndarray | None,
    reported_objective: float | None,
    primary_best: float | None,
    audit_times: np.ndarray,
    height_values: np.ndarray,
) -> dict[str, Any]:
    """Audit the reconstructed trajectory against task semantics field by field."""

    checks: dict[str, dict[str, Any]] = {}

    def absolute_check(name: str, actual: float, expected: float, tolerance: float, unit: str) -> None:
        """Check an absolute value against an expected value with tolerance."""
        error = abs(float(actual) - float(expected))
        checks[name] = {
            "actual": float(actual), "expected": float(expected), "absolute_error": error,
            "tolerance": float(tolerance), "unit": unit,
            "passed": bool(math.isfinite(error) and error <= float(tolerance)),
        }

    def lower_bound_check(name: str, actual: float, minimum: float, tolerance: float, unit: str) -> None:
        """Check that a value is above a minimum with tolerance."""
        violation = max(0.0, float(minimum) - float(actual))
        checks[name] = {
            "actual": float(actual), "minimum": float(minimum), "violation": violation,
            "tolerance": float(tolerance), "unit": unit,
            "passed": bool(math.isfinite(violation) and violation <= float(tolerance)),
        }

    def upper_bound_check(name: str, actual: float, maximum: float, tolerance: float, unit: str) -> None:
        """Check that a value is below a maximum with tolerance."""
        violation = max(0.0, float(actual) - float(maximum))
        checks[name] = {
            "actual": float(actual), "maximum": float(maximum), "violation": violation,
            "tolerance": float(tolerance), "unit": unit,
            "passed": bool(math.isfinite(violation) and violation <= float(tolerance)),
        }

    time_tolerance_s = 1e-6
    position_tolerance_m = 1e-4
    height_tolerance_m = 1e-4
    state_tolerance = max(1e-5, float(config.continuous_residual_tolerance))
    jet_tolerance = float(config.continuous_residual_tolerance)
    expected_start, expected_end = direction_endpoints(config.direction)
    start_time_s = float(reference.times_s[0])
    end_time_s = float(reference.times_s[-1])
    duration_s = float(reference.Tf_s)
    start_sample, end_sample = reference.samples_at_times([start_time_s, end_time_s], include_inverse=False)

    absolute_check("timeline_start_s", start_time_s, 0.0, time_tolerance_s, "s")
    absolute_check("timeline_end_s", end_time_s, duration_s, time_tolerance_s, "s")
    lower_bound_check("duration_min_s", duration_s, float(config.tf_min_s), time_tolerance_s, "s")
    upper_bound_check("duration_max_s", duration_s, float(config.tf_max_s), time_tolerance_s, "s")
    if config.fixed_transition_time_s is None:
        checks["fixed_transition_time_s"] = {"applicable": False, "passed": True}
    else:
        absolute_check("fixed_transition_time_s", duration_s, float(config.fixed_transition_time_s), time_tolerance_s, "s")

    q_primary: float | None = None
    q_drop: float | None = None
    if candidate_q is None:
        checks["candidate_decision_time_s"] = {
            "actual": None, "expected": duration_s, "unit": "s", "passed": False,
            "reason": "candidate decision vector not supplied",
        }
    else:
        q = np.asarray(candidate_q, dtype=float).reshape(-1)
        expected_size = flat_spline_decision_count(config.spline_intervals) if config.parameterization == "flat_spline" else 12 * len(reference.times_s) + 2
        if q.size != expected_size or not np.all(np.isfinite(q)):
            checks["candidate_decision_time_s"] = {
                "actual": None, "expected": duration_s, "unit": "s", "passed": False,
                "reason": "candidate decision vector has invalid size or values",
            }
        else:
            time_index = q.size - 2
            drop_index = q.size - 1
            candidate_time_s = float(q[time_index] * 10.0)
            q_drop = float(q[drop_index] * 10.0)
            absolute_check("candidate_decision_time_s", candidate_time_s, duration_s, time_tolerance_s, "s")
            if config.objective_kind == "shortest_time":
                q_primary = candidate_time_s
            elif config.objective_kind == "minimum_max_height_drop":
                q_primary = q_drop
            elif config.objective_kind == "minimum_height_deviation_integral":
                q_primary = float(reference_height_integral(reference, order=2 * config.height_integral_order)["J_h_m2s"])
                absolute_check("eliminated_drop_placeholder_m", q_drop, 0.0, 1e-12, "m")
            elif config.objective_kind == "time_plus_weighted_height_integral":
                q_jh = float(reference_height_integral(reference, order=2 * config.height_integral_order)["J_h_m2s"])
                q_primary = candidate_time_s + float(config.time_height_weight) * q_jh
                absolute_check("eliminated_drop_placeholder_m", q_drop, 0.0, 1e-12, "m")

    absolute_check("reference_direction_start_speed_mps", float(start_sample["V_mps"]), float(expected_start[0]), state_tolerance, "m/s")
    absolute_check("reference_direction_start_gamma_rad", float(start_sample["gamma_rad"]), float(expected_start[1]), state_tolerance, "rad")
    absolute_check("reference_direction_end_speed_mps", float(end_sample["V_mps"]), float(expected_end[0]), state_tolerance, "m/s")
    absolute_check("reference_direction_end_gamma_rad", float(end_sample["gamma_rad"]), float(expected_end[1]), state_tolerance, "rad")
    absolute_check("initial_position_x_m", float(start_sample["px_m"]), 0.0, position_tolerance_m, "m")
    absolute_check("initial_height_m", float(start_sample["h_m"]), float(config.initial_height_m), height_tolerance_m, "m")
    if config.enforce_terminal_height:
        target = config.terminal_height_target_m if config.terminal_height_target_m is not None else config.initial_height_m
        absolute_check("terminal_height_m", float(end_sample["h_m"]), float(target), height_tolerance_m, "m")
    lower_bound_check("terminal_position_x_m", float(end_sample["px_m"]), float(config.terminal_px_min_m), position_tolerance_m, "m")
    checks["reference_direction"] = {
        "actual": str(reference.direction), "expected": str(config.direction), "unit": "label",
        "passed": bool(str(reference.direction) == str(config.direction)),
    }

    endpoint_names = ("nx", "nz", "jx", "jz", "kx", "kz", "ellx", "ellz")
    endpoint_values = {
        "start": np.r_[np.asarray(reference.z[0, 4:10], dtype=float), np.asarray(reference.ell[0], dtype=float)],
        "end": np.r_[np.asarray(reference.z[-1, 4:10], dtype=float), np.asarray(reference.ell[-1], dtype=float)],
    }
    for endpoint_name, values in endpoint_values.items():
        for name, value in zip(endpoint_names, values):
            absolute_check(f"{endpoint_name}_{name}", float(value), 0.0, jet_tolerance, "flat-jet SI")

    node_samples = reference.samples_at_times(reference.times_s, include_inverse=False)
    node_replay = np.asarray([[sample["px_m"], sample["h_m"]] for sample in node_samples], dtype=float)
    node_defect = node_replay - np.asarray(reference.z[:, 0:2], dtype=float)
    max_node_position_defect_m = float(np.max(np.abs(node_defect))) if node_defect.size else math.inf
    node_position_tolerance_m = 100.0 * float(config.continuous_residual_tolerance)
    checks["node_position_replay_m"] = {
        "actual_max_abs_defect": max_node_position_defect_m,
        "tolerance": node_position_tolerance_m, "unit": "m",
        "passed": bool(math.isfinite(max_node_position_defect_m) and max_node_position_defect_m <= node_position_tolerance_m),
    }

    if height_values.size == 0 or not np.all(np.isfinite(height_values)):
        actual_drop = None
        checks["minimum_height_m"] = {"actual": None, "minimum": config.minimum_height_limit_m, "unit": "m", "passed": False}
        checks["maximum_height_m"] = {"actual": None, "maximum": config.maximum_height_limit_m, "unit": "m", "passed": False}
    else:
        minimum_height_m = float(np.min(height_values))
        maximum_height_m = float(np.max(height_values))
        if config.minimum_height_limit_m is None:
            checks["minimum_height_m"] = {"actual": minimum_height_m, "minimum": None, "unit": "m", "passed": True}
        else:
            lower_bound_check("minimum_height_m", minimum_height_m, config.minimum_height_limit_m, height_tolerance_m, "m")
        if config.maximum_height_limit_m is None:
            checks["maximum_height_m"] = {"actual": maximum_height_m, "maximum": None, "unit": "m", "passed": True}
        else:
            upper_bound_check("maximum_height_m", maximum_height_m, config.maximum_height_limit_m, height_tolerance_m, "m")
        actual_drop = max(0.0, float(config.initial_height_m) - minimum_height_m)

    primary_unit = OBJECTIVE_UNITS[config.objective_kind]
    if reported_objective is None or not math.isfinite(float(reported_objective)) or q_primary is None:
        checks["reported_primary_objective"] = {
            "actual": None if reported_objective is None else float(reported_objective),
            "expected": q_primary, "unit": primary_unit, "passed": False,
            "reason": "objective or decision-derived primary metric unavailable",
        }
    elif config.objective_kind == "shortest_time":
        absolute_check("reported_primary_objective", float(reported_objective), float(q_primary), 1e-8, "s")
    elif config.objective_kind == "minimum_height_deviation_integral":
        absolute_check("reported_primary_objective", float(reported_objective), float(q_primary), 1e-7 + 1e-8 * abs(q_primary), "m^2 s")
    elif config.objective_kind == "time_plus_weighted_height_integral":
        # Same Jh quadrature tolerance as the pure Jh objective, carried through the weight.
        absolute_check("reported_primary_objective", float(reported_objective), float(q_primary),
                       1e-8 + float(config.time_height_weight) * (1e-7 + 1e-8 * abs(q_primary)), "s")
    elif actual_drop is None or q_drop is None:
        checks["reported_primary_objective"] = {"actual": float(reported_objective), "expected": None, "unit": "m", "passed": False}
        checks["height_drop_epigraph_covers_actual_drop_m"] = {"actual": q_drop, "expected": actual_drop, "unit": "m", "passed": False}
    else:
        absolute_check("reported_primary_objective", float(reported_objective), float(q_primary), 1e-8, "m")
        lower_bound_check("height_drop_epigraph_covers_actual_drop_m", float(q_drop), float(actual_drop), height_tolerance_m, "m")

    if primary_best is None:
        checks["secondary_primary_tolerance"] = {"applicable": False, "passed": True}
    else:
        primary_tolerance = config.primary_tolerance
        if primary_tolerance is None or q_primary is None:
            checks["secondary_primary_tolerance"] = {
                "passed": False, "unit": primary_unit,
                "reason": "primary tolerance or candidate metric unavailable",
            }
        else:
            excess = max(0.0, float(q_primary) - float(primary_best) - float(primary_tolerance))
            checks["secondary_primary_tolerance"] = {
                "candidate_primary": float(q_primary), "primary_best": float(primary_best),
                "tolerance": float(primary_tolerance), "excess": excess,
                "unit": primary_unit, "passed": bool(math.isfinite(excess) and excess <= 1e-10),
            }

    if config.parameterization == "flat_spline" and config.state_bound_mode == "sampled_path":
        # Sampled-path state bounds: V and gamma on the audit samples, not the conservative coefficient hull.
        physics_config = getattr(reference.physics, "config", None)
        gamma_min = math.radians(getattr(physics_config, "gamma_min_deg", -90.0))
        gamma_max = math.radians(getattr(physics_config, "gamma_max_deg", 90.0))
        v_min = float(getattr(getattr(reference.physics, "params", None), "minimum_speed_mps", 0.5))
        samples = reference.samples_at_times(audit_times, include_inverse=False)
        speed = np.asarray([s["V_mps"] for s in samples], dtype=float)
        gamma = np.asarray([s["gamma_rad"] for s in samples], dtype=float)
        margins = np.r_[speed - v_min, float(config.maximum_speed_mps) - speed, gamma - gamma_min, gamma_max - gamma]
        checks["flat_spline_state_bounds"] = {
            "minimum_margin": float(np.min(margins)) if margins.size else None,
            "sample_count": int(speed.size),
            "passed": bool(margins.size > 0 and np.all(np.isfinite(margins)) and np.min(margins) >= -1e-6),
        }
    elif config.parameterization == "flat_spline":
        continuous_path = reference.continuous_flat_path
        if continuous_path is None:
            checks["flat_spline_control_bounds"] = {
                "passed": False, "reason": "continuous flat-spline source is missing",
            }
        else:
            coefficient_margins = np.asarray(continuous_path.coefficient_inequalities(), dtype=float).reshape(-1)
            checks["flat_spline_control_bounds"] = {
                "minimum_margin": None if not coefficient_margins.size else float(np.min(coefficient_margins)),
                "coefficient_constraint_count": int(coefficient_margins.size),
                "passed": bool(coefficient_margins.size > 0 and np.all(np.isfinite(coefficient_margins)) and np.min(coefficient_margins) >= -1e-8),
            }

    passed = bool(all(bool(check.get("passed", False)) for check in checks.values()))
    return {
        "status": "passed" if passed else "failed",
        "passed": passed,
        "checks": checks,
        "audit_sample_count": int(len(audit_times)),
        "grid_kind": "shifted_uniform_segment_local_with_flat_state_and_height_extrema",
        "objective_kind": str(config.objective_kind),
    }


def dense_physical_audit(
    reference: ReferencePath,
    physics: PhysicsAdapter,
    *,
    count: int,
    times: np.ndarray | None = None,
    normalized_dynamics_tolerance: float = 1.5e-2,
) -> dict[str, Any]:
    """Replay inverse constraints and execution dynamics on an independent grid."""

    def declared_limit(name: str, default: float) -> float:
        """Declared physical limit; lightweight audit stubs may lack params."""
        return getattr(getattr(physics, "params", None), name, default)

    def numerical_tolerance(name: str, *, execution: bool) -> float:
        """Absolute tolerance in the constraint's native unit (or normalized unit)."""
        key = name.removeprefix("execution.")
        if execution:
            if "thrust" in key and (key.endswith("_N") or key.endswith("_Nps")):
                return 0.05
            if "elevator" in key and (key.endswith("_deg") or key.endswith("_degps")):
                return 0.05
            if key.endswith("_mps") or key == "speed_out_of_domain":
                return 1e-4
            if key.endswith("_rad") or key.endswith("_radps"):
                return 1e-6
            return 1e-7
        if "thrust" in key and ("lower" in key or "upper" in key):
            return 0.05 / max(float(declared_limit("thrust_max_N", 80.0)), 1.0)
        if "elevator" in key and ("lower" in key or "upper" in key):
            return 0.05 / max(abs(math.degrees(float(declared_limit("elevator_max_rad", math.radians(30.0))))), 1.0)
        return 1e-7

    audit_times = independent_audit_times(reference, count) if times is None else np.asarray(times, dtype=float).reshape(-1)
    if audit_times.size < 2 or not np.all(np.isfinite(audit_times)):
        return {"status": "unknown", "sample_count": int(audit_times.size), "unknown_count": int(audit_times.size), "violated_count": 0, "max_constraint": None, "worst_time_s": None, "execution_dynamics": {"status": "unknown", "sample_count": int(audit_times.size), "unknown_count": int(audit_times.size), "violated_count": 0}}
    max_constraint = -math.inf
    worst_time = None
    worst_constraint = None
    unknown = 0
    violated = 0
    dynamic_unknown = 0
    dynamic_violated = 0
    dynamic_max_abs = np.zeros(6, dtype=float)
    dynamic_max_normalized = np.zeros(6, dtype=float)
    tolerated_constraint_exceedances: dict[str, float] = {}
    max_tolerance_normalized_violation = 0.0
    dynamic_scales = np.asarray([20.0, 1.0, 1.0, 5.0, 20.0, 300.0], dtype=float)
    branch_ids: list[str] = []
    samples = reference.samples_at_times(audit_times, include_inverse=False)
    gravity = float(reference.physics_metadata.get("gravity_mps2", 9.8))
    for time_s, sample in zip(audit_times, samples):
        point_violated = False
        try:
            query = physics.reference(
                sample["V_mps"], sample["gamma_rad"],
                np.asarray([sample["nx"], sample["nz"]]),
                np.asarray([sample["jx"], sample["jz"]]),
                np.asarray([sample["kx"], sample["kz"]]),
                np.asarray([sample["ellx"], sample["ellz"]]),
                branch_anchor=audit_branch_anchor(reference, float(time_s)),
            )
        except Exception:
            unknown += 1
            dynamic_unknown += 1
            continue
        result = getattr(query, "result", None)
        if result is None or not bool(getattr(query, "model_valid", False)) or not bool(getattr(result, "model_valid", False)):
            unknown += 1
            dynamic_unknown += 1
            continue
        branch_ids.append(str(getattr(result, "branch_id", "unknown")))
        try:
            values = physics.constraint_values(query)
        except Exception:
            values = {}
        names_getter = getattr(physics, "constraint_names", None)
        names = tuple(names_getter()) if callable(names_getter) else tuple(values)
        if not values or any(name not in values for name in names) or not all(math.isfinite(float(item)) for item in values.values()):
            unknown += 1
        else:
            worst_name, value = max(values.items(), key=lambda item: float(item[1]))
            if value > max_constraint:
                max_constraint = float(value)
                worst_time = float(time_s)
                worst_constraint = str(worst_name)
            for constraint_name, constraint_value in values.items():
                tolerance = numerical_tolerance(str(constraint_name), execution=False)
                excess = float(constraint_value) - tolerance
                if float(constraint_value) > 0.0 and excess <= 0.0:
                    tolerated_constraint_exceedances[str(constraint_name)] = max(
                        tolerated_constraint_exceedances.get(str(constraint_name), 0.0),
                        float(constraint_value),
                    )
                if excess > 0.0:
                    point_violated = True
                    max_tolerance_normalized_violation = max(
                        max_tolerance_normalized_violation, excess / max(tolerance, 1e-15)
                    )
        try:
            state = np.asarray([
                sample["V_mps"], sample["gamma_rad"], float(result.theta_rad),
                float(result.q_radps), float(result.thrust_N), math.degrees(float(result.delta_e_rad)),
            ], dtype=float)
            command = np.asarray([
                float(result.thrust_command_N), math.degrees(float(result.delta_command_rad)),
            ], dtype=float)
            actual_rhs = np.asarray(physics.execution_rhs(state, command), dtype=float).reshape(6)
            expected_rhs = np.asarray([
                gravity * float(sample["nx"]),
                gravity * float(sample["nz"]) / max(float(sample["V_mps"]), 1e-9),
                float(result.q_radps), float(result.qdot_radps2),
                float(result.thrust_dot_Nps), math.degrees(float(result.delta_edot_radps)),
            ], dtype=float)
            if not np.all(np.isfinite(actual_rhs)) or not np.all(np.isfinite(expected_rhs)):
                raise ValueError("execution RHS replay returned non-finite values")
            error = actual_rhs - expected_rhs
            normalized = np.abs(error) / dynamic_scales
            dynamic_max_abs = np.maximum(dynamic_max_abs, np.abs(error))
            dynamic_max_normalized = np.maximum(dynamic_max_normalized, normalized)
            if float(np.max(normalized)) > float(normalized_dynamics_tolerance):
                dynamic_violated += 1
        except Exception:
            dynamic_unknown += 1
            unknown += 1
            continue
        try:
            execution_values = physics.execution_constraint_values(state, command, actual_rhs)
            if not execution_values or not all(math.isfinite(float(item)) for item in execution_values.values()):
                unknown += 1
            else:
                execution_name, execution_value = max(execution_values.items(), key=lambda item: float(item[1]))
                if float(execution_value) > max_constraint:
                    max_constraint = float(execution_value)
                    worst_time = float(time_s)
                    worst_constraint = f"execution.{execution_name}"
                for constraint_name, constraint_value in execution_values.items():
                    constraint_name = str(constraint_name)
                    tolerance = numerical_tolerance(constraint_name, execution=True)
                    constraint_value = float(constraint_value)
                    excess = constraint_value - tolerance
                    if 0.0 < constraint_value <= tolerance:
                        tolerated_constraint_exceedances[f"execution.{constraint_name}"] = max(
                            tolerated_constraint_exceedances.get(f"execution.{constraint_name}", 0.0),
                            constraint_value,
                        )
                    if excess > 0.0:
                        point_violated = True
                        max_tolerance_normalized_violation = max(
                            max_tolerance_normalized_violation, excess / max(tolerance, 1e-15)
                        )
        except Exception:
            unknown += 1
        if point_violated:
            violated += 1
    passed = bool(unknown == 0 and violated == 0)
    execution_dynamics = {
        "status": "passed" if dynamic_unknown == 0 and dynamic_violated == 0 else ("unknown" if dynamic_unknown else "violated"),
        "method": "inverse_lift_back_substituted_through_execution_rhs",
        "sample_count": int(audit_times.size),
        "unknown_count": int(dynamic_unknown),
        "violated_count": int(dynamic_violated),
        "max_abs_residual_by_state": {
            name: float(value) for name, value in zip(("Vdot_mps2", "gammadot_radps", "thetadot_radps", "qdot_radps2", "thrust_dot_Nps", "elevator_dot_degps"), dynamic_max_abs)
        },
        "max_normalized_residual_by_state": {
            name: float(value) for name, value in zip(("Vdot_mps2", "gammadot_radps", "thetadot_radps", "qdot_radps2", "thrust_dot_Nps", "elevator_dot_degps"), dynamic_max_normalized)
        },
        "normalization_scales": dynamic_scales.tolist(),
        "normalized_tolerance": float(normalized_dynamics_tolerance),
        "branch_switch_count": sum(left != right for left, right in zip(branch_ids[:-1], branch_ids[1:])),
        "branch_ids": branch_ids,
    }
    return {
        "status": "passed" if passed else ("unknown" if unknown else "violated"),
        "sample_count": int(audit_times.size),
        "unknown_count": int(unknown),
        "violated_count": int(violated),
        "max_constraint": None if max_constraint == -math.inf else float(max_constraint),
        "max_tolerance_normalized_violation": float(max_tolerance_normalized_violation),
        "tolerated_constraint_exceedances": tolerated_constraint_exceedances,
        "numerical_tolerances": {
            "execution_thrust_N_or_Nps": 0.05,
            "execution_elevator_deg_or_degps": 0.05,
            "execution_speed_mps": 1e-4,
            "execution_angle_rad_or_radps": 1e-6,
            "other": 1e-7,
            "inverse_thrust_normalized": 0.05 / max(float(declared_limit("thrust_max_N", 80.0)), 1.0),
            "inverse_elevator_normalized": 0.05 / max(abs(math.degrees(float(declared_limit("elevator_max_rad", math.radians(30.0))))), 1.0),
        },
        "worst_time_s": worst_time,
        "worst_constraint": worst_constraint,
        "same_continuous_reference": True,
        "grid_kind": "shifted_uniform_segment_local_with_flat_state_and_height_extrema",
        "execution_dynamics": execution_dynamics,
    }
