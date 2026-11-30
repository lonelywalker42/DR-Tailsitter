"""OCP configuration (OCPConfig), result container and reserve-mode witness semantics.

Split from planning/ocp.py on 2026-10-28 without changing any computation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Iterable, Mapping

import numpy as np

from dr_tailsitter.capability.demand import DemandTemplate
from dr_tailsitter.reference.flat_spline import decision_count as flat_spline_decision_count
from dr_tailsitter.reference.objectives import OBJECTIVE_UNITS
from dr_tailsitter.capability.reserve_profile import ReserveRadiusProfile
from dr_tailsitter.reference.path import ReferencePath
from dr_tailsitter.ocp.separation import SeparationResult, demand_witness_points
from dr_tailsitter.solvers.registry import canonical_method


_MODE_INPUT_ALIASES = {"B0": "zero_reserve", "B1": "center_feasible"}


def display_mode_label(mode: str) -> str:
    """将内部历史枚举转换为面向研究报告的储备条件名称。"""
    value = str(mode).strip()
    return _MODE_INPUT_ALIASES.get(value.upper(), value)


def reserve_mode_witness_points(
    mode: str,
    demand: DemandTemplate,
    W: np.ndarray,
    *,
    boundary_count: int,
    include_interior: bool,
    extra_points: Iterable[np.ndarray] = (),
) -> list[tuple[np.ndarray, bool, float]]:
    """按规范化储备条件生成基础见证点，供转录、审计和灵敏度共用。"""
    canonical_mode = display_mode_label(mode)
    if canonical_mode == "zero_reserve":
        return []
    if canonical_mode == "center_feasible":
        return [(np.zeros(2, dtype=float), False, 0.0)]
    if canonical_mode in {"R-ball", "PR"}:
        return demand_witness_points(
            demand,
            np.asarray(W, dtype=float),
            boundary_count=int(boundary_count),
            include_interior=bool(include_interior),
            extra_points=extra_points,
        )
    return demand_witness_points(
        demand,
        np.asarray(W, dtype=float),
        boundary_count=max(4, int(boundary_count) // 2),
        include_interior=False,
        extra_points=extra_points,
    )


@dataclass(frozen=True)
class OCPConfig:
    """单个过渡方向和储备条件的 OCP 数值设置、目标定义与证据门限。"""

    direction: str = "forward"
    mode: str = "center_feasible"
    objective_kind: str = "shortest_time"
    mesh_points: int = 7
    initial_time_s: float = 12.0
    fixed_transition_time_s: float | None = None
    tf_min_s: float = 6.0
    tf_max_s: float = 24.0
    initial_height_m: float = 50.0
    terminal_height_target_m: float | None = None  # None: terminal height equals initial_height_m
    minimum_height_m: float = 20.0
    maximum_climb_m: float | None = 5.0  # None: no height ceiling (only the lower bound and terminal height remain)
    # Height task switches. True keeps the historical task (floor/ceiling path rows and H(Tf)=H0);
    # the 2026-10-30 task sets both False: no height path bounds and a free terminal height.
    enforce_height_bounds: bool = True
    enforce_terminal_height: bool = True
    # How the V and gamma state bounds enter the NLP. "spline_coefficients" (historical) bounds the
    # B-spline control coefficients (sufficient, conservative); "sampled_path" bounds V(t), gamma(t) at
    # every NLP physical point and in the dense verification (lifted transcription only). The gamma
    # range is PhysicsConfig.gamma_min_deg/gamma_max_deg; the speed range is [minimum_speed_mps, maximum_speed_mps].
    state_bound_mode: str = "spline_coefficients"
    maximum_speed_mps: float = 25.0
    # Declared motion range (2026-11-05 task; lifted transcription, sampled at every NLP physical point and in
    # the dense verification). None = not imposed (historical default). These are task assumptions written in
    # the run config, not validated airframe limits: theta = gamma + alpha (continuous, not wrapped), |q|, alpha.
    theta_min_deg: float | None = None
    theta_max_deg: float | None = None
    q_max_degps: float | None = None
    alpha_min_deg: float | None = None
    alpha_max_deg: float | None = None
    # Declared NLP-only tightening of the elevator command and actual-rate rows (lifted transcription). The
    # original table's slope jump at a breakpoint makes delta_dot and delta_c = delta + tau_e delta_dot jump
    # between NLP nodes; the margin keeps those one-sided values inside the original bounds. Verification
    # always uses the original bounds. 0 = historical rows.
    elevator_command_margin_deg: float = 0.0
    elevator_rate_margin_degps: float = 0.0
    thrust_command_margin_N: float = 0.0
    # Declared cumulative pitch rotation budget integral |q| dt <= pitch_variation_max_deg (task condition, not an
    # airframe limit; None = not imposed). The NLP uses sqrt(q^2 + eps^2) with eps = pitch_variation_smooth_degps
    # and the trapezoid rule over the NLP physical points; verification integrates the true |q| densely.
    pitch_variation_max_deg: float | None = None
    pitch_variation_smooth_degps: float = 0.1
    restart_seed: int = 0
    terminal_px_min_m: float = 1.0
    max_iter: int = 60
    ftol: float = 1e-5
    max_exchange_rounds: int = 3
    exchange_dense_count: int = 17
    exchange_boundary_count: int = 12
    exchange_time_refinement_rounds: int = 2
    dense_physical_grid_count: int = 0
    demand_mu: float = 1.0
    feasibility_tolerance: float = 1e-6
    continuous_residual_tolerance: float = 5e-3
    # Retained so older config files can still be parsed. The primary
    # objective never applies these mixed-unit regularization weights.
    objective_time_weight: float = 1.0
    objective_ell_weight: float = 0.01
    objective_jerk_weight: float = 0.005
    secondary_objective_kind: str = "none"
    primary_time_tolerance_s: float | None = None
    primary_height_drop_tolerance_m: float | None = None
    primary_height_integral_tolerance_m2s: float | None = None
    height_integral_order: int = 12
    height_integral_scale_m2s: float = 100.0
    height_integral_weight: float = 1.0
    #: w of objective_kind="time_plus_weighted_height_integral", J' = Tf + w*Jh, in s/(m^2 s) = 1/m^2.
    #: Unused by every other objective.
    time_height_weight: float = 1.0
    reserve_radius_profile: Mapping[str, Any] | None = None
    initial_guess_jitter: float = 0.0
    initialization_kind: str = "same_height"
    parameterization: str = "hermite_nodes"
    spline_intervals: int = 12
    W: tuple[tuple[float, float], tuple[float, float]] = ((1.0, 0.0), (0.0, 1.0))
    include_interior_witnesses: bool = True
    reserve_mode: str = "demand"
    feasibility_recovery: bool = False
    feasibility_max_iter: int = 12
    feasibility_ftol: float = 1e-10
    #: Local NLP solver selected through ``src.solvers.registry``.
    #: One of SLSQP (default), SQP, IPOPT, SNOPT.  Gated backends require a
    #: usable runtime (see solvers.registry).
    solver: str = "SLSQP"

    def __post_init__(self) -> None:
        """校验 OCP 配置并兼容零储备条件的历史输入别名。"""
        normalized_mode = _MODE_INPUT_ALIASES.get(str(self.mode).strip().upper(), str(self.mode).strip())
        object.__setattr__(self, "mode", normalized_mode)
        if normalized_mode in {"R-ball", "PR", "R-demand"}:
            profile_payload = self.reserve_radius_profile
            profile_is_zero = False
            if profile_payload is not None:
                profile = ReserveRadiusProfile.from_dict(profile_payload)
                profile_is_zero = profile.base_radius == 0.0 and all(amplitude == 0.0 for _, _, amplitude in profile.windows)
            if profile_is_zero or (profile_payload is None and float(self.demand_mu) == 0.0):
                normalized_mode = "zero_reserve"
                object.__setattr__(self, "mode", normalized_mode)
        try:
            canonical_method(self.solver)
        except Exception as error:  # pragma: no cover - defensive
            raise ValueError(f"invalid solver setting {self.solver!r}") from error
        if str(self.direction) not in {"forward", "backward"}:
            raise ValueError("direction must be forward or backward")
        if str(self.mode) not in {"zero_reserve", "center_feasible", "R-ball", "PR", "R-demand"}:
            raise ValueError("mode must be zero_reserve, center_feasible, R-ball, PR, or R-demand")
        if str(self.objective_kind) not in OBJECTIVE_UNITS:
            raise ValueError(f"objective_kind must be one of {tuple(OBJECTIVE_UNITS)}")
        if int(self.height_integral_order) != self.height_integral_order or self.height_integral_order < 2:
            raise ValueError("height integral order must be an integer >= 2")
        for name in ("height_integral_scale_m2s", "height_integral_weight"):
            if not math.isfinite(float(getattr(self, name))) or float(getattr(self, name)) <= 0:
                raise ValueError(f"{name} must be positive and finite")
        if not math.isfinite(float(self.time_height_weight)) or float(self.time_height_weight) < 0:
            raise ValueError("time_height_weight must be nonnegative and finite")
        if self.reserve_radius_profile is not None:
            ReserveRadiusProfile.from_dict(self.reserve_radius_profile)
        if str(self.parameterization) not in {"hermite_nodes", "flat_spline"}:
            raise ValueError("parameterization must be hermite_nodes or flat_spline")
        flat_spline_decision_count(self.spline_intervals)
        if int(self.feasibility_max_iter) < 1 or not math.isfinite(float(self.feasibility_ftol)) or float(self.feasibility_ftol) <= 0.0:
            raise ValueError("feasibility recovery budget and tolerance must be positive")
        if int(self.mesh_points) < 3:
            raise ValueError("mesh_points must be at least three")
        if not (0.0 < float(self.tf_min_s) < float(self.tf_max_s)):
            raise ValueError("time bounds must be positive and ordered")
        if self.fixed_transition_time_s is not None and not (float(self.tf_min_s) <= float(self.fixed_transition_time_s) <= float(self.tf_max_s)):
            raise ValueError("fixed transition time must lie within the configured time bounds")
        if str(self.state_bound_mode) not in {"spline_coefficients", "sampled_path"}:
            raise ValueError("state_bound_mode must be spline_coefficients or sampled_path")
        for lo, hi in (("theta_min_deg", "theta_max_deg"), ("alpha_min_deg", "alpha_max_deg")):
            a, b = getattr(self, lo), getattr(self, hi)
            if a is not None and b is not None and not float(a) < float(b):
                raise ValueError(f"{lo} must be below {hi}")
        if self.q_max_degps is not None and not float(self.q_max_degps) > 0:
            raise ValueError("q_max_degps must be positive")
        if not 0.0 <= float(self.elevator_command_margin_deg) < 10.0 or not 0.0 <= float(self.elevator_rate_margin_degps) < 100.0:
            raise ValueError("elevator margins must be nonnegative and small")
        if not 0.0 <= float(self.thrust_command_margin_N) < 5.0:
            raise ValueError("thrust_command_margin_N must be nonnegative and small")
        if self.pitch_variation_max_deg is not None and not float(self.pitch_variation_max_deg) > 0:
            raise ValueError("pitch_variation_max_deg must be positive")
        if not float(self.pitch_variation_smooth_degps) > 0:
            raise ValueError("pitch_variation_smooth_degps must be positive")
        if self.terminal_height_target_m is not None and not math.isfinite(float(self.terminal_height_target_m)):
            raise ValueError("terminal_height_target_m must be finite when set")
        for name in ("enforce_height_bounds", "enforce_terminal_height"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be bool")
        if self.enforce_height_bounds and float(self.minimum_height_m) > float(self.initial_height_m):
            raise ValueError("minimum height must not exceed the initial height")
        if str(self.secondary_objective_kind) not in {"none", "minimum_jerk", "minimum_snap"}:
            raise ValueError("secondary_objective_kind must be none, minimum_jerk, or minimum_snap")
        for name in ("primary_time_tolerance_s", "primary_height_drop_tolerance_m", "primary_height_integral_tolerance_m2s"):
            value = getattr(self, name)
            if value is not None and (not math.isfinite(float(value)) or float(value) < 0.0):
                raise ValueError(f"{name} must be nonnegative and finite")
        if self.secondary_objective_kind != "none":
            tolerance = self.primary_tolerance
            if tolerance is None:
                raise ValueError("secondary objective requires an explicit tolerance in the primary objective's units")

    @property
    def primary_tolerance(self) -> float | None:
        """返回当前主目标对应的二阶段优化容差；未设置时禁止二阶段目标。"""
        return {
            "shortest_time": self.primary_time_tolerance_s,
            "minimum_max_height_drop": self.primary_height_drop_tolerance_m,
            "minimum_height_deviation_integral": self.primary_height_integral_tolerance_m2s,
            "time_plus_weighted_height_integral": self.primary_time_tolerance_s,
        }[self.objective_kind]

    @property
    def minimum_height_limit_m(self) -> float | None:
        """Height floor, or None when height path bounds are disabled."""
        return float(self.minimum_height_m) if self.enforce_height_bounds else None

    @property
    def maximum_height_limit_m(self) -> float | None:
        """Height ceiling h_0 + maximum climb, or None when the ceiling or all height bounds are disabled."""
        if not self.enforce_height_bounds or self.maximum_climb_m is None:
            return None
        return float(self.initial_height_m + self.maximum_climb_m)

    @property
    def primary_solver_factor(self) -> float:
        """返回 NLP 内部目标缩放系数；报告值仍按物理单位恢复。"""
        return self.height_integral_weight / self.height_integral_scale_m2s if self.objective_kind == "minimum_height_deviation_integral" else 1.0

    def to_dict(self) -> dict[str, Any]:
        """导出规范化 OCP 配置，序列化储备轮廓、方向、目标和求解器。"""
        return {
            "direction": self.direction,
            "mode": display_mode_label(self.mode),
            "objective_kind": self.objective_kind,
            "mesh_points": int(self.mesh_points),
            "initial_time_s": float(self.initial_time_s),
            "fixed_transition_time_s": None if self.fixed_transition_time_s is None else float(self.fixed_transition_time_s),
            "tf_min_s": float(self.tf_min_s),
            "tf_max_s": float(self.tf_max_s),
            "initial_height_m": float(self.initial_height_m),
            "minimum_height_m": float(self.minimum_height_m),
            "maximum_climb_m": None if self.maximum_climb_m is None else float(self.maximum_climb_m),
            "enforce_height_bounds": bool(self.enforce_height_bounds),
            "enforce_terminal_height": bool(self.enforce_terminal_height),
            "terminal_height_target_m": None if self.terminal_height_target_m is None else float(self.terminal_height_target_m),
            "state_bound_mode": str(self.state_bound_mode),
            "maximum_speed_mps": float(self.maximum_speed_mps),
            "theta_min_deg": None if self.theta_min_deg is None else float(self.theta_min_deg),
            "theta_max_deg": None if self.theta_max_deg is None else float(self.theta_max_deg),
            "q_max_degps": None if self.q_max_degps is None else float(self.q_max_degps),
            "alpha_min_deg": None if self.alpha_min_deg is None else float(self.alpha_min_deg),
            "alpha_max_deg": None if self.alpha_max_deg is None else float(self.alpha_max_deg),
            "elevator_command_margin_deg": float(self.elevator_command_margin_deg),
            "elevator_rate_margin_degps": float(self.elevator_rate_margin_degps),
            "thrust_command_margin_N": float(self.thrust_command_margin_N),
            "pitch_variation_max_deg": None if self.pitch_variation_max_deg is None else float(self.pitch_variation_max_deg),
            "pitch_variation_smooth_degps": float(self.pitch_variation_smooth_degps),
            "restart_seed": int(self.restart_seed),
            "terminal_px_min_m": float(self.terminal_px_min_m),
            "max_iter": int(self.max_iter),
            "ftol": float(self.ftol),
            "max_exchange_rounds": int(self.max_exchange_rounds),
            "exchange_dense_count": int(self.exchange_dense_count),
            "exchange_boundary_count": int(self.exchange_boundary_count),
            "exchange_time_refinement_rounds": int(self.exchange_time_refinement_rounds),
            "dense_physical_grid_count": int(self.dense_physical_grid_count),
            "demand_mu": float(self.demand_mu),
            "feasibility_tolerance": float(self.feasibility_tolerance),
            "continuous_residual_tolerance": float(self.continuous_residual_tolerance),
            "objective_time_weight": float(self.objective_time_weight),
            "objective_ell_weight": float(self.objective_ell_weight),
            "objective_jerk_weight": float(self.objective_jerk_weight),
            "secondary_objective_kind": str(self.secondary_objective_kind),
            "primary_time_tolerance_s": self.primary_time_tolerance_s,
            "primary_height_drop_tolerance_m": self.primary_height_drop_tolerance_m,
            "primary_height_integral_tolerance_m2s": self.primary_height_integral_tolerance_m2s,
            "height_integral_order": int(self.height_integral_order),
            "height_integral_scale_m2s": float(self.height_integral_scale_m2s),
            "height_integral_weight": float(self.height_integral_weight),
            "time_height_weight": float(self.time_height_weight),
            "reserve_radius_profile": None if self.reserve_radius_profile is None else ReserveRadiusProfile.from_dict(self.reserve_radius_profile).to_dict(),
            "initial_guess_jitter": float(self.initial_guess_jitter),
            "initialization_kind": str(self.initialization_kind),
            "parameterization": str(self.parameterization),
            "spline_intervals": int(self.spline_intervals),
            "W": np.asarray(self.W, dtype=float).tolist(),
            "include_interior_witnesses": bool(self.include_interior_witnesses),
            "reserve_mode": self.reserve_mode,
            "feasibility_recovery": bool(self.feasibility_recovery),
            "feasibility_max_iter": int(self.feasibility_max_iter),
            "feasibility_ftol": float(self.feasibility_ftol),
            "solver": str(self.solver),
        }


@dataclass
class OCPResult:
    """Solver output plus independent evidence and failure labels."""

    direction: str
    mode: str
    status: str
    objective: float | None
    solver_message: str
    solver_success: bool
    solver_iterations: int | None
    reference: ReferencePath | None
    exchange_history: list[dict[str, Any]] = field(default_factory=list)
    separation: SeparationResult | None = None
    audit: dict[str, Any] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)
    decision_vector: np.ndarray | None = None

    @property
    def success(self) -> bool:
        """仅当求解成功、参考有效且独立审计通过时返回真。"""
        return bool(self.status == "success" and self.solver_success and self.reference is not None and self.reference.success and bool(self.audit.get("passed", False)))

    def to_dict(self, *, include_points: bool = False) -> dict[str, Any]:
        """导出 OCP 候选、独立审计、交换历史、状态标签和求解诊断。"""
        return {
            "schema_version": "dr-tailsitter-ocp-v1",
            "direction": self.direction,
            "mode": display_mode_label(self.mode),
            "status": self.status,
            "success": self.success,
            "objective": self.objective,
            "solver_message": self.solver_message,
            "solver_success": bool(self.solver_success),
            "solver_iterations": self.solver_iterations,
            "reference": None if self.reference is None else self.reference.to_dict(include_points=include_points),
            "exchange_history": list(self.exchange_history),
            "separation": None if self.separation is None else self.separation.to_dict(),
            "audit": dict(self.audit),
            "diagnostics": dict(self.diagnostics),
            "decision_vector": None if self.decision_vector is None else {"size": int(self.decision_vector.size)},
        }
