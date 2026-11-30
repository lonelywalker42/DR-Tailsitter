# ============================================================================
# 中文注释： 纵向动力学：规划/执行标称右端、作动分配与饱和/约束。
# ============================================================================

"""Shared planning and execution dynamics for the methodology implementation."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from dr_tailsitter.aircraft.parameters import AeroData, ModelParameters, coefficient_values


def _vec(value: Any, size: int, name: str) -> np.ndarray:
    """将输入校验为指定长度的有限浮点向量。"""
    result = np.asarray(value, dtype=float).reshape(-1)
    if result.size != size:
        raise ValueError(f"{name} must contain {size} values")
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be finite")
    return result


def aero_forces(
    V: float,
    alpha: float,
    params: ModelParameters,
    aero: AeroData,
) -> dict[str, float]:
    """计算气动力、力矩、空速导数及所需阶次的攻角导数。"""

    if not math.isfinite(V) or V <= 0.0:
        raise ValueError("the polar aerodynamic model requires V > 0")
    coeff = coefficient_values(alpha, aero)
    qbar = 0.5 * params.rho * V**2
    scale = qbar * params.S
    return {
        "D_N": scale * coeff["cD_0"],
        "L_N": scale * coeff["cL_0"],
        "Ma_Nm": scale * params.c * coeff["cm_0"],
        "D_V_Nps": params.rho * V * params.S * coeff["cD_0"],
        "L_V_Nps": params.rho * V * params.S * coeff["cL_0"],
        "Ma_V_Nmps": params.rho * V * params.S * params.c * coeff["cm_0"],
        "D_alpha_N": scale * coeff["cD_1"],
        "L_alpha_N": scale * coeff["cL_1"],
        "Ma_alpha_Nm": scale * params.c * coeff["cm_1"],
        "D_alpha2_N": scale * coeff["cD_2"],
        "L_alpha2_N": scale * coeff["cL_2"],
        "Ma_alpha2_Nm": scale * params.c * coeff["cm_2"],
        "Ma_alpha3_Nm": scale * params.c * coeff["cm_3"],
        "qbar_Pa": qbar,
    }


def planning_rhs(
    state: np.ndarray,
    control: np.ndarray,
    params: ModelParameters,
    aero: AeroData,
) -> np.ndarray:
    """计算无执行器状态的四维纵向标称动力学右端。"""

    x = _vec(state, 4, "planning state")
    u = _vec(control, 2, "planning generalized input")
    V, gamma, theta, q = map(float, x)
    thrust, tau = map(float, u)
    alpha = theta - gamma
    forces = aero_forces(V, alpha, params, aero)
    Vdot = (
        thrust * math.cos(alpha)
        - forces["D_N"]
        - params.m * params.g * math.sin(gamma)
    ) / params.m
    gammadot = (
        thrust * math.sin(alpha)
        + forces["L_N"]
        - params.m * params.g * math.cos(gamma)
    ) / (params.m * V)
    qdot = (forces["Ma_Nm"] + tau) / params.Jy
    return np.array([Vdot, gammadot, q, qdot], dtype=float)


def slipstream_speed(
    thrust: float,
    V: float,
    alpha: float,
    params: ModelParameters,
) -> tuple[float, float]:
    """计算合成滑流速度及舵面力矩分配所用的效能系数。"""

    if not math.isfinite(thrust) or thrust < 0.0:
        raise ValueError("combined slipstream requires nonnegative thrust")
    if not math.isfinite(V) or V <= 0.0:
        raise ValueError("combined slipstream requires V > 0")
    induced = math.sqrt(thrust / (2.0 * params.rho * params.prop_area_m2))
    effective = V * math.cos(alpha) + induced
    B = 0.5 * params.rho * params.S * params.c * effective**2
    return effective, B


def cdelta_value_and_slope(
    delta_rad: float,
    aero: AeroData,
) -> tuple[float, float]:
    """查询气动数据中的分段线性舵效曲线及当前局部斜率。"""

    delta = float(delta_rad)
    if not math.isfinite(delta):
        raise ValueError("delta must be finite")
    grid = aero.elevator_rad
    values = aero.dcm
    if delta < grid[0] or delta > grid[-1]:
        raise ValueError("delta is outside the declared actuator table")
    index = int(np.searchsorted(grid, delta, side="right") - 1)
    index = min(max(index, 0), grid.size - 2)
    slope = float((values[index + 1] - values[index]) / (grid[index + 1] - grid[index]))
    value = float(np.interp(delta, grid, values))
    return value, slope


def allocate_tau(
    tau: float,
    thrust: float,
    V: float,
    alpha: float,
    params: ModelParameters,
    aero: AeroData,
) -> dict[str, float | bool | str]:
    """不外推地反解舵面力矩，并返回可分配能力及残差诊断。"""

    effective, B = slipstream_speed(thrust, V, alpha, params)
    if not math.isfinite(B) or B <= 0.0:
        return {
            "valid": False,
            "reason": "zero_control_effectiveness",
            "delta_rad": math.nan,
            "tau_achieved_Nm": 0.0,
            "residual_Nm": abs(float(tau)),
            "B_Nm": B,
            "effective_slipstream_mps": effective,
            "capacity_lower_Nm": 0.0,
            "capacity_upper_Nm": 0.0,
        }
    cmin = float(aero.dcm[0])
    cmax = float(aero.dcm[-1])
    lower = B * cmin
    upper = B * cmax
    target = float(tau) / B
    if target < cmin or target > cmax:
        achieved = lower if target < cmin else upper
        return {
            "valid": False,
            "reason": "requested_moment_outside_dcm_range",
            "delta_rad": math.nan,
            "tau_achieved_Nm": achieved,
            "residual_Nm": abs(float(tau) - achieved),
            "B_Nm": B,
            "effective_slipstream_mps": effective,
            "capacity_lower_Nm": lower,
            "capacity_upper_Nm": upper,
        }
    delta = float(np.interp(target, aero.dcm, aero.elevator_rad))
    cvalue, _ = cdelta_value_and_slope(delta, aero)
    achieved = B * cvalue
    residual = abs(achieved - float(tau))
    return {
        "valid": bool(residual <= 1e-8),
        "reason": "ok" if residual <= 1e-8 else "allocation_interpolation_residual",
        "delta_rad": delta,
        "tau_achieved_Nm": achieved,
        "residual_Nm": residual,
        "B_Nm": B,
        "effective_slipstream_mps": effective,
        "capacity_lower_Nm": lower,
        "capacity_upper_Nm": upper,
    }


def _sat_rate(value: float, limit: float) -> float:

    """按对称变化率上限饱和标量命令变化率。"""
    if math.isinf(limit):
        return float(value)
    return float(np.clip(value, -limit, limit))


def saturate_command(command: np.ndarray, params: ModelParameters) -> np.ndarray:
    """将原始执行命令限制到 V1 声明的推力与舵偏范围。

    This is an actuator model operation, not a state or speed clamp.  The
    inverse constraints still reject a lifted reference whose command itself
    is outside this range, because that reference cannot realize the planned
    derivative exactly.
    """

    u = _vec(command, 2, "execution command")
    return np.array(
        [
            np.clip(u[0], params.thrust_min_N, params.thrust_max_N),
            np.clip(u[1], params.elevator_min_rad, params.elevator_max_rad),
        ],
        dtype=float,
    )


def execution_rhs(
    state: np.ndarray,
    command: np.ndarray,
    disturbance: np.ndarray | None,
    params: ModelParameters,
    aero: AeroData,
) -> np.ndarray:
    """计算包含实际推力、舵偏和执行器速率的六状态执行动力学。

    The state is (V, gamma, theta, q, T_a, delta_a), with delta_a in rad.
    The disturbance is (tangential acceleration, normal acceleration,
    pitch moment) and is added in those physical units.  Raw command inputs
    are physically saturated to the declared actuator-input range before
    actuator dynamics; lifted inverse references are separately constrained
    by ``constraint_values``.
    """

    x = _vec(state, 6, "execution state")
    u = _vec(command, 2, "execution command")
    d = np.zeros(3, dtype=float) if disturbance is None else _vec(disturbance, 3, "disturbance")
    V, gamma, theta, q, thrust, delta = map(float, x)
    thrust_command, delta_command = map(float, saturate_command(u, params))
    if V <= 0.0:
        raise ValueError("polar execution model requires V > 0")
    if thrust < 0.0:
        raise ValueError("execution thrust state must be nonnegative for slipstream model")
    alpha = theta - gamma
    forces = aero_forces(V, alpha, params, aero)
    cdelta, _ = cdelta_value_and_slope(delta, aero)
    _, B = slipstream_speed(thrust, V, alpha, params)
    control_moment = B * cdelta
    Vdot = (
        thrust * math.cos(alpha)
        - forces["D_N"]
        - params.m * params.g * math.sin(gamma)
    ) / params.m + d[0]
    gammadot = (
        thrust * math.sin(alpha)
        + forces["L_N"]
        - params.m * params.g * math.cos(gamma)
    ) / (params.m * V) + d[1] / V
    qdot = (forces["Ma_Nm"] + control_moment + d[2]) / params.Jy
    if params.actuator.tau_thrust_s == 0.0 or params.actuator.tau_elevator_s == 0.0:
        raise ValueError("no-lag actuator model: thrust/elevator are algebraic (equal to the commands); "
                         "use the four-state body dynamics")
    thrust_dot = _sat_rate(
        (thrust_command - thrust) / params.actuator.tau_thrust_s,
        params.actuator.thrust_rate_limit_Nps,
    )
    delta_dot = _sat_rate(
        (delta_command - delta) / params.actuator.tau_elevator_s,
        params.actuator.elevator_rate_limit_radps,
    )
    return np.array([Vdot, gammadot, q, qdot, thrust_dot, delta_dot], dtype=float)


def constraint_values(
    reconstructed: Any,
    params: ModelParameters,
    constraints: Any,
) -> dict[str, float]:
    r"""计算含实际输入、命令和速率限制的归一化约束残差 \(g_j\le0\)。

    There is no independent q-limit term.  Command bounds are included
    because the inverse reference uses eq:commandlift; closed-loop raw
    requests are separately passed through the physical command saturation.
    """

    values = {
        "thrust_lower": (constraints.thrust_min_N - reconstructed.thrust_N)
        / max(1.0, abs(constraints.thrust_max_N)),
        "thrust_upper": (reconstructed.thrust_N - constraints.thrust_max_N)
        / max(1.0, abs(constraints.thrust_max_N)),
        "elevator_lower": (constraints.elevator_min_rad - reconstructed.delta_e_rad)
        / max(1.0, abs(constraints.elevator_max_rad)),
        "elevator_upper": (reconstructed.delta_e_rad - constraints.elevator_max_rad)
        / max(1.0, abs(constraints.elevator_max_rad)),
        "thrust_command_lower": (
            constraints.command_thrust_min_N - reconstructed.thrust_command_N
        )
        / max(1.0, abs(constraints.command_thrust_max_N)),
        "thrust_command_upper": (
            reconstructed.thrust_command_N - constraints.command_thrust_max_N
        )
        / max(1.0, abs(constraints.command_thrust_max_N)),
        "elevator_command_lower": (
            constraints.command_elevator_min_rad - reconstructed.delta_command_rad
        )
        / max(1.0, abs(constraints.command_elevator_max_rad)),
        "elevator_command_upper": (
            reconstructed.delta_command_rad - constraints.command_elevator_max_rad
        )
        / max(1.0, abs(constraints.command_elevator_max_rad)),
    }
    if constraints.thrust_rate_limit_Nps is not None:
        values["thrust_rate"] = (
            abs(reconstructed.thrust_dot_Nps) / constraints.thrust_rate_limit_Nps - 1.0
        )
    if constraints.elevator_rate_limit_radps is not None:
        values["elevator_rate"] = (
            abs(reconstructed.delta_edot_radps) / constraints.elevator_rate_limit_radps - 1.0
        )
    if math.isfinite(float(reconstructed.allocation_residual_Nm)):
        residual = float(reconstructed.allocation_residual_Nm)
        # This is the round-trip residual of inverting and re-evaluating the
        # same piecewise-linear DCM table. Treat only values below a small
        # floating-point error bound as exact zero; keep the raw Nm residual
        # on InverseResult/diagnostics and retain the original 1e-8 Nm limit.
        torque_scale = max(1.0, abs(float(reconstructed.tau_Nm)))
        roundoff_floor = 32.0 * np.finfo(float).eps * torque_scale
        if residual <= roundoff_floor:
            residual = 0.0
        values["allocation_residual"] = float(residual / 1e-8 - 1.0)
    else:
        # The allocation map has no finite residual outside its physical
        # domain; keep that branch unavailable instead of inventing a
        # residual or silently accepting it.
        values["allocation_residual"] = math.inf
    return {key: float(value) for key, value in values.items()}
