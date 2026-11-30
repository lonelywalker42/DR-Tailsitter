# ============================================================================
# 中文注释： 物理高度偏离积分目标（与网格无关）。
# ============================================================================

"""Physical height-deviation integrals, independent of the constraint mesh.

The quadrature is in phase and the outer factor is physical duration.  No
duration, jerk or snap penalty is added to this objective.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Any, Callable

import numpy as np

OBJECTIVE_UNITS = {
    "shortest_time": "s",
    "minimum_max_height_drop": "m",
    "minimum_height_deviation_integral": "m^2 s",
    # J' = Tf + w Jh with w in s/(m^2 s) = 1/m^2 (OCPConfig.time_height_weight).
    "time_plus_weighted_height_integral": "s",
}


@lru_cache(maxsize=32)
def phase_quadrature(intervals: int, order: int) -> tuple[np.ndarray, np.ndarray]:
    """在归一化相位区间上生成分段 Gauss–Legendre 节点和权重。"""
    if int(intervals) != intervals or intervals < 1 or int(order) != order or order < 2:
        raise ValueError("quadrature intervals/order must be positive integers (order >= 2)")
    nodes, weights = np.polynomial.legendre.leggauss(int(order))
    left = np.arange(int(intervals), dtype=float) / intervals
    half = 0.5 / intervals
    phase = left[:, None] + half * (1.0 + nodes[None, :])
    mass = np.broadcast_to(half * weights, phase.shape).copy()
    phase.setflags(write=False)
    mass.setflags(write=False)
    return phase, mass


def integrate_height_function(
    height: Callable[[np.ndarray], np.ndarray], duration_s: float,
    initial_height_m: float, *, intervals: int = 12, order: int = 12,
) -> float:
    """直接对物理时间高度偏差平方积分，用于解析参考和独立数值核对。"""
    if not np.isfinite(duration_s) or duration_s <= 0:
        raise ValueError("duration must be positive and finite")
    phase, mass = phase_quadrature(intervals, order)
    delta = np.asarray(height(duration_s * phase), dtype=float) - initial_height_m
    return float(duration_s * np.sum(mass * delta**2))


@lru_cache(maxsize=16)
def _spline_height_kernel(intervals: int, order: int, position_order: int) -> tuple[Any, ...]:
    """缓存高度积分所需的目标节点、部分区间节点及样条基矩阵。"""
    from dr_tailsitter.reference.flat_spline import basis_matrix

    phase, mass = phase_quadrature(intervals, order)
    pos_phase, pos_mass = phase_quadrature(intervals, position_order)
    left = np.arange(intervals, dtype=float) / intervals
    pnodes, pweights = np.polynomial.legendre.leggauss(position_order)
    half = 0.5 * (phase - left[:, None])
    partial_phase = left[:, None, None] + half[:, :, None] * (1.0 + pnodes)
    partial_mass = half[:, :, None] * pweights
    full_basis = basis_matrix(pos_phase, interval_count=intervals)
    partial_basis = basis_matrix(partial_phase, interval_count=intervals)
    return phase, mass, pos_mass, full_basis, partial_mass, partial_basis


def spline_height_integral(path: Any, *, order: int = 12, position_order: int = 20) -> tuple[float, np.ndarray, dict[str, Any]]:
    """计算 J_h=∫₀ᵀ[H(t)-H(0)]²dt 及其对完整决策向量的解析梯度。

    返回的积分使用连续平坦样条的位置积分和分段 Gauss–Legendre 求积。

    H-H0 = T int_0^s V sin(gamma) ds.  Prefix and partial-span integrals use
    the same Gauss rule as FlatSplineTrajectory's continuous position source.
    The time derivative is 3*T^2*dT/dq*int I(s)^2 ds, including both the
    outer time measure and the position's time scaling.
    """
    from dr_tailsitter.reference.flat_spline import (
        endpoint_elimination, VELOCITY_FREE_SCALE, GAMMA_FREE_SCALE,
        TIME_DECISION_SCALE,
    )

    phase, mass, full_mass, full_basis, partial_mass, partial_basis = _spline_height_kernel(
        path.interval_count, int(order), int(position_order),
    )
    vc, gc = path.coefficients
    null = endpoint_elimination(path.direction, interval_count=path.interval_count)[2]

    def integrand(basis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """计算 V sin(gamma) 积分核及其对自由样条系数的导数。"""
        v, gamma = basis @ vc, basis @ gc
        reduced = basis @ null
        values = v * np.sin(gamma)
        derivatives = np.concatenate((
            reduced * (VELOCITY_FREE_SCALE * np.sin(gamma))[..., None],
            reduced * (GAMMA_FREE_SCALE * v * np.cos(gamma))[..., None],
        ), axis=-1)
        return values, derivatives

    full, full_jac = integrand(full_basis)
    increments = np.sum(full_mass * full, axis=1)
    increment_jac = np.sum(full_mass[..., None] * full_jac, axis=1)
    prefix = np.r_[0.0, np.cumsum(increments)[:-1]]
    prefix_jac = np.vstack((np.zeros(path.free_count), np.cumsum(increment_jac, axis=0)[:-1]))
    partial, partial_jac = integrand(partial_basis)
    ih = prefix[:, None] + np.sum(partial_mass * partial, axis=2)
    ih_jac = prefix_jac[:, None, :] + np.sum(partial_mass[..., None] * partial_jac, axis=2)
    phase_integral = float(np.sum(mass * ih**2))
    duration = path.duration_s
    value = duration**3 * phase_integral
    gradient = np.zeros(path.decision.size)
    gradient[:path.free_count] = 2.0 * duration**3 * np.sum((mass * ih)[..., None] * ih_jac, axis=(0, 1))
    gradient[path.time_index] = 3.0 * duration**2 * TIME_DECISION_SCALE * phase_integral
    report = {
        "method": "spanwise_Gauss_Legendre", "order": int(order),
        "position_order": int(position_order), "span_count": path.interval_count,
        "objective_node_count": int(phase.size), "J_h_m2s": float(value),
        "T_s": float(duration), "rms_height_deviation_m": float(np.sqrt(value / duration)),
        "formula": "T * integral_0^1 (H(s)-H(0))^2 ds",
        "time_gradient_includes_position_scaling": True,
        "drop_coordinate_gradient": 0.0,
    }
    return float(value), gradient, report


def reference_height_integral(reference: Any, *, order: int = 16) -> dict[str, Any]:
    """通过保存参考的连续接口独立复算 J_h、RMS 高度偏差和最大高度变化。"""
    spans = reference.continuous_flat_path.interval_count if reference.continuous_flat_path is not None else len(reference.times_s) - 1
    phase, mass = phase_quadrature(spans, int(order))
    samples = reference.samples_at_times(reference.times_s[0] + phase.ravel() * reference.Tf_s, include_inverse=False)
    initial = float(reference.at_time(float(reference.times_s[0]), include_inverse=False)["h_m"])
    delta = np.asarray([float(row["h_m"]) - initial for row in samples]).reshape(phase.shape)
    value = float(reference.Tf_s * np.sum(mass * delta**2))
    extrema = np.linspace(0.0, 1.0, max(257, spans * 8 + 1)) * reference.Tf_s
    if reference.continuous_flat_path is not None:
        extrema = np.unique(np.r_[extrema, reference.continuous_flat_path.height_extrema_times()])
    heights = np.asarray([row["h_m"] for row in reference.samples_at_times(extrema, include_inverse=False)]) - initial
    return {
        "J_h_m2s": value, "T_s": float(reference.Tf_s),
        "rms_height_deviation_m": float(np.sqrt(value / reference.Tf_s)),
        "max_abs_height_deviation_m": float(np.max(np.abs(heights))),
        "maximum_height_drop_m": float(max(0.0, -np.min(heights))),
        "method": "independent_reference_spanwise_Gauss_Legendre", "order": int(order),
        "node_count": int(phase.size),
    }
