# ============================================================================
# 中文注释： 局部常机动能力查询：能力点/网格/切片（A0 截面）。
# ============================================================================

"""Local constant-maneuver capability queries for paper one."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from dr_tailsitter.aircraft.physics import PhysicsAdapter, PhysicsQuery


def query_anchor(query: PhysicsQuery, previous: Any = None) -> Any:
    """物理违反仍沿用有效逆分支；未知查询不触发另一根重选。"""
    if getattr(query, "model_valid", False) and callable(getattr(query.result, "anchor", None)):
        return query.result.anchor()
    return previous


def constant_on_branch(physics: PhysicsAdapter, y: np.ndarray, a: np.ndarray, anchor: Any = None) -> PhysicsQuery:
    """同一正则分支上的常机动查询，无锚点时使用确定的初始根。"""
    if anchor is None:
        return physics.constant(y, a)
    return physics.constant(y, a, branch_anchor=anchor)


# ---------------------------------------------------------------------------
# Constant-maneuver classification and first-exit radius (moved unchanged from
# the 2026-10-26 maneuver-capability study and the E1-E7 pointwise query).
# ---------------------------------------------------------------------------

CODES = {'feasible': 1, 'infeasible': 0, 'unknown': 2, 'out_of_domain': 3}
BINDING = ['', 'thrust_lower', 'thrust_upper', 'thrust_command_lower', 'thrust_command_upper',
           'elevator_lower', 'elevator_upper', 'elevator_command_lower', 'elevator_command_upper',
           'elevator_rate', 'elevator_authority', 'other']
E1_CODES = {'pass': 1, 'violation': 0, 'unknown': 2, 'initial_out_of_model': 3}


def pointwise_label(physics, y, a) -> dict:
    """Pointwise query label: pass / violation / unknown / initial_out_of_model, with the binding constraint.

    Elevator-authority and NaN cases are "unknown" here; classify() separates them.
    """
    from dr_tailsitter.capability.correction import physical_margin
    if y[0] < physics.params.minimum_speed_mps or abs(y[1]) > math.pi/2:
        return dict(label='initial_out_of_model', margin=None, active=None)
    try:
        q = physics.constant(y, a)
        m, active, raw = physical_margin(physics, q)
        label = 'pass' if math.isfinite(m) and m >= -1e-10 else 'violation' if math.isfinite(m) else 'unknown'
        return dict(label=label, margin=m, active=active, raw=raw)
    except (ValueError, FloatingPointError, RuntimeError) as exc:
        return dict(label='unknown', reason=str(exc), margin=None)


def classify(physics, y, a):
    """(code, binding index, signed normalized margin, pointwise code) of the constant maneuver a at state y.

    feasible: valid inverse and every constraint satisfied. infeasible: a violated finite constraint, an
    elevator moment outside the table (authority), or negative thrust. unknown: no valid regular inverse,
    or NaN constraints without either cause.
    """
    from dr_tailsitter.capability.correction import margin_from_physical_values, physical_constraint_values
    if y[0] < physics.params.minimum_speed_mps or abs(y[1]) > math.pi/2+1e-12:
        return CODES['out_of_domain'], 0, math.nan, E1_CODES['initial_out_of_model']
    try:
        q = physics.constant([float(y[0]), float(y[1])], [float(a[0]), float(a[1])])
        if not q.model_valid:
            return CODES['unknown'], 0, math.nan, E1_CODES['unknown']
        raw = physical_constraint_values(physics, q)
    except (ValueError, FloatingPointError, RuntimeError):
        return CODES['unknown'], 0, math.nan, E1_CODES['unknown']
    alloc = raw.get('allocation_residual', -1.)
    finite = {k: v for k, v in raw.items() if k != 'allocation_residual' and math.isfinite(v)}
    has_nan = len(finite) < len([k for k in raw if k != 'allocation_residual'])
    m, active = margin_from_physical_values(physics.config, finite) if finite else (math.nan, None)
    e1 = E1_CODES['unknown'] if has_nan or not math.isfinite(alloc) or alloc > 0 else (
        E1_CODES['pass'] if m >= -1e-10 else E1_CODES['violation'])
    if math.isfinite(m) and m < -1e-10:
        return CODES['infeasible'], BINDING.index(active) if active in BINDING else BINDING.index('other'), m, e1
    if alloc > 0:
        return CODES['infeasible'], BINDING.index('elevator_authority'), math.nan, e1
    if has_nan:
        return CODES['unknown'], 0, math.nan, e1
    return CODES['feasible'], BINDING.index(active) if active in BINDING else 0, m, e1


def first_exit_radius(physics, y, a0, d, *, step=.025, max_radius=1., bisections=12):
    """First non-feasible radius from a0 along unit direction d (radial steps, then bisection).

    Returns (radius, exit code); exit code -1 means still feasible at max_radius (right-censored).
    """
    prev = 0.
    for r in np.arange(step, max_radius+1e-9, step):
        code = classify(physics, y, a0+r*d)[0]
        if code != CODES['feasible']:
            lo, hi, exit_code = prev, r, code
            for _ in range(bisections):
                mid = .5*(lo+hi)
                c = classify(physics, y, a0+mid*d)[0]
                if c == CODES['feasible']:
                    lo = mid
                else:
                    hi, exit_code = mid, c
            return lo, exit_code
        prev = r
    return max_radius, -1


def section_axes(a0, *, half_width=1., margin=1.2, per_g=100):
    """(n_x, n_z) axes covering [-half_width, half_width] g and the reference maneuver +- margin g, 1/per_g spacing."""
    lo = np.floor(np.minimum(-half_width, np.asarray(a0)-margin)*per_g)/per_g
    hi = np.ceil(np.maximum(half_width, np.asarray(a0)+margin)*per_g)/per_g
    return [np.round(np.arange(lo[i], hi[i]+1e-9, 1/per_g), 4) for i in range(2)]

