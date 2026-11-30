"""Shallow-descent reference construction and inverse sample preparation."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

def smoothstep(x):
    x = np.clip(np.asarray(x, float), 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def derivatives(x, tau):
    """First three time derivatives of ``s(t/tau)`` for s = 3x^2 - 2x^3."""
    xr = np.clip(np.asarray(x, float) / tau, 0.0, 1.0)
    d1 = (6.0 * xr - 6.0 * xr ** 2) / tau
    d2 = (6.0 - 12.0 * xr) / tau ** 2
    d3 = np.full_like(xr, -12.0) / tau ** 3
    outside = np.asarray(x, float) >= tau
    for arr in (d1, d2, d3):
        arr[outside] = 0.0
    return d1, d2, d3


def build_profile(duration, *, v0=20.0, v1=16.0, gamma1_deg=-4.0, h0=50.0, count=1201):
    """Flat outputs (V, gamma) and their derivatives plus integrated position along the ramp."""
    g = 9.81
    times = np.linspace(0.0, duration, count)
    tau_v, tau_g = 0.30 * duration, 0.45 * duration
    v = v0 + (v1 - v0) * smoothstep(times / tau_v)
    gamma = math.radians(gamma1_deg) * smoothstep(times / tau_g)
    vd1, vd2, vd3 = derivatives(times, tau_v)
    gd1, gd2, gd3 = derivatives(times, tau_g)
    vd1, vd2, vd3 = (v1 - v0) * vd1, (v1 - v0) * vd2, (v1 - v0) * vd3
    gd1, gd2, gd3 = math.radians(gamma1_deg) * gd1, math.radians(gamma1_deg) * gd2, math.radians(gamma1_deg) * gd3
    nx, jx, kx = vd1 / g, vd2 / g, vd3 / g
    nz = v * gd1 / g
    jz = (vd1 * gd1 + v * gd2) / g
    kz = (vd2 * gd1 + 2.0 * vd1 * gd2 + v * gd3) / g
    dt = times[1] - times[0]
    px = np.concatenate(([0.0], np.cumsum((v * np.cos(gamma))[:-1] * dt)))
    h = h0 + np.concatenate(([0.0], np.cumsum((v * np.sin(gamma))[:-1] * dt)))
    z = np.column_stack((px, h, v, gamma, nx, nz, jx, jz, kx, kz))
    ell = np.zeros((times.size, 2))
    return times, z, ell


def solve_duration(physics, *, h_target, h0, v0, v1, gamma1_deg, count=401):
    """Bisection on the reference duration so that the integrated altitude reaches ``h_target``."""
    lo, hi = 8.0, 150.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        _, z, _ = build_profile(mid, v0=v0, v1=v1, gamma1_deg=gamma1_deg, h0=h0, count=count)
        if z[-1, 1] > h_target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def build_reference(physics, duration, *, v0, v1, gamma1_deg, h0, target_x, h_target, count=1201):
    """Continuous reference with complete inverse, shifted so the touchdown hits ``target_x``."""
    from dr_tailsitter.reference.path import build_reference_path

    times, z, ell = build_profile(duration, v0=v0, v1=v1, gamma1_deg=gamma1_deg, h0=h0, count=count)
    shift_x = float(target_x) - float(z[-1, 0])
    z = z.copy()
    z[:, 0] = z[:, 0] + shift_x
    h0_shift = float(h_target) - float(z[-1, 1])
    z[:, 1] = z[:, 1] + h0_shift
    reference = build_reference_path(times, z, ell, physics, direction="forward",
                                     planner_status="landing_reference", evaluate_inverse=True)
    return reference, times


def landing_table(reference, times):
    """Nominal execution states/commands from the continuous reference."""
    samples = reference.samples_at_times(times, include_inverse=True)
    keys = ("V_mps", "gamma_rad", "theta_rad", "q_radps", "thrust_N", "elevator_deg",
            "thrust_command_N", "elevator_command_deg", "px_m", "h_m")
    table = {k: np.array([s.get(k, np.nan) for s in samples], float) for k in keys}
    bad = np.zeros(times.size, bool)
    for key in keys:
        bad |= ~np.isfinite(table[key])
    bad |= table["thrust_N"] <= 0.0
    if not times.size:
        raise ValueError("landing reference has no samples")
    if bad.all():
        statuses = sorted({str(sample.get("inverse_status", "unknown")) for sample in samples})
        raise ValueError(
            f"landing reference has no valid inverse samples ({times.size} samples; "
            f"inverse statuses: {', '.join(statuses)}). Check the model configuration "
            "and install the opt extra if the implicit kernel is enabled."
        )
    if bad.any():
        good = ~bad
        for key in keys:
            table[key][bad] = np.interp(times[bad], times[good], table[key][good])
    states = np.column_stack((table["V_mps"], table["gamma_rad"], table["theta_rad"], table["q_radps"],
                              table["thrust_N"], np.deg2rad(table["elevator_deg"])))
    commands = np.column_stack((table["thrust_command_N"], np.deg2rad(table["elevator_command_deg"])))
    return table, states, commands, int(bad.sum())
