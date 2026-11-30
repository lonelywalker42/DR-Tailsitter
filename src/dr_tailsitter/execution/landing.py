"""Historical landing tracking policies. Their distinct coordinate/weight conventions are retained."""
from __future__ import annotations

import math
import numpy as np
from scipy.linalg import solve_discrete_are

def pointwise_gain(ad, bd, q, r):
    """Solve the discrete Riccati equation and return the feedback gain."""
    p_mat = solve_discrete_are(ad, bd, q, r)
    return np.linalg.solve(r + bd.T @ p_mat @ bd, bd.T @ p_mat @ ad)


def tvlqr_gains(physics, states, commands, *, ctrl_dt=0.02, q_scale=1.0, r_scale=0.01):
    """Discrete Riccati gains about the nominal trajectory (unit-normalised weights)."""
    from dr_tailsitter.execution.tvlqr import SX, SU, rhs_jacobians

    q = np.diag(1.0 / SX ** 2) * q_scale
    r = np.diag(1.0 / SU ** 2) * r_scale
    gains = []
    for state, command in zip(states, commands):
        jac_a, jac_b = rhs_jacobians(state, command, physics)
        ad = np.eye(6) + jac_a * ctrl_dt
        bd = jac_b * ctrl_dt
        gains.append(pointwise_gain(ad, bd, q, r))
    return np.array(gains)


def rollout(physics, times, states, commands, gains, *, perturbation, start_xy, sim_dt=0.005):
    """Feedforward + TVLQR feedback on the execution plant, with kinematic position integration."""
    from dr_tailsitter.aircraft.dynamics import execution_rhs

    n = times.size
    dt = float(times[1] - times[0])
    x = states[0] + np.asarray(perturbation, float)
    position = np.array([list(start_xy)], float)
    rows = []
    for k in range(int(times[-1] / sim_dt)):
        t = k * sim_dt
        i = min(max(int(t / dt), 0), n - 2)
        frac = t / dt - i
        xr = (1 - frac) * states[i] + frac * states[i + 1]
        ur = (1 - frac) * commands[i] + frac * commands[i + 1]
        ki = (1 - frac) * gains[i] + frac * gains[i + 1]
        u = ur + ki @ (xr - x)
        u = np.clip(u, [physics.params.thrust_min_N, physics.params.elevator_min_rad],
                    [physics.params.thrust_max_N, physics.params.elevator_max_rad])
        x = x + execution_rhs(x, u, None, physics.params, physics.aero) * sim_dt
        x[4] = max(float(x[4]), 1e-6)
        x[5] = min(max(float(x[5]), physics.aero.elevator_rad[0]), physics.aero.elevator_rad[-1])
        position = np.vstack((position, position[-1] + sim_dt * np.array(
            [x[0] * math.cos(x[1]), x[0] * math.sin(x[1])])))
        rows.append((t, *x, *u, *xr, *ur, position[-1, 0], position[-1, 1]))
    keys = ("t", "V", "gamma", "theta", "q", "thrust", "delta", "thrust_cmd", "delta_cmd",
            "V_ref", "gamma_ref", "theta_ref", "q_ref", "thrust_ref", "delta_ref",
            "ur_thrust", "ur_delta", "x", "h")
    data = np.array(rows, float)
    trace = {k: data[:, i] for i, k in enumerate(keys)}
    return trace

def track(physics, times, table, *, ctrl_dt=0.02, q_scale=3.0, r_scale=0.003, gate_h=1.5, gain_scale=1.0):
    """TVLQR rollout on the execution plant until the touchdown gate; positions integrated."""
    from dr_tailsitter.aircraft.dynamics import execution_rhs
    from dr_tailsitter.execution.tvlqr import SX, SU, rhs_jacobians

    states = np.column_stack((table["V_mps"], table["gamma_rad"], table["theta_rad"], table["q_radps"],
                              table["thrust_N"], np.deg2rad(table["elevator_deg"])))
    commands = np.column_stack((table["thrust_command_N"], np.deg2rad(table["elevator_command_deg"])))
    # Riccati is solved in unit-normalised coordinates to keep the weights interpretable.
    sx, su = np.diag(SX), np.diag(SU)
    sx_inv, su_inv = np.linalg.inv(sx), np.linalg.inv(su)
    q = np.eye(6) * q_scale
    r = np.eye(2) * r_scale
    gains = []
    for state, command in zip(states, commands):
        jac_a, jac_b = rhs_jacobians(state, command, physics)
        a_n = sx_inv @ jac_a @ sx
        b_n = sx_inv @ jac_b @ su
        ad = np.eye(6) + a_n * ctrl_dt
        bd = b_n * ctrl_dt
        k_n = pointwise_gain(ad, bd, q, r)
        gains.append(su @ k_n @ sx_inv)
    gains = np.array(gains)
    above = np.where(table["h_m"] >= gate_h)[0]
    gate = int(above[-1]) if above.size else times.size - 1
    n = gate + 1
    dt = float(times[1] - times[0])
    sim_dt = 0.005
    x = states[0] + np.array([0.5, math.radians(-0.5), math.radians(1.0), 0.01, 0.0, 0.0])
    pos = np.array([[table["px_m"][0], table["h_m"][0]]])
    rows = []
    for k in range(int(times[gate] / sim_dt)):
        t = k * sim_dt
        i = min(max(int(t / dt), 0), n - 2)
        frac = t / dt - i
        xr = (1 - frac) * states[i] + frac * states[i + 1]
        ur = (1 - frac) * commands[i] + frac * commands[i + 1]
        ki = (1 - frac) * gains[i] + frac * gains[i + 1]
        u = np.clip(ur + gain_scale * ki @ (xr - x), [physics.params.thrust_min_N, physics.params.elevator_min_rad],
                    [physics.params.thrust_max_N, physics.params.elevator_max_rad])
        x = x + execution_rhs(x, u, None, physics.params, physics.aero) * sim_dt
        x[4] = max(float(x[4]), 1e-6)
        x[5] = min(max(float(x[5]), physics.aero.elevator_rad[0]), physics.aero.elevator_rad[-1])
        pos = np.vstack((pos, pos[-1] + sim_dt * np.array([x[0] * math.cos(x[1]), x[0] * math.sin(x[1])])))
        rows.append((t, *x, *xr, pos[-1, 0], pos[-1, 1]))
    keys = ("t", "V", "gamma", "theta", "q", "thrust", "delta",
            "V_ref", "gamma_ref", "theta_ref", "q_ref", "thrust_ref", "delta_ref", "x", "h")
    data = np.array(rows, float)
    trace = {k: data[:, i] for i, k in enumerate(keys)}
    return trace, states, gains, gate
