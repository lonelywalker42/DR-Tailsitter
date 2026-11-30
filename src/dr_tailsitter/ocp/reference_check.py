"""Continuous evaluation and original-model checks of a fixed flat-spline reference (2026-11-05 task).

A reference is the decision vector q of a lifted flat-spline solve plus the
alpha branch at its nodes. ReferenceEvaluator follows that regular trim branch
on a dense grid by Newton continuation and then evaluates any time t exactly:
flat outputs from the spline, alpha by Newton from the continued branch, every
inverse quantity (states, actual actuators, raw commands) from one implicit
kernel. With the default kernel this is the ORIGINAL piecewise-linear
elevator table; a smoothed kernel (planning model) can be passed to compare.

exact_replay applies the evaluator's raw commands, computed exactly at every
integrator call (no interpolation), open loop to the original execution plant
from the reference initial state, without state resets or feedback. The
integration is split where the actual elevator crosses a table breakpoint
(there delta_dot and hence delta_c jump; left/right limits are both
evaluated). dynamics_residuals gives r = xdot_ref - f_original(x_ref, u_ref)
with xdot_ref from the spline and the inverse map, not from differencing.
constraint_report lists the largest exceedance of every bound in physical
units with its time, for the reference and for a replayed plant path.

These are finite-sample numerical checks, not continuous certificates.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from dr_tailsitter.aircraft.implicit import FIELDS
from dr_tailsitter.reference.flat_spline import FlatSplineTrajectory

FLAT_KEYS = ('V_mps', 'gamma_rad', 'nx', 'nz', 'jx', 'jz', 'kx', 'kz', 'ellx', 'ellz')
STATE_NAMES = ('V_mps', 'gamma_deg', 'theta_deg', 'q_degps', 'thrust_N', 'delta_deg')
STATE_SCALE = (1.0, 180/math.pi, 180/math.pi, 180/math.pi, 1.0, 180/math.pi)   # rad -> deg; units, not limits


@dataclass
class Limits:
    """Physical bounds of the effective task (native units). None = not imposed."""
    thrust_min_N: float
    thrust_max_N: float
    elevator_min_deg: float
    elevator_max_deg: float
    elevator_rate_degps: float | None
    speed_min_mps: float
    speed_max_mps: float
    gamma_min_deg: float
    gamma_max_deg: float
    theta_min_deg: float | None = None
    theta_max_deg: float | None = None
    q_max_degps: float | None = None
    alpha_min_deg: float | None = None
    alpha_max_deg: float | None = None
    pitch_variation_max_deg: float | None = None

    @classmethod
    def from_task(cls, physics, cfg) -> 'Limits':
        c = physics.config
        return cls(float(c.thrust_min_N), float(c.thrust_max_N), float(c.elevator_min_deg), float(c.elevator_max_deg),
                   None if c.elevator_rate_limit_degps is None else float(c.elevator_rate_limit_degps),
                   float(physics.params.minimum_speed_mps), float(getattr(cfg, 'maximum_speed_mps', 25.0)),
                   float(c.gamma_min_deg), float(c.gamma_max_deg),
                   getattr(cfg, 'theta_min_deg', None), getattr(cfg, 'theta_max_deg', None),
                   getattr(cfg, 'q_max_degps', None), getattr(cfg, 'alpha_min_deg', None),
                   getattr(cfg, 'alpha_max_deg', None), getattr(cfg, 'pitch_variation_max_deg', None))


class ReferenceEvaluator:
    """Exact continuous evaluation of a flat-spline reference on one continued alpha branch."""

    def __init__(self, physics, cfg, q, node_phases, node_alpha, *, kernel=None, count: int = 8001,
                 newton_steps: int = 40):
        self.physics, self.cfg = physics, cfg
        self.p, self.aero = physics.params, physics.aero
        self.kernel = physics.implicit_kernel() if kernel is None else kernel
        self.q = np.asarray(q, float)
        self.path = FlatSplineTrajectory(self.q, cfg.direction, float(self.p.g), (0.0, float(cfg.initial_height_m)))
        self.Tf = float(self.path.duration_s)
        self.newton_steps = int(newton_steps)
        # Dense continuation: the lifted node alpha seeds only the first point.
        phases = np.unique(np.r_[np.linspace(0.0, 1.0, int(count)), np.asarray(node_phases, float)])
        self.grid_t = phases*self.Tf
        seed = np.interp(phases, np.asarray(node_phases, float), np.asarray(node_alpha, float))
        alpha = np.empty(phases.size)
        prev = None
        self.newton_failures = 0
        for i, t in enumerate(self.grid_t):
            a, ok = self._newton(self.flat(t), float(seed[i] if prev is None else prev))
            self.newton_failures += int(not ok)
            alpha[i] = prev = a
        self.grid_alpha = alpha
        self.max_alpha_step_deg = float(np.degrees(np.max(np.abs(np.diff(alpha))))) if alpha.size > 1 else 0.0
        self.max_gap_to_lifted_deg = float(np.degrees(np.max(np.abs(alpha-seed))))

    def flat(self, t: float) -> np.ndarray:
        s = self.path.sample_time(float(min(max(t, 0.0), self.Tf)))
        return np.array([s[k] for k in FLAT_KEYS])

    def _newton(self, row, a):
        scale = self.p.m*self.p.g*(1+abs(row[2])+abs(row[3]))
        for _ in range(self.newton_steps):
            _o, f, g, _t, _b = self.kernel.values(a, row)
            if not (math.isfinite(f) and math.isfinite(g[0])) or g[0] == 0.0:
                return a, False
            step = f/g[0]
            a -= step
            if abs(step) < 1e-14:
                break
        _o, f, _g, _t, _b = self.kernel.values(a, row)
        return a, bool(abs(f) <= 1e-9*scale)

    def evaluate(self, t: float) -> dict[str, float]:
        """All inverse quantities at time t (exact; alpha seeded from the continued branch)."""
        t = float(min(max(t, 0.0), self.Tf))
        s = self.path.sample_time(t)
        row = np.array([s[k] for k in FLAT_KEYS])
        a, ok = self._newton(row, float(np.interp(t, self.grid_t, self.grid_alpha)))
        out, f, g, target, B = self.kernel.values(a, row)
        scale = self.p.m*self.p.g*(1+abs(row[2])+abs(row[3]))
        v = dict(zip(FIELDS, map(float, out)))
        v.update(t_s=t, alpha_rad=float(a), V_mps=float(row[0]), gamma_rad=float(row[1]), nx=float(row[2]),
                 nz=float(row[3]), px_m=float(s['px_m']), h_m=float(s['h_m']), kappa=float(g[0]/scale),
                 trim_residual=float(f/scale), dcm_target=float(target), B=float(B), newton_ok=ok)
        return v

    def state(self, v: dict[str, float]) -> np.ndarray:
        return np.array([v['V_mps'], v['gamma_rad'], v['theta_rad'], v['q_radps'], v['thrust_N'], v['delta_e_rad']])

    def state_derivative(self, v: dict[str, float]) -> np.ndarray:
        g = float(self.p.g)
        return np.array([g*v['nx'], g*v['nz']/v['V_mps'], v['q_radps'], v['qdot_radps2'], v['thrust_dot_Nps'],
                         v['delta_edot_radps']])

    def command(self, t: float) -> np.ndarray:
        v = self.evaluate(t)
        return np.array([v['thrust_command_N'], v['delta_command_rad']])

    def sample(self, times) -> dict[str, np.ndarray]:
        rows = [self.evaluate(t) for t in np.asarray(times, float)]
        return {k: np.array([r[k] for r in rows]) for k in rows[0]}

    def table_crossings(self, count: int | None = None) -> list[float]:
        """Times where the actual elevator crosses an interior table breakpoint (bisection to ~1e-12 s)."""
        times = self.grid_t if count is None else np.linspace(0.0, self.Tf, int(count))
        delta = np.array([self.evaluate(t)['delta_e_rad'] for t in times])
        out = []
        for e in np.asarray(self.aero.elevator_rad, float)[1:-1]:
            s = np.sign(delta-e)
            for i in np.flatnonzero(s[:-1]*s[1:] < 0):
                lo, hi, flo = float(times[i]), float(times[i+1]), float(delta[i]-e)
                for _ in range(60):
                    mid = 0.5*(lo+hi)
                    fm = self.evaluate(mid)['delta_e_rad']-e
                    if np.sign(fm) == np.sign(flo):
                        lo, flo = mid, fm
                    else:
                        hi = mid
                    if hi-lo < 1e-13:
                        break
                out.append(0.5*(lo+hi))
        return sorted(out)


def no_lag(p) -> bool:
    """True for the declared no-lag actuator model (both time constants zero: actual = command)."""
    return p.actuator.tau_thrust_s == 0.0 and p.actuator.tau_elevator_s == 0.0


def plant_rhs(x, u, p, aero):
    """Original plant right-hand side in the six-state layout. With the no-lag model the actuator rows are
    algebraic: the body rows are evaluated with T, delta equal to the saturated commands and the actuator rows
    are returned as NaN (the integrator then carries only V, gamma, theta, q)."""
    from dataclasses import replace
    from dr_tailsitter.aircraft.dynamics import execution_rhs, saturate_command
    if not no_lag(p):
        return execution_rhs(x, u, None, p, aero)
    uu = saturate_command(np.asarray(u, float), p)
    body = replace(p, actuator=replace(p.actuator, tau_thrust_s=1.0, tau_elevator_s=1.0))   # rows 0-3 only
    f = np.asarray(execution_rhs(np.r_[np.asarray(x, float)[:4], uu], uu, None, body, aero), float)
    f[4:] = np.nan
    return f


def dynamics_residuals(ev: ReferenceEvaluator, times) -> dict[str, Any]:
    """r = xdot_ref - f_original(x_ref, u_ref) and the two actuator identities, native units. With the no-lag
    model the last two rows are the algebraic residuals T - Tc (N) and delta - delta_c (deg)."""
    p = ev.p
    rows = [ev.evaluate(t) for t in np.asarray(times, float)]
    X = np.array([ev.state(v) for v in rows])
    Xd = np.array([ev.state_derivative(v) for v in rows])
    U = np.array([[v['thrust_command_N'], v['delta_command_rad']] for v in rows])
    F = np.array([plant_rhs(x, u, p, ev.aero) for x, u in zip(X, U)])
    r = (Xd-F)*np.asarray(STATE_SCALE)
    if no_lag(p):
        r[:, 4], r[:, 5] = X[:, 4]-U[:, 0], np.degrees(X[:, 5]-U[:, 1])
    names = ('Vdot_mps2', 'gammadot_degps', 'thetadot_degps', 'qdot_degps2', 'thrustdot_Nps', 'deltadot_degps')
    act_T = U[:, 0]-X[:, 4]-p.actuator.tau_thrust_s*Xd[:, 4]
    act_d = np.degrees(U[:, 1]-X[:, 5]-p.actuator.tau_elevator_s*Xd[:, 5])
    t = np.asarray(times, float)
    worst = {n: dict(max_abs=float(np.max(np.abs(r[:, j]))), t_s=float(t[int(np.argmax(np.abs(r[:, j])))]))
             for j, n in enumerate(names)}
    return dict(residual=worst, actuator_identity_thrust_N=float(np.max(np.abs(act_T))),
                actuator_identity_elevator_deg=float(np.max(np.abs(act_d))), count=int(t.size), arrays=dict(t=t, r=r))


def exact_replay(ev: ReferenceEvaluator, *, rtol: float = 1e-11, atol: float = 1e-13, max_step: float = 2e-3,
                 count: int = 4001, split_at_breakpoints: bool = True) -> dict[str, Any]:
    """Open-loop original-plant replay of the exactly evaluated raw commands; no interpolation, no state resets."""
    from scipy.integrate import solve_ivp
    from dr_tailsitter.aircraft.dynamics import saturate_command
    p, aero = ev.p, ev.aero
    lagless = no_lag(p)
    v0 = ev.evaluate(0.0)
    breaks = ev.table_crossings() if split_at_breakpoints else []
    edges = [0.0, *[b for b in breaks if 0.0 < b < ev.Tf], ev.Tf]
    check_t = np.linspace(0.0, ev.Tf, int(count))

    n = 4 if lagless else 6

    def rhs(t, z):
        u = ev.command(t)
        dx = plant_rhs(np.r_[z[:4], u] if lagless else z[:6], u, p, aero)[:n]
        return np.r_[dx, z[0]*math.cos(z[1]), z[0]*math.sin(z[1])]

    z = np.r_[ev.state(v0)[:n], v0['px_m'], v0['h_m']]
    ts, ys = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        te = np.unique(np.r_[check_t[(check_t > a) & (check_t < b)], a, b])
        try:
            sol = solve_ivp(rhs, (a, b), z, method='DOP853', t_eval=te, rtol=rtol, atol=atol, max_step=max_step)
        except ValueError as error:
            return dict(completed=False, status=f'plant_error: {error}', reached_s=float(a))
        if sol.status != 0:
            return dict(completed=False, status=f'integration_stopped: {sol.message}', reached_s=float(a))
        ts.append(sol.t)
        ys.append(sol.y.T)
        z = sol.y[:, -1]
    t = np.concatenate(ts)
    Y = np.vstack(ys)
    t, idx = np.unique(t, return_index=True)
    Y = Y[idx]
    ref = [ev.evaluate(x) for x in t]
    rate = np.array([v['delta_edot_radps'] for v in ref])
    if lagless:
        # Actual thrust/elevator are the saturated commands; the actual elevator rate is the command rate.
        act = np.array([saturate_command(np.array([v['thrust_command_N'], v['delta_command_rad']]), p) for v in ref])
        Y = np.column_stack([Y[:, :4], act, Y[:, 4:]])
    X = np.array([ev.state(v) for v in ref])
    pos = np.array([[v['px_m'], v['h_m']] for v in ref])
    err = (Y[:, :6]-X)*np.asarray(STATE_SCALE)
    vel = lambda A: A[:, 0, None]*np.column_stack([np.cos(A[:, 1]), np.sin(A[:, 1])])
    verr = np.linalg.norm(vel(Y)-vel(X), axis=1)
    max_abs = {n: dict(value=float(np.max(np.abs(err[:, j]))), t_s=float(t[int(np.argmax(np.abs(err[:, j])))]))
               for j, n in enumerate(STATE_NAMES)}
    max_abs['velocity_vector_mps'] = dict(value=float(np.max(verr)), t_s=float(t[int(np.argmax(verr))]))
    perr = np.max(np.abs(Y[:, 6:]-pos), axis=1)
    max_abs['position_m'] = dict(value=float(np.max(perr)), t_s=float(t[int(np.argmax(perr))]))
    terminal = {n: float(err[-1, j]) for j, n in enumerate(STATE_NAMES)}
    terminal.update(velocity_vector_mps=float(verr[-1]), px_m=float(Y[-1, 6]-pos[-1, 0]),
                    h_m=float(Y[-1, 7]-pos[-1, 1]))
    U = np.array([[v['thrust_command_N'], v['delta_command_rad']] for v in ref])
    return dict(completed=True, status='completed', breakpoints=len(breaks), rtol=rtol, atol=atol, max_step_s=max_step,
                max_abs_error=max_abs, terminal_error=terminal, command_evaluation='exact at every integrator call',
                actuator_model='no lag (actual = command)' if lagless else 'first-order lag',
                arrays=dict(t=t, plant=Y, reference=X, reference_position=pos, raw_command=U, command_rate=rate))


def _worst(t, excess, unit):
    i = int(np.argmax(excess))
    return dict(max_excess=float(excess[i]), t_s=float(t[i]), unit=unit)


def constraint_report(limits: Limits, t, *, V, gamma, theta, q, alpha, thrust, delta, thrust_c=None, delta_c=None,
                      delta_rate=None) -> dict[str, Any]:
    """Largest exceedance (> 0 = violated) of every imposed bound, physical units, with its time."""
    d = np.degrees
    rep = {
        'thrust_N': _worst(t, np.maximum(limits.thrust_min_N-thrust, thrust-limits.thrust_max_N), 'N'),
        'elevator_deg': _worst(t, np.maximum(limits.elevator_min_deg-d(delta), d(delta)-limits.elevator_max_deg),
                               'deg'),
        'speed_mps': _worst(t, np.maximum(limits.speed_min_mps-V, V-limits.speed_max_mps), 'm/s'),
        'gamma_deg': _worst(t, np.maximum(limits.gamma_min_deg-d(gamma), d(gamma)-limits.gamma_max_deg), 'deg'),
    }
    if thrust_c is not None:
        rep['thrust_command_N'] = _worst(t, np.maximum(limits.thrust_min_N-thrust_c, thrust_c-limits.thrust_max_N), 'N')
    if delta_c is not None:
        rep['elevator_command_deg'] = _worst(t, np.maximum(limits.elevator_min_deg-d(delta_c),
                                                           d(delta_c)-limits.elevator_max_deg), 'deg')
    if delta_rate is not None and limits.elevator_rate_degps is not None:
        rep['elevator_rate_degps'] = _worst(t, np.abs(d(delta_rate))-limits.elevator_rate_degps, 'deg/s')
    if limits.theta_min_deg is not None or limits.theta_max_deg is not None:
        lo = -np.inf if limits.theta_min_deg is None else limits.theta_min_deg
        hi = np.inf if limits.theta_max_deg is None else limits.theta_max_deg
        rep['theta_deg'] = _worst(t, np.maximum(lo-d(theta), d(theta)-hi), 'deg')
    if limits.q_max_degps is not None:
        rep['q_degps'] = _worst(t, np.abs(d(q))-limits.q_max_degps, 'deg/s')
    if limits.alpha_min_deg is not None or limits.alpha_max_deg is not None:
        lo = -np.inf if limits.alpha_min_deg is None else limits.alpha_min_deg
        hi = np.inf if limits.alpha_max_deg is None else limits.alpha_max_deg
        rep['alpha_deg'] = _worst(t, np.maximum(lo-d(alpha), d(alpha)-hi), 'deg')
    return rep


def reference_constraints(ev: ReferenceEvaluator, limits: Limits, times) -> dict[str, Any]:
    s = ev.sample(times)
    rep = constraint_report(limits, s['t_s'], V=s['V_mps'], gamma=s['gamma_rad'], theta=s['theta_rad'], q=s['q_radps'],
                            alpha=s['alpha_rad'], thrust=s['thrust_N'], delta=s['delta_e_rad'],
                            thrust_c=s['thrust_command_N'], delta_c=s['delta_command_rad'],
                            delta_rate=s['delta_edot_radps'])
    rep['kappa_min'] = dict(value=float(np.min(s['kappa'])), t_s=float(s['t_s'][int(np.argmin(s['kappa']))]))
    # Cumulative pitch rotation integral |q| dt (true |q|, dense trapezoid) and the reverse part (TV - |net|)/2.
    tv = float(np.degrees(np.trapezoid(np.abs(s['q_radps']), s['t_s'])))
    net = float(np.degrees(abs(s['theta_rad'][-1]-s['theta_rad'][0])))
    rep['pitch_rotation'] = dict(total_deg=tv, net_deg=net, reverse_deg=(tv-net)/2, budget_deg=limits.pitch_variation_max_deg)
    if limits.pitch_variation_max_deg is not None:
        rep['pitch_variation_deg'] = dict(max_excess=tv-float(limits.pitch_variation_max_deg), t_s=float(s['t_s'][-1]),
                                          unit='deg')
    rep['newton_failures'] = int(np.count_nonzero(~s['newton_ok'].astype(bool)))
    return rep, s


def plant_constraints(replay: dict[str, Any], limits: Limits, physics) -> dict[str, Any]:
    """Bounds on the replayed plant path; the actual elevator rate is the plant's (saturated) rate."""
    from dr_tailsitter.aircraft.dynamics import execution_rhs
    a = replay['arrays']
    Y, U, t = a['plant'], a['raw_command'], a['t']
    if no_lag(physics.params):
        rate = raw_rate = a['command_rate']
    else:
        rate = np.array([execution_rhs(y[:6], u, None, physics.params, physics.aero)[5] for y, u in zip(Y, U)])
        raw_rate = (U[:, 1]-Y[:, 5])/physics.params.actuator.tau_elevator_s
    rep = constraint_report(limits, t, V=Y[:, 0], gamma=Y[:, 1], theta=Y[:, 2], q=Y[:, 3], alpha=Y[:, 2]-Y[:, 1],
                            thrust=Y[:, 4], delta=Y[:, 5], delta_rate=rate)
    if limits.elevator_rate_degps is not None:
        rep['unsaturated_rate_request_degps'] = _worst(t, np.abs(np.degrees(raw_rate))-limits.elevator_rate_degps,
                                                       'deg/s')
    return rep


__all__ = ['Limits', 'ReferenceEvaluator', 'no_lag', 'plant_rhs', 'dynamics_residuals', 'exact_replay',
           'interpolated_replay', 'constraint_report', 'reference_constraints', 'plant_constraints']


def interpolated_replay(ev: ReferenceEvaluator, times, *, rtol: float = 1e-10, atol: float = 1e-12,
                        max_step: float = 2.5e-3) -> dict[str, Any]:
    """Legacy replay for comparison: raw commands tabulated on `times` and linearly interpolated
    (ocp.verification.plant_replay's rule), one continuous integration, errors against ev."""
    from scipy.integrate import solve_ivp
    from dr_tailsitter.aircraft.dynamics import execution_rhs
    p, aero = ev.p, ev.aero
    tt = np.asarray(times, float)
    U = np.array([ev.command(t) for t in tt])
    v0 = ev.evaluate(0.0)

    def rhs(t, z):
        u = np.array([np.interp(t, tt, U[:, 0]), np.interp(t, tt, U[:, 1])])
        dx = execution_rhs(z[:6], u, None, p, aero)
        return np.r_[dx, z[0]*math.cos(z[1]), z[0]*math.sin(z[1])]

    sol = solve_ivp(rhs, (0.0, ev.Tf), np.r_[ev.state(v0), v0['px_m'], v0['h_m']], method='DOP853', t_eval=tt,
                    rtol=rtol, atol=atol, max_step=max_step)
    if sol.status != 0:
        return dict(completed=False, status=sol.message)
    X = np.array([ev.state(ev.evaluate(t)) for t in sol.t])
    err = (sol.y.T[:, :6]-X)*np.asarray(STATE_SCALE)
    max_abs = {n: dict(value=float(np.max(np.abs(err[:, j]))), t_s=float(sol.t[int(np.argmax(np.abs(err[:, j])))]))
               for j, n in enumerate(STATE_NAMES)}
    return dict(completed=True, command_evaluation=f'linear interpolation on {tt.size} points', max_abs_error=max_abs,
                terminal_error={n: float(err[-1, j]) for j, n in enumerate(STATE_NAMES)},
                arrays=dict(t=sol.t, plant=sol.y.T, reference=X))
