"""Independent dense checks of a flat-spline reference: branch-continued inverse, plant replay, oscillation.

These checks sit beside ocp.audit (which they do not replace or relabel):

* dense_inverse: the implicit trim root alpha(t) is followed on a fine phase
  grid by Newton continuation started from the lifted node values. A jump in
  alpha between neighbouring points, a non-regular root (dF/dalpha <= 0) or a
  failed Newton solve is reported as a branch defect instead of being
  re-selected point by point. All inverse quantities and the normalized
  physical margins are then evaluated on that one continued branch.
* plant_replay: the reconstructed raw commands (T_c, delta_c) are applied open
  loop to the original six-state execution plant (aircraft.dynamics.execution_rhs,
  actuator lags included) from the reference initial state. Commands are
  linearly interpolated on the dense grid; the deviation from the reference is
  reported per state in physical units.
* oscillation_metrics: ranges, total variation and sign changes of theta, q
  and the controls; descriptive only, no limit is implied.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from dr_tailsitter.aircraft.implicit import FIELDS
from dr_tailsitter.reference.flat_spline import FlatSplineTrajectory

STATE_KEYS = ('V_mps', 'gamma_rad', 'theta_rad', 'q_radps', 'thrust_N', 'delta_rad')


def _flat_rows(path: FlatSplineTrajectory, times: np.ndarray) -> tuple[np.ndarray, list[dict[str, float]]]:
    samples = path.samples_at_times(times)
    keys = ('V_mps', 'gamma_rad', 'nx', 'nz', 'jx', 'jz', 'kx', 'kz', 'ellx', 'ellz')
    return np.asarray([[s[k] for k in keys] for s in samples]), samples


def _native_tolerance_check(native_worst: dict[str, float]) -> tuple[bool, dict[str, float]]:
    # Speed is measured in m/s and has its own tighter evaluation tolerance;
    # the remaining reported N, degree, and degree/second quantities use 0.05.
    tolerances = {key: (1e-6 if key == 'speed_mps' else 0.05) for key in native_worst}
    passed = all(math.isfinite(value) and value <= tolerances[key] for key, value in native_worst.items())
    return bool(passed), tolerances


def dense_inverse(physics, cfg, q, node_phases, node_alpha, *, count: int = 4001, newton_steps: int = 30,
                  jump_tolerance_rad: float = math.radians(5.0)) -> dict[str, Any]:
    """Follow the regular trim root on a dense grid and evaluate every inverse quantity on it."""
    p = physics.params
    path = FlatSplineTrajectory(np.asarray(q, float), cfg.direction, float(p.g), (0.0, float(cfg.initial_height_m)))
    T = float(path.duration_s)
    phases = np.unique(np.r_[np.linspace(0.0, 1.0, int(count)), np.asarray(node_phases, float)])
    xi, samples = _flat_rows(path, phases*T)
    kernel = physics.implicit_kernel()
    lo, hi = float(physics.aero.domain.alpha_min_rad), float(physics.aero.domain.alpha_max_rad)
    alpha = np.empty(phases.size)
    F = np.empty(phases.size)
    Fa = np.empty(phases.size)
    out = np.empty((phases.size, len(FIELDS)))
    converged = np.zeros(phases.size, bool)
    guess = np.interp(phases, np.asarray(node_phases, float), np.asarray(node_alpha, float))
    previous = None
    for i, row in enumerate(xi):
        # Continuation: start from the previous dense root once one exists; the lifted
        # interpolant only seeds the first point (and is kept for the jump check).
        a = float(guess[i] if previous is None else previous)
        scale = p.m*p.g*(1+abs(row[2])+abs(row[3]))
        ok = False
        for _ in range(newton_steps):
            o, f, g, _t, _b = kernel.values(a, row)
            if not (math.isfinite(f) and math.isfinite(g[0])) or g[0] == 0.0:
                break
            step = f/g[0]
            a = float(np.clip(a-step, lo, np.nextafter(hi, lo)))
            if abs(step) < 1e-13 and abs(f) <= 1e-9*scale:
                ok = True
                break
        o, f, g, _t, _b = kernel.values(a, row)
        ok = ok or abs(f) <= 1e-9*scale
        alpha[i], F[i], Fa[i], out[i], converged[i] = a, f/scale, g[0]/scale, o, ok
        previous = a
    jumps = np.abs(np.diff(alpha))
    lifted_gap = np.abs(alpha-guess)
    fields = {name: out[:, k] for k, name in enumerate(FIELDS)}
    c = physics.config
    ts, ds = max(1., abs(c.thrust_max_N)), max(1., abs(math.radians(c.elevator_max_deg)))
    dmin, dmax = math.radians(c.elevator_min_deg), math.radians(c.elevator_max_deg)
    thrust, delta = fields['thrust_N'], fields['delta_e_rad']
    margins = {
        'thrust_lower': (thrust-c.thrust_min_N)/ts, 'thrust_upper': (c.thrust_max_N-thrust)/ts,
        'thrust_command_lower': (fields['thrust_command_N']-c.thrust_min_N)/ts,
        'thrust_command_upper': (c.thrust_max_N-fields['thrust_command_N'])/ts,
        'elevator_lower': (delta-dmin)/ds, 'elevator_upper': (dmax-delta)/ds,
        'elevator_command_lower': (fields['delta_command_rad']-dmin)/ds,
        'elevator_command_upper': (dmax-fields['delta_command_rad'])/ds,
        'allocation_table_lower': delta-float(physics.aero.elevator_rad[0]),
        'allocation_table_upper': float(physics.aero.elevator_rad[-1])-delta,
        'regular_branch_kappa': Fa,
    }
    if c.elevator_rate_limit_degps is not None:
        rate = math.radians(c.elevator_rate_limit_degps)
        margins['elevator_rate'] = 1-np.abs(fields['delta_edot_radps'])/rate
    worst = {k: (float(np.nanmin(v)), float(phases[int(np.nanargmin(v))]) if np.any(np.isfinite(v)) else None)
             for k, v in margins.items()}
    # Native-unit violations against ocp.audit's continuous tolerances (0.05 N, 0.05 deg, 0.05 deg/s).
    native = {
        'thrust_N': np.maximum(c.thrust_min_N-thrust, thrust-c.thrust_max_N),
        'thrust_command_N': np.maximum(c.thrust_min_N-fields['thrust_command_N'], fields['thrust_command_N']-c.thrust_max_N),
        'elevator_deg': np.degrees(np.maximum(dmin-delta, delta-dmax)),
        'elevator_command_deg': np.degrees(np.maximum(dmin-fields['delta_command_rad'], fields['delta_command_rad']-dmax)),
    }
    if c.elevator_rate_limit_degps is not None:
        native['elevator_rate_degps'] = np.abs(np.degrees(fields['delta_edot_radps']))-c.elevator_rate_limit_degps
    # State domain (m/s, deg): checked in every mode; in "sampled_path" mode these are the only V/gamma bounds.
    speed, gamma_deg = xi[:, 0], np.degrees(xi[:, 1])
    native['speed_mps'] = np.maximum(float(p.minimum_speed_mps)-speed, speed-float(getattr(cfg, 'maximum_speed_mps', 25.0)))
    native['gamma_deg'] = np.maximum(float(getattr(c, 'gamma_min_deg', -90.0))-gamma_deg,
                                     gamma_deg-float(getattr(c, 'gamma_max_deg', 90.0)))
    # Declared motion range (OCPConfig fields; absent or None = not imposed).
    theta_deg, q_degps, alpha_deg = np.degrees(fields['theta_rad']), np.degrees(fields['q_radps']), np.degrees(alpha)
    for key, lo, hi, x in (('theta_deg', 'theta_min_deg', 'theta_max_deg', theta_deg),
                           ('alpha_deg', 'alpha_min_deg', 'alpha_max_deg', alpha_deg)):
        a, b = getattr(cfg, lo, None), getattr(cfg, hi, None)
        if a is not None or b is not None:
            native[key] = np.maximum(-np.inf if a is None else float(a)-x, -np.inf if b is None else x-float(b))
    if getattr(cfg, 'q_max_degps', None) is not None:
        native['q_degps'] = np.abs(q_degps)-float(cfg.q_max_degps)
    native_worst = {k: float(np.nanmax(v)) for k, v in native.items()}
    # Pitch total variation is a global integral, not a pointwise margin. Keep
    # it out of native[] so exchange logic cannot invent a violating phase.
    pitch_variation_deg = float(np.trapezoid(np.abs(q_degps), phases*T))
    pitch_variation_limit_deg = getattr(cfg, 'pitch_variation_max_deg', None)
    if pitch_variation_limit_deg is not None:
        native_worst['pitch_variation_deg'] = pitch_variation_deg-float(pitch_variation_limit_deg)
    native_passed, native_tolerances = _native_tolerance_check(native_worst)
    nonfinite = int(np.count_nonzero(~np.all(np.isfinite(out), axis=1)))
    return dict(
        phases=phases, times_s=phases*T, duration_s=T, alpha_rad=alpha, flat=xi, samples=samples,
        fields=fields, margins=margins,
        summary=dict(
            count=int(phases.size), newton_failures=int(np.count_nonzero(~converged)), nonfinite_points=nonfinite,
            max_alpha_step_deg=float(np.degrees(np.max(jumps))) if jumps.size else 0.0,
            branch_jumps=int(np.count_nonzero(jumps > jump_tolerance_rad)),
            max_gap_to_lifted_interpolant_deg=float(np.degrees(np.max(lifted_gap))),
            min_kappa=float(np.min(Fa)),
            worst_margin={k: v[0] for k, v in worst.items()},
            worst_margin_phase={k: v[1] for k, v in worst.items()},
            min_physical_margin=float(min(v[0] for k, v in worst.items() if k != 'regular_branch_kappa')),
            max_native_violation=native_worst,
            native_tolerance=0.05,  # historical default; consult the per-unit mapping
            native_tolerances=native_tolerances,
            pitch_variation_deg=pitch_variation_deg,
            pitch_variation_limit_deg=pitch_variation_limit_deg,
            passed=bool(converged.all() and nonfinite == 0 and not np.any(jumps > jump_tolerance_rad)
                        and float(np.min(Fa)) > 0 and native_passed),
        ), native=native)


def plant_replay(physics, dense: dict[str, Any], *, rtol: float = 1e-10, atol: float = 1e-12,
                 max_step: float = 2.5e-3) -> dict[str, Any]:
    """Open-loop original-plant replay of the dense reconstructed commands."""
    from scipy.integrate import solve_ivp
    from dr_tailsitter.aircraft.dynamics import execution_rhs
    p, aero = physics.params, physics.aero
    t = dense['times_s']
    f = dense['fields']
    X = np.column_stack([dense['flat'][:, 0], dense['flat'][:, 1], f['theta_rad'], f['q_radps'], f['thrust_N'],
                         f['delta_e_rad']])
    U = np.column_stack([f['thrust_command_N'], f['delta_command_rad']])
    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(U)):
        return dict(status='reference_nonfinite', completed=False)
    pos = np.asarray([[s['px_m'], s['h_m']] for s in dense['samples']])

    def rhs(time, z):
        u = np.asarray([np.interp(time, t, U[:, 0]), np.interp(time, t, U[:, 1])])
        dx = execution_rhs(z[:6], u, None, p, aero)
        return np.r_[dx, z[0]*math.cos(z[1]), z[0]*math.sin(z[1])]

    z0 = np.r_[X[0], pos[0]]
    try:
        sol = solve_ivp(rhs, (t[0], t[-1]), z0, method='DOP853', t_eval=t, rtol=rtol, atol=atol, max_step=max_step)
    except ValueError as error:
        return dict(status=f'plant_error: {error}', completed=False)
    if sol.status != 0 or sol.y.shape[1] != t.size:
        n = sol.y.shape[1]
        return dict(status=f'integration_stopped: {sol.message}', completed=False, reached_s=float(t[n-1]) if n else 0.0)
    Y = sol.y.T
    err = Y[:, :6]-X
    perr = Y[:, 6:]-pos
    # Velocity as a vector: gamma alone is ill-conditioned near hover (V = 0.5 m/s).
    vel = Y[:, 0, None]*np.column_stack([np.cos(Y[:, 1]), np.sin(Y[:, 1])])
    vel_ref = X[:, 0, None]*np.column_stack([np.cos(X[:, 1]), np.sin(X[:, 1])])
    verr = np.linalg.norm(vel-vel_ref, axis=1)
    err[:, 1] = np.where(X[:, 0] > 2.0, err[:, 1], 0.0)    # gamma error reported only where V > 2 m/s
    units = dict(V_mps=1.0, gamma_deg_above_2mps=math.degrees(1), theta_deg=math.degrees(1), q_degps=math.degrees(1),
                 thrust_N=1.0, delta_deg=math.degrees(1))
    max_abs = {k: float(np.max(np.abs(err[:, i]))*s) for i, (k, s) in enumerate(units.items())}
    end_abs = {k: float(abs(err[-1, i])*s) for i, (k, s) in enumerate(units.items())}
    max_abs['velocity_vector_mps'] = float(np.max(verr))
    end_abs['velocity_vector_mps'] = float(verr[-1])
    return dict(status='completed', completed=True, max_abs_error=max_abs, terminal_abs_error=end_abs,
                max_position_error_m=float(np.max(np.abs(perr))), terminal_position_error_m=perr[-1].tolist(),
                command_interpolation='linear on the dense grid')


def _sign_changes(x: np.ndarray, floor: float) -> int:
    s = np.sign(np.where(np.abs(x) < floor, 0.0, x))
    s = s[s != 0]
    return int(np.count_nonzero(np.diff(s) != 0))


def oscillation_metrics(dense: dict[str, Any]) -> dict[str, Any]:
    """Descriptive smoothness numbers in degrees/N; no acceptance threshold is implied."""
    f, t = dense['fields'], dense['times_s']
    theta, q, qd = np.degrees(f['theta_rad']), np.degrees(f['q_radps']), np.degrees(f['qdot_radps2'])
    thrust, delta = f['thrust_N'], np.degrees(f['delta_e_rad'])
    tv = lambda x: float(np.nansum(np.abs(np.diff(x))))
    return dict(
        theta_range_deg=[float(np.nanmin(theta)), float(np.nanmax(theta))],
        theta_total_variation_deg=tv(theta), theta_net_change_deg=float(theta[-1]-theta[0]),
        q_range_degps=[float(np.nanmin(q)), float(np.nanmax(q))], q_sign_changes=_sign_changes(q, 1.0),
        qdot_max_abs_degps2=float(np.nanmax(np.abs(qd))),
        thrust_range_N=[float(np.nanmin(thrust)), float(np.nanmax(thrust))], thrust_total_variation_N=tv(thrust),
        elevator_range_deg=[float(np.nanmin(delta)), float(np.nanmax(delta))], elevator_total_variation_deg=tv(delta),
        alpha_range_deg=[float(np.degrees(np.min(dense['alpha_rad']))), float(np.degrees(np.max(dense['alpha_rad'])))],
        gamma_sign_changes_of_rate=_sign_changes(np.gradient(dense['flat'][:, 1], t), 1e-3),
        V_rate_sign_changes=_sign_changes(np.gradient(dense['flat'][:, 0], t), 1e-3),
    )


def certify_audit_unknowns(physics, reference, dense: dict[str, Any], sigmas, *, scan_points: int = 721,
                           match_tolerance_deg: float = 0.5) -> dict[str, Any]:
    """Re-check phases where ocp.audit could not evaluate the inverse (status unknown).

    A phase is certified when the scan finds exactly one admissible regular root (thrust >= 0,
    dF/dalpha > 0) and it equals the branch-continued dense alpha. The scan is finite: this is
    uniqueness on the scanned alpha grid, not a root-completeness proof. The audit label is unchanged.
    """
    from dr_tailsitter.aircraft.inverse import alpha_roots
    rows = []
    for s in sigmas:
        t = float(s)*reference.Tf_s
        smp = reference.samples_at_times([t], include_inverse=False)[0]
        y = np.asarray([smp['V_mps'], smp['gamma_rad']])
        roots = alpha_roots(y, np.asarray([smp['nx'], smp['nz']]), physics.params, physics.aero, scan_points=scan_points)
        admissible = [r for r in roots if r.thrust_N >= 0 and r.F_alpha_N > 0]
        dense_alpha = float(np.interp(s, dense['phases'], dense['alpha_rad']))
        gap = None if len(admissible) != 1 else abs(math.degrees(admissible[0].alpha_rad-dense_alpha))
        rows.append(dict(sigma=float(s), roots=len(roots), admissible=len(admissible), gap_deg=gap,
                         certified=bool(gap is not None and gap <= match_tolerance_deg)))
    return dict(count=len(rows), certified=int(sum(r['certified'] for r in rows)),
                all_certified=bool(all(r['certified'] for r in rows)), points=rows,
                note='finite alpha scan; uniqueness on the scan grid, not a completeness proof')


def acceptance(audit: dict[str, Any], dense: dict[str, Any] | None, certification: dict[str, Any] | None) -> dict[str, Any]:
    """Combined label: the audit passes, or its only defects are unevaluable points (dense-audit unknowns or
    mesh nodes whose inverse failed) that are all certified; and the dense check passes.

    Kept separate from audit['passed'], which is never relabelled.
    """
    physical = audit.get('continuous_physical_audit', {})
    execution = audit.get('complete_execution_dynamics_audit', {})
    unknown_only = bool(
        physical.get('status') in ('unknown', 'passed') and int(physical.get('violated_count', 1)) == 0
        and execution.get('status') in ('passed', 'unknown') and int(execution.get('violated_count', 1)) == 0
        and all(v for k, v in audit.items() if k.endswith('_passed')
                and k not in ('continuous_physical_passed', 'complete_execution_dynamics_passed'))
        and audit.get('height_task', {}).get('passed', False)
        and audit.get('task_contract', {}).get('passed', False))
    audit_ok = bool(audit.get('passed')) or (unknown_only and certification is not None and certification['all_certified'])
    dense_ok = dense is not None and bool(dense['summary']['passed'])
    return dict(passed=bool(audit_ok and dense_ok), audit_passed=bool(audit.get('passed')),
                audit_unknown_only=unknown_only, unknowns_certified=None if certification is None else certification['all_certified'],
                dense_passed=dense_ok)


__all__ = ['dense_inverse', 'plant_replay', 'oscillation_metrics', 'certify_audit_unknowns', 'acceptance']
