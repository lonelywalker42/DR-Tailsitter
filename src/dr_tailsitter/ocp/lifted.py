"""Full-space (lifted) transcription of the flat-spline reference OCP, solved with IPOPT.

Same problem as ocp.solve with parameterization="flat_spline": the flat
outputs (V, gamma) are clamped degree-7 B-splines in normalized time with the
endpoint value and four zero derivatives eliminated, the free coordinates are
scaled exactly as reference.flat_spline, and every physical row is the same
normalized margin as ocp.derivatives evaluated with the same implicit
inverse kernel (aircraft.implicit.ImplicitKernel).

The difference is how the angle of attack is obtained at each physical node.
ocp.solve eliminates it by solving the implicit trim equation
F(alpha, xi) = 0 inside every function evaluation, continuing a root branch
along the path. That makes the constraint function path-dependent and
undefined past a fold of the root map, where it is replaced by a constant
-1e6 with a zero gradient. Here alpha_k is an NLP variable and F(alpha_k,
xi_k) = 0 an equality constraint (the standard simultaneous treatment of
implicit algebraic variables, e.g. Betts, Practical Methods for Optimal
Control, ch. 4; Biegler, Nonlinear Programming, ch. 10). The branch is fixed
by the regularity condition kappa = dF/dalpha >= kappa_min > 0, which holds
along the accepted forward references and at both steady endpoints, and by
thrust >= 0. All functions are then defined and differentiable everywhere,
and IPOPT (bundled with CasADi) is used with exact AD derivatives.

Acceptance is unchanged: the solution is returned as an ordinary flat-spline
decision vector and must pass ocp.solve's independent audit.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from math import comb
from typing import Any

import numpy as np

from dr_tailsitter.aircraft.inverse import alpha_roots
from dr_tailsitter.reference.flat_spline import (DEGREE, GAMMA_FREE_SCALE, TIME_DECISION_SCALE, VELOCITY_FREE_SCALE, _knot_vector,
                          _variable_coefficient_bound_mask, basis_matrix, endpoint_elimination)

KAPPA_MIN = 0.05          # normalized by m*g*(1+|nx|+|nz|); forward optimum minimum is 0.55
BACKOFF = 1e-6            # inequality rows g >= BACKOFF: IPOPT meets g >= 0 only to ~1e-8, and the
                          # inverse allocation is undefined (NaN) for any thrust < 0, so active rows
                          # must be strictly feasible for the independent audit (1e-6 * 80 N = 8e-5 N)
EXACT_HESSIAN_THRUST_FLOOR_N = 1e-6   # below the 8e-5 N thrust back-off, so feasible values are unchanged
HEIGHT_SUBDIVISIONS = 6   # height rows at 6 sub-points per knot interval
GAUSS_ORDER = 8           # per height sub-interval (integrand is smooth within a knot span)


@dataclass
class LiftedResult:
    q: np.ndarray                   # flat-spline decision vector (reference.flat_spline layout)
    alpha_rad: np.ndarray
    phases: np.ndarray
    duration_s: float
    status: str
    success: bool
    iterations: int
    wall_s: float
    stats: dict[str, Any] = field(default_factory=dict)
    max_constraint_violation: float = math.nan


def physical_phases(cfg, extra=()) -> np.ndarray:
    """The same node set as ocp.derivatives.flat_constraints (mesh U dense grid U path witnesses)."""
    return np.unique(np.r_[np.linspace(0, 1, cfg.mesh_points), np.linspace(0, 1, cfg.dense_physical_grid_count or 65),
                           np.asarray(list(extra), dtype=float)])


def _height_layout(intervals: int, extra=()):
    """Height rows at uniform sub-points plus exchange witnesses; Gauss points per sub-interval for the integral."""
    edges = np.unique(np.r_[np.linspace(0, 1, intervals*HEIGHT_SUBDIVISIONS+1), np.asarray(list(extra), dtype=float)])
    nodes, weights = np.polynomial.legendre.leggauss(GAUSS_ORDER)
    pts, wts, owner = [], [], []
    for i, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        pts.extend(.5*(a+b)+.5*(b-a)*nodes)
        wts.extend(.5*(b-a)*weights)
        owner.extend([i]*GAUSS_ORDER)
    return edges, np.asarray(pts), np.asarray(wts), np.asarray(owner)


def height_integral_expression(cv, cg, T, intervals: int, order: int, position_order: int = 20):
    """J_h = T^3 int_0^1 I(s)^2 ds, I(s) = int_0^s V sin(gamma); the quadrature of
    reference.objectives.spline_height_integral (same nodes, so the same value to roundoff)."""
    import casadi as ca
    from dr_tailsitter.reference.objectives import _spline_height_kernel
    _phase, mass, full_mass, full_basis, partial_mass, partial_basis = _spline_height_kernel(intervals, int(order),
                                                                                             int(position_order))

    def integrand(basis):
        flat = ca.DM(basis.reshape(-1, basis.shape[-1]))
        return ca.mtimes(flat, cv)*ca.sin(ca.mtimes(flat, cg))

    full = ca.reshape(integrand(full_basis), full_basis.shape[1], full_basis.shape[0]).T   # intervals x position_order
    increments = ca.sum2(ca.DM(full_mass)*full)
    prefix = ca.vertcat(0, ca.cumsum(increments)[:-1])
    n_span, n_obj, n_pos = partial_basis.shape[:3]
    partial = ca.reshape(integrand(partial_basis), n_pos, n_span*n_obj).T                 # (span*obj) x position_order
    ih = ca.kron(prefix, ca.DM.ones(n_obj, 1))+ca.sum2(ca.DM(partial_mass.reshape(-1, n_pos))*partial)
    return T**3*ca.sum1(ca.DM(np.asarray(mass).reshape(-1))*ih**2)


class LiftedFlatOCP:
    """Build and solve the lifted NLP for one direction/objective configuration."""

    def __init__(self, physics, cfg, *, kappa_min: float = KAPPA_MIN, extra_phases=(), thrust_floor_N: float | None = None,
                 elevator_kink_width: float | None = None):
        """thrust_floor_N=None uses the physics adapter's kernel (limited-memory Hessian only); a floor such as
        EXACT_HESSIAN_THRUST_FLOOR_N builds a kernel whose second derivatives are finite for exact Hessians.
        elevator_kink_width is the declared smoothed-DCM planning variant of aircraft.implicit.ImplicitKernel;
        acceptance (audit, dense verification, plant replay) always uses the original table."""
        import casadi as ca
        if cfg.parameterization != 'flat_spline':
            raise ValueError('lifted transcription is defined for the flat_spline parameterization')
        if cfg.objective_kind not in ('shortest_time', 'minimum_height_deviation_integral',
                                      'time_plus_weighted_height_integral'):
            raise NotImplementedError(f'objective {cfg.objective_kind!r} not implemented in the lifted transcription')
        self.physics, self.cfg, self.kappa_min = physics, cfg, float(kappa_min)
        p, g = physics.params, float(physics.params.g)
        n_int = int(cfg.spline_intervals)
        vp, gp, null = endpoint_elimination(cfg.direction, interval_count=n_int)
        nf = null.shape[1]
        self.nf = nf
        self.phases = physical_phases(cfg, extra_phases)
        N = len(self.phases)

        free = ca.MX.sym('free', 2*nf)
        tau = ca.MX.sym('T_scaled')           # T / TIME_DECISION_SCALE, as in the flat-spline decision
        alpha = ca.MX.sym('alpha', N)
        T = TIME_DECISION_SCALE*tau
        cv = ca.DM(vp)+ca.mtimes(ca.DM(null), VELOCITY_FREE_SCALE*free[:nf])
        cg = ca.DM(gp)+ca.mtimes(ca.DM(null), GAMMA_FREE_SCALE*free[nf:])

        # Flat outputs and physical-time derivatives at the physical nodes.
        jets_v, jets_g = [], []
        for r in range(5):
            B = ca.DM(basis_matrix(self.phases, r, interval_count=n_int))
            jets_v.append(ca.mtimes(B, cv)/T**r)
            jets_g.append(ca.mtimes(B, cg)/T**r)
        V, gam = jets_v[0], jets_g[0]
        rows = [V, gam, jets_v[1]/g, V*jets_g[1]/g]
        for r in range(1, 4):
            rows.append(jets_v[r+1]/g)
            rows.append(sum(comb(r, i)*jets_v[i]*jets_g[r-i+1] for i in range(r+1))/g)
        xi = ca.horzcat(*rows)                               # N x 10: V,gamma,nx,nz,jx,jz,kx,kz,lx,lz
        bracket = None
        tail = 0.0
        if thrust_floor_N is None and elevator_kink_width is None:
            kernel = physics.implicit_kernel().function.map(N)
        else:
            from dr_tailsitter.aircraft.implicit import ImplicitKernel
            local = ImplicitKernel(physics.params, physics.aero, thrust_floor_N=thrust_floor_N or 1e-300,
                                   elevator_kink_width=elevator_kink_width)
            kernel = local.function.map(N)
            if local.bracket is not None:
                bracket = local.bracket.map(N)
                tail = local.bracket_relative_tail
        out, F, Fg, _target, _B = kernel(ca.horzcat(alpha, xi).T)
        out = out.T                                          # N x 15 kernel fields
        kappa = ca.reshape(Fg, 11, N)[0, :].T                # dF/dalpha per node (map concatenates 1x11 rows)
        cfgp = physics.config
        ts = max(1., abs(cfgp.thrust_max_N))
        ds = max(1., abs(math.radians(cfgp.elevator_max_deg)))
        thrust, delta, thrust_c, delta_c, delta_dot = out[:, 7], out[:, 11], out[:, 13], out[:, 14], out[:, 12]
        force_scale = p.m*g*(1+ca.fabs(xi[:, 2])+ca.fabs(xi[:, 3]))
        dmin, dmax = math.radians(cfgp.elevator_min_deg), math.radians(cfgp.elevator_max_deg)
        aero = physics.aero

        equality = [ca.vec(F.T)/(p.m*g)]
        eq_names = ['trim_residual']*N
        ineq, ineq_names = [], []

        def add(name, expr):
            ineq.append(ca.vec(expr))
            ineq_names.extend([name]*int(expr.numel()))

        # Same normalized margins as ocp.derivatives._physical_values_and_fields (>= 0).
        add('thrust_lower', (thrust-cfgp.thrust_min_N)/ts)
        add('thrust_upper', (cfgp.thrust_max_N-thrust)/ts)
        add('elevator_lower', (delta-dmin)/ds)
        add('elevator_upper', (dmax-delta)/ds)
        # Declared NLP-only thrust-command margin (OCPConfig.thrust_command_margin_N, default 0).
        tcm = float(cfg.thrust_command_margin_N)
        add('thrust_command_lower', (thrust_c-cfgp.thrust_min_N-tcm)/ts)
        add('thrust_command_upper', (cfgp.thrust_max_N-thrust_c-tcm)/ts)
        # Smoothed-DCM variant: the smoothed delta differs from the table by at most max|dm| eps ln2 (at a kink),
        # and a bracket slope keeps a relative logistic tail; the command rows are tightened by both bounds
        # (the tail through tau_e * rate limit) to stay conservative for the original table.
        cmin, cmax = dmin, dmax
        if elevator_kink_width is not None:
            slopes = np.diff(aero.elevator_rad)/np.diff(aero.dcm)
            self.command_margin_rad = float(np.max(np.abs(np.diff(slopes))))*float(elevator_kink_width)*math.log(2)
            if cfgp.elevator_rate_limit_degps is not None:
                self.command_margin_rad += tail*physics.params.actuator.tau_elevator_s*math.radians(cfgp.elevator_rate_limit_degps)
            cmin, cmax = dmin+self.command_margin_rad, dmax-self.command_margin_rad
        # Declared NLP-only margin (OCPConfig.elevator_command_margin_deg, default 0).
        cmin, cmax = cmin+math.radians(cfg.elevator_command_margin_deg), cmax-math.radians(cfg.elevator_command_margin_deg)
        add('elevator_command_lower', (delta_c-cmin)/ds)
        add('elevator_command_upper', (cmax-delta_c)/ds)
        if cfgp.elevator_rate_limit_degps is not None:
            rate = math.radians(cfgp.elevator_rate_limit_degps-cfg.elevator_rate_margin_degps)
            # |delta_dot| <= rate written as two smooth rows (same feasible set as 1-|.|/rate >= 0).
            add('elevator_rate_upper', 1-delta_dot/rate)
            add('elevator_rate_lower', 1+delta_dot/rate)
        if cfgp.thrust_rate_limit_Nps is not None:
            add('thrust_rate_upper', 1-out[:, 8]/cfgp.thrust_rate_limit_Nps)
            add('thrust_rate_lower', 1+out[:, 8]/cfgp.thrust_rate_limit_Nps)
        if bracket is not None:
            rows = bracket(ca.horzcat(alpha, xi).T).T            # N x 4: (delta_c, delta_dot) for left, right slopes
            for side, col in (('left', 0), ('right', 2)):
                add(f'elevator_command_lower_{side}', (rows[:, col]-cmin)/ds)
                add(f'elevator_command_upper_{side}', (cmax-rows[:, col])/ds)
                if cfgp.elevator_rate_limit_degps is not None:
                    add(f'elevator_rate_upper_{side}', 1-(1+tail)*rows[:, col+1]/rate)
                    add(f'elevator_rate_lower_{side}', 1+(1+tail)*rows[:, col+1]/rate)
        add('allocation_table_lower', delta-float(aero.elevator_rad[0]))
        add('allocation_table_upper', float(aero.elevator_rad[-1])-delta)
        add('regular_branch_kappa', kappa/force_scale-self.kappa_min)

        gmin, gmax = math.radians(cfgp.gamma_min_deg), math.radians(cfgp.gamma_max_deg)
        if cfg.state_bound_mode == 'sampled_path':
            # V(t) and gamma(t) at every physical point (and the dense verification between them).
            add('speed_lower', V-float(physics.params.minimum_speed_mps))
            add('speed_upper', float(cfg.maximum_speed_mps)-V)
            add('gamma_lower', gam-gmin)
            add('gamma_upper', gmax-gam)
        else:
            if abs(gmin+math.pi/2) > 1e-12 or abs(gmax-math.pi/2) > 1e-12:
                raise ValueError('a non-default gamma range requires state_bound_mode="sampled_path"')
            # Spline coefficient bounds (variable rows only), as FlatSplineTrajectory.optimization_coefficient_inequalities.
            mask = _variable_coefficient_bound_mask(n_int)
            coeff_rows = ca.vertcat(cv-0.5, 25.0-cv, cg+math.pi/2, math.pi/2-cg)
            keep = [i for i, m in enumerate(mask) if m]
            add('spline_coefficients', coeff_rows[keep])
        # Declared motion range (None = not imposed); theta = gamma + alpha on the continued branch.
        theta, qrate = out[:, 3], out[:, 4]
        if cfg.theta_min_deg is not None:
            add('theta_lower', theta-math.radians(cfg.theta_min_deg))
        if cfg.theta_max_deg is not None:
            add('theta_upper', math.radians(cfg.theta_max_deg)-theta)
        if cfg.q_max_degps is not None:
            qs = math.radians(cfg.q_max_degps)
            add('q_upper', 1-qrate/qs)
            add('q_lower', 1+qrate/qs)
        if cfg.alpha_min_deg is not None:
            add('alpha_lower', alpha-math.radians(cfg.alpha_min_deg))
        if cfg.alpha_max_deg is not None:
            add('alpha_upper', math.radians(cfg.alpha_max_deg)-alpha)
        if cfg.pitch_variation_max_deg is not None:
            # Cumulative pitch rotation (task condition): trapezoid of sqrt(q^2+eps^2) over the physical points.
            eps = math.radians(float(cfg.pitch_variation_smooth_degps))
            ds_phase = ca.DM(np.diff(np.asarray(self.phases, float)))
            aq = ca.sqrt(qrate*qrate+eps*eps)
            variation = T*ca.sum1(ds_phase*(aq[:-1]+aq[1:])/2)
            add('pitch_variation', 1-variation/math.radians(float(cfg.pitch_variation_max_deg)))

        # Height and horizontal position by Gauss quadrature of V[cos, sin] in normalized time.
        edges, hp, hw, owner = _height_layout(n_int, extra_phases)
        Bh = ca.DM(basis_matrix(hp, 0, interval_count=n_int))
        vh, gh = ca.mtimes(Bh, cv), ca.mtimes(Bh, cg)
        spans = [np.flatnonzero(owner == i).tolist() for i in range(len(edges)-1)]
        inc_h = [ca.sum1(ca.DM(hw[k])*vh[k]*ca.sin(gh[k])) for k in spans]
        inc_x = [ca.sum1(ca.DM(hw[k])*vh[k]*ca.cos(gh[k])) for k in spans]
        h0 = float(cfg.initial_height_m)
        heights = h0+T*ca.cumsum(ca.vertcat(*inc_h))
        heights = ca.vertcat(h0, heights)
        px_end = T*ca.sum1(ca.vertcat(*inc_x))
        if cfg.minimum_height_limit_m is not None:
            add('height_lower', heights-cfg.minimum_height_limit_m)
        if cfg.maximum_height_limit_m is not None:
            add('height_upper', cfg.maximum_height_limit_m-heights)
        add('horizontal_progress', px_end-float(cfg.terminal_px_min_m))
        if cfg.enforce_terminal_height:
            target = cfg.terminal_height_target_m if cfg.terminal_height_target_m is not None else cfg.initial_height_m
            equality.append((heights[-1]-float(target))/100.0)
            eq_names.append('terminal_height')

        if cfg.objective_kind == 'shortest_time':
            objective = tau
        elif cfg.objective_kind == 'time_plus_weighted_height_integral':
            # J'/10 = tau + w Jh/10: the same 1/10 scaling as the minimum-time objective.
            objective = tau+float(cfg.time_height_weight)/TIME_DECISION_SCALE*height_integral_expression(
                cv, cg, T, n_int, cfg.height_integral_order)
        else:
            objective = cfg.primary_solver_factor*height_integral_expression(cv, cg, T, n_int, cfg.height_integral_order)

        x = ca.vertcat(free, tau, alpha)
        g_all = ca.vertcat(*equality, *ineq)
        self.n_eq = int(sum(int(e.numel()) for e in equality))
        self.names = eq_names+ineq_names
        self._nlp = {'x': x, 'f': objective, 'g': g_all}
        self._eval = ca.Function('lifted_eval', [x], [objective, g_all, ca.horzcat(alpha, xi), out, kappa/force_scale])
        lb_alpha = float(aero.domain.alpha_min_rad)
        ub_alpha = float(np.nextafter(aero.domain.alpha_max_rad, lb_alpha))
        self.lbx = np.r_[np.full(2*nf, -np.inf), cfg.tf_min_s/TIME_DECISION_SCALE, np.full(N, lb_alpha)]
        self.ubx = np.r_[np.full(2*nf, np.inf), cfg.tf_max_s/TIME_DECISION_SCALE, np.full(N, ub_alpha)]
        # State-domain rows need no back-off (the back-off guards the thrust/allocation rows, undefined for
        # T < 0); V and gamma sit exactly on their bounds at the fixed endpoints and within ~(1-s)^5 of them nearby.
        exact = {'speed_lower', 'speed_upper', 'gamma_lower', 'gamma_upper'}
        self.lbg = np.r_[np.zeros(self.n_eq), [0.0 if n in exact else BACKOFF for n in ineq_names]]
        self.ubg = np.r_[np.zeros(self.n_eq), np.full(int(g_all.numel())-self.n_eq, np.inf)]

    # ------------------------------------------------------------------
    def alpha_guess(self, q: np.ndarray) -> np.ndarray:
        """Initial alpha per node: a regular positive-thrust root, continued in |alpha| change.

        Only an initial guess; IPOPT does not require it to be feasible.
        """
        x = np.r_[q[:2*self.nf], q[2*self.nf], np.zeros(len(self.phases))]
        xi = np.asarray(self._eval(x)[2])[:, 1:]
        p, aero = self.physics.params, self.physics.aero
        out, prev = [], None
        for row in xi:
            roots = alpha_roots(row[:2], row[2:4], p, aero, scan_points=721)
            good = [r for r in roots if r.thrust_N >= 0 and r.F_alpha_N > 0] or roots
            if not good:
                out.append(0.0 if prev is None else prev)
                continue
            key = (lambda r: abs(r.alpha_rad)) if prev is None else (lambda r: abs(r.alpha_rad-prev))
            prev = float(min(good, key=key).alpha_rad)
            out.append(prev)
        return np.asarray(out)

    def solve(self, q0: np.ndarray, *, alpha0: np.ndarray | None = None, max_iter: int = 3000,
              tol: float = 1e-8, print_level: int = 0, output_file: str | None = None,
              max_wall_time: float = 1800., hessian: str = 'limited-memory') -> LiftedResult:
        """IPOPT solve. hessian='limited-memory' (quasi-Newton) is the default because the
        kernel's slipstream term sqrt(max(T, 1e-300)) has an overflowing second derivative
        wherever an iterate requires T <= 0; first derivatives stay finite there.
        """
        import casadi as ca
        q0 = np.asarray(q0, float).reshape(-1)
        a0 = self.alpha_guess(q0) if alpha0 is None else np.asarray(alpha0, float)
        x0 = np.r_[q0[:2*self.nf], q0[2*self.nf], a0]
        opts = {'ipopt.max_iter': int(max_iter), 'ipopt.tol': float(tol), 'ipopt.print_level': int(print_level),
                'ipopt.mu_strategy': 'adaptive', 'ipopt.max_wall_time': float(max_wall_time),
                'ipopt.nlp_scaling_method': 'gradient-based', 'ipopt.hessian_approximation': hessian,
                'print_time': 0}
        if output_file:
            opts.update({'ipopt.output_file': output_file, 'ipopt.file_print_level': 5})
        solver = ca.nlpsol('lifted_flat_ocp', 'ipopt', self._nlp, opts)
        tic = time.perf_counter()
        sol = solver(x0=x0, lbx=self.lbx, ubx=self.ubx, lbg=self.lbg, ubg=self.ubg)
        wall = time.perf_counter()-tic
        stats = solver.stats()
        x = np.asarray(sol['x']).reshape(-1)
        g = np.asarray(sol['g']).reshape(-1)
        viol = float(max(np.max(np.abs(g[:self.n_eq])), np.max(np.maximum(0, -g[self.n_eq:])), 0.))
        q = np.r_[x[:2*self.nf], x[2*self.nf], 0.0]
        return LiftedResult(q=q, alpha_rad=x[2*self.nf+1:], phases=self.phases,
                            duration_s=float(x[2*self.nf]*TIME_DECISION_SCALE), status=str(stats.get('return_status')),
                            success=bool(stats.get('success')), iterations=int(stats.get('iter_count', -1)),
                            wall_s=wall, stats={k: v for k, v in stats.items() if isinstance(v, (int, float, str, bool))},
                            max_constraint_violation=viol)

    def evaluate(self, q: np.ndarray, alpha: np.ndarray) -> dict[str, Any]:
        """Objective, constraint vector and per-family minimum margin at a lifted point."""
        x = np.r_[q[:2*self.nf], q[2*self.nf], alpha]
        f, g, _xi, _out, kappa = self._eval(x)
        g = np.asarray(g).reshape(-1)
        fam: dict[str, float] = {}
        for name, value in zip(self.names, g):
            v = -abs(value) if name in ('trim_residual', 'terminal_height') else value
            fam[name] = min(fam.get(name, math.inf), float(v))
        return dict(objective=float(f), families=fam, kappa_min=float(np.min(np.asarray(kappa))))


def audit_unknown_sigmas(reference, physics, cfg, witness_sigmas=()) -> list[float]:
    """Normalized times where ocp.solve's dense audit cannot evaluate a point.

    Mirrors dense_physical_audit's query (same times, same left-node branch
    anchor) and execution replay. Such points are typically small inter-node
    violations whose value is undefined (negative thrust or a pitch moment
    beyond the elevator table makes the allocation NaN), so the finite worst
    violation never names them; they are added as exchange nodes too.
    """
    from dr_tailsitter.ocp.audit import audit_branch_anchor, independent_audit_times
    count = int(cfg.dense_physical_grid_count) if int(cfg.dense_physical_grid_count) > 0 else max(17, 4*len(reference.times_s)+1)
    times = independent_audit_times(reference, count, extra_normalized_times=tuple(witness_sigmas))
    out = []
    for t, s in zip(times, reference.samples_at_times(times, include_inverse=False)):
        jets = [np.asarray([s[x], s[y]]) for x, y in (('nx', 'nz'), ('jx', 'jz'), ('kx', 'kz'), ('ellx', 'ellz'))]
        try:
            query = physics.reference(s['V_mps'], s['gamma_rad'], *jets, branch_anchor=audit_branch_anchor(reference, float(t)))
            r = query.result
            ok = r is not None and query.model_valid and r.model_valid
            if ok:
                state = np.asarray([s['V_mps'], s['gamma_rad'], r.theta_rad, r.q_radps, r.thrust_N, math.degrees(r.delta_e_rad)])
                command = np.asarray([r.thrust_command_N, math.degrees(r.delta_command_rad)])
                ok = bool(np.all(np.isfinite(physics.execution_rhs(state, command))))
        except (ValueError, FloatingPointError, ZeroDivisionError):
            ok = False
        if not ok:
            out.append(float(np.clip((t-reference.times_s[0])/max(reference.Tf_s, 1e-12), 0, 1)))
    return out


def dense_violation_phases(dense: dict, *, threshold: float = 1e-3, separation: float = 0.01) -> list[float]:
    """Worst phase of every contiguous run where a dense native-unit violation exceeds threshold."""
    phases, out = dense['phases'], []
    for values in dense['native'].values():
        bad = np.flatnonzero(np.nan_to_num(values, nan=np.inf) > threshold)
        if not bad.size:
            continue
        for run in np.split(bad, np.flatnonzero(np.diff(bad) > 1)+1):
            v = np.nan_to_num(values[run], nan=np.inf)
            out.append(float(phases[run[int(np.argmax(v))]]))
    out = sorted(out)
    return [s for i, s in enumerate(out) if i == 0 or s-out[i-1] > separation]


def validated_exchange_phases(values):
    """Validate prior original-model witnesses before using them as initial constraint nodes."""
    a = np.asarray(tuple(values), dtype=float)
    if a.ndim != 1 or np.any(~np.isfinite(a)) or np.any((a < 0.0) | (a > 1.0)):
        raise ValueError("initial exchange phases must be finite and within [0, 1]")
    return sorted(set(map(float, a)))


def solve_with_exchange(physics, demand, cfg, q0, *, max_rounds: int | None = None, log=print,
                        kappa_min: float = KAPPA_MIN, verify_count: int = 0, elevator_kink_width: float | None = None,
                        exchange_threshold: float = 1e-3, stop_tolerance: float | None = None,
                        exchange_cluster: tuple[int, float] = (0, 0.0), on_round=None,
                        initial_extra_phases=(), **solve_options):
    """Lifted IPOPT solve plus the exchange rounds of ocp.solve.solve_ocp.

    After each solve the candidate is rebuilt with ocp.solve and audited
    independently. As in solve_ocp, the worst continuous physical violation
    time and any height-band violation time are added as constraint nodes and
    the problem is re-solved from the previous solution. Returns the final
    result, audit and round history.

    verify_count > 0 additionally runs ocp.verification.dense_inverse on that
    many phases (branch-continued from the lifted nodes); the worst phase of
    every violating run is added as a node too, and the loop stops only when
    both the audit and the dense verification pass. The audit label itself is
    not changed; the dense summary is recorded per round.

    exchange_threshold is the native-unit dense violation (N, deg, deg/s, m/s) above which a run's worst
    phase becomes a node. stop_tolerance (default None: stop at acceptance) additionally keeps exchanging
    until every dense native violation is <= stop_tolerance. exchange_cluster = (n, width) adds n further
    nodes on each side of every exchanged dense phase, spaced by width (normalized time): a violation at a
    moving event (e.g. a table breakpoint crossing while a command rides its bound) stays covered when the
    re-solve shifts it slightly.
    """
    from dr_tailsitter.ocp.audit import audit_candidate
    from dr_tailsitter.ocp.transcription import DirectTranscription
    transcription = DirectTranscription(physics, demand, cfg)
    rounds = int(cfg.max_exchange_rounds if max_rounds is None else max_rounds)
    extra, history, q, alpha_prev, phases_prev = validated_exchange_phases(initial_extra_phases), [], np.asarray(q0, float), None, None
    result = audit = None
    for k in range(rounds):
        floor = EXACT_HESSIAN_THRUST_FLOOR_N if solve_options.get('hessian') == 'exact' else None
        problem = LiftedFlatOCP(physics, cfg, kappa_min=kappa_min, extra_phases=extra, thrust_floor_N=floor,
                                elevator_kink_width=elevator_kink_width)
        alpha0 = None if alpha_prev is None else np.interp(problem.phases, phases_prev, alpha_prev)
        opts = dict(solve_options)
        if opts.get('output_file'):
            opts['output_file'] = str(opts['output_file']).format(round=k)
        result = problem.solve(q, alpha0=alpha0, **opts)
        reference = transcription.reference_from_q(result.q, planner_status='lifted_ipopt_candidate', evaluate_inverse=True,
                                                   metadata={'solver': 'lifted_ipopt', 'exchange_round': k})
        audit, _sep = audit_candidate(reference, physics, demand, cfg, candidate_q=result.q,
                                       reported_objective=transcription.primary_objective_value(result.q),
                                       path_witness_times=extra)
        physical = audit.get('continuous_physical_audit', {})
        height = audit.get('height_task', {})
        new = []
        if physical.get('worst_time_s') is not None and float(physical.get('max_constraint', -math.inf)) > 1e-7:
            new.append(float(physical['worst_time_s']))
        ceiling = cfg.maximum_height_limit_m
        if ceiling is not None and height.get('maximum_height_m', -math.inf) > ceiling+1e-6:
            new.append(float(height['maximum_time_s']))
        if cfg.minimum_height_limit_m is not None and height.get('minimum_height_m', math.inf) < cfg.minimum_height_limit_m-1e-6:
            new.append(float(height['minimum_time_s']))
        sig = [float(np.clip((t-reference.times_s[0])/max(reference.Tf_s, 1e-12), 0, 1)) for t in new]
        unknown = []
        if not audit.get('passed') and physical.get('status') == 'unknown':
            unknown = audit_unknown_sigmas(reference, physics, cfg, extra)
            if not verify_count:
                # One node per contiguous unknown run is enough; refine again next round if needed.
                sig += [u for i, u in enumerate(unknown) if i == 0 or u-unknown[i-1] > 0.02]
        dense = certification = accepted = None
        if verify_count:
            from dr_tailsitter.ocp.verification import acceptance, certify_audit_unknowns, dense_inverse
            dense = dense_inverse(physics, cfg, result.q, problem.phases, result.alpha_rad, count=verify_count)
            worst = dense_violation_phases(dense, threshold=exchange_threshold)
            n_side, width = int(exchange_cluster[0]), float(exchange_cluster[1])
            sig += [float(np.clip(s+j*width, 0.0, 1.0)) for s in worst for j in range(-n_side, n_side+1)]
            # Mesh nodes whose inverse failed make reference.success (node_physical_feasible) false.
            failed_nodes = [float(np.clip((t-reference.times_s[0])/max(reference.Tf_s, 1e-12), 0, 1))
                            for t, p in zip(reference.times_s, reference.points) if not p.query.model_valid]
            if unknown or failed_nodes:
                # Unevaluable audit points are certified against the continued branch instead of being
                # added as nodes: a node cannot repair the audit's own branch selection.
                certification = certify_audit_unknowns(physics, reference, dense, sorted(set(unknown+failed_nodes)))
                certification['failed_mesh_nodes'] = failed_nodes
            accepted = acceptance(audit, dense, certification)
        sig = sorted({s for s in sig if all(abs(s-o) > 1e-10 for o in list(extra)+list(problem.phases))})
        history.append(dict(round=k, status=result.status, iterations=result.iterations, wall_s=result.wall_s,
                            T=result.duration_s, nodes=len(problem.phases), audit_passed=bool(audit.get('passed')),
                            max_physical=physical.get('max_constraint'), worst=physical.get('worst_constraint'),
                            added=sig, dense=None if dense is None else dense['summary'],
                            unknown_certification=certification, acceptance=accepted))
        if on_round is not None:
            # Lets a caller persist every round (long levels must not lose a converged round to a later failure).
            on_round(k, result, problem.phases, history[-1])
        dense_note = '' if dense is None else (f', dense {"passed" if dense["summary"]["passed"] else "failed"} '
                                               f'{max(dense["summary"]["max_native_violation"].values()):.3g}'
                                               + ('' if certification is None else
                                                  f', unknown certified {certification["certified"]}/{certification["count"]}')
                                               + f', accepted {accepted["passed"]}')
        log(f'  round {k}: {result.status}, iter {result.iterations}, {result.wall_s:.1f} s, T={result.duration_s:.6f}, '
            f'audit {"passed" if audit.get("passed") else "failed"}, worst {physical.get("worst_constraint")} '
            f'{physical.get("max_constraint")}{dense_note}, add {sig}')
        done = audit.get('passed') if accepted is None else accepted['passed']
        if done and stop_tolerance is not None and dense is not None:
            done = max(dense['summary']['max_native_violation'].values()) <= float(stop_tolerance)
        if done or not result.success or not sig:
            break
        extra = sorted(extra+sig)
        q, alpha_prev, phases_prev = result.q, result.alpha_rad, problem.phases
    return result, audit, history


__all__ = ['LiftedFlatOCP', 'LiftedResult', 'physical_phases', 'solve_with_exchange', 'KAPPA_MIN']
