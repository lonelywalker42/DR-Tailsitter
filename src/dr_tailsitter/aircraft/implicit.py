"""中文说明：同一气动公式的局部隐函数 AD 内核；根选择仍由 inverse 负责。

输入为 alpha(rad), V(m/s), gamma(rad), a/j/k/ell(归一机动时间 jets)。
通过总时间导数算子重建完整 Xi，并对同一正则根求局部 Jacobian。
分段线性舵效使用原表的右侧区间；域外值只用于诊断，不给可行标签。
"""
from __future__ import annotations

import math
import numpy as np

FIELDS = ("alpha_dot_radps", "alpha_ddot_radps2", "alpha_d3_radps3", "theta_rad",
          "q_radps", "qdot_radps2", "qddot_radps3", "thrust_N", "thrust_dot_Nps",
          "tau_Nm", "taudot_Nmps", "delta_e_rad", "delta_edot_radps",
          "thrust_command_N", "delta_command_rad")


class ImplicitKernel:
    """固定模型的精确表达式缓存；不对求根过程或分支选择做 AD。"""

    BRACKET_SHIFT = 8.0   # kink shift of the bracketing slopes, in units of elevator_kink_width (logistic tail e^-8)

    def __init__(self, params, aero, *, thrust_floor_N: float = 1e-300, elevator_kink_width: float | None = None):
        """thrust_floor_N only guards sqrt(T) in the slipstream speed; values for T >= floor are unchanged.
        The default keeps the historical graph; the lifted exact-Hessian mode passes a floor (e.g. 1e-6 N)
        so second derivatives stay finite at infeasible (T <= 0) iterates.

        elevator_kink_width=None is the original piecewise-linear DCM inverse, whose slope (and hence
        delta_dot and delta_command) jumps at every table breakpoint. A positive width eps (in DCM units)
        is a declared planning-model variant: g(t) = delta_0 + m_0 (t-c_0) + sum_i (m_i-m_{i-1}) r(t-c_i)
        with the softplus r(u) = eps log(1+exp(u/eps)), i.e. the same table with each kink smoothed. It is
        monotone, C-infinity, differs from the table by at most |m_i-m_{i-1}| eps ln2 at a breakpoint and
        by an exponentially small amount away from it."""
        import casadi as ca
        self.params, self.aero = params, aero
        w = ca.SX.sym("xi", 11)
        alpha, V, gamma, nx, nz, jx, jz, kx, kz, lx, lz = ca.vertsplit(w)
        def fit(coeff):
            return sum(float(a) * ca.sin(float(b) * alpha * (180 / math.pi) + float(c))
                       for a, b, c in np.asarray(coeff).reshape(-1, 3))
        scale = .5 * params.rho * params.S * V**2
        D, L, Ma = scale * fit(aero.cDfit), scale * fit(aero.cLfit), scale * params.c * fit(aero.cmfit)
        X = params.m * params.g * (nx + ca.sin(gamma)) + D
        Z = params.m * params.g * (nz + ca.cos(gamma)) - L
        F = X * ca.sin(alpha) - Z * ca.cos(alpha)
        Fg = ca.jacobian(F, w)
        flow0 = ca.vertcat(0, params.g*nx, params.g*nz/V, jx, jz, kx, kz, lx, lz, 0, 0)
        ad = -ca.mtimes(Fg, flow0) / Fg[0]
        flow = ca.vertcat(ad, flow0[1:])
        def dt(expression):
            return ca.mtimes(ca.jacobian(expression, w), flow)
        add, a3 = dt(ad), dt(dt(ad))
        gd = params.g*nz/V
        q, qd, qdd = gd+ad, dt(gd)+add, dt(dt(gd))+a3
        T = X*ca.cos(alpha)+Z*ca.sin(alpha)
        Td = dt(T)
        tau, taud = params.Jy*qd-Ma, params.Jy*qdd-dt(Ma)
        induced = ca.sqrt(ca.fmax(T, float(thrust_floor_N))/(2*params.rho*params.prop_area_m2))
        effective = V*ca.cos(alpha)+induced
        B = .5*params.rho*params.S*params.c*effective**2
        target = tau/B
        grid, vals = np.asarray(aero.elevator_rad), np.asarray(aero.dcm)
        if np.any(np.diff(vals) <= 0):
            raise ValueError("implicit kernel requires the original monotone DCM table")
        if elevator_kink_width is None:
            delta = float(grid[-2])+(target-float(vals[-2]))*float((grid[-1]-grid[-2])/(vals[-1]-vals[-2]))
            for i in range(len(grid)-3, -1, -1):
                local = float(grid[i])+(target-float(vals[i]))*float((grid[i+1]-grid[i])/(vals[i+1]-vals[i]))
                delta = ca.if_else(target < float(vals[i+1]), local, delta)
        else:
            eps = float(elevator_kink_width)
            if not eps > 0:
                raise ValueError("elevator_kink_width must be positive")
            slopes = np.diff(grid)/np.diff(vals)
            delta = float(grid[0])+float(slopes[0])*(target-float(vals[0]))
            for i in range(1, len(slopes)):
                u = target-float(vals[i])
                # Stable softplus: max(u,0) + eps log(1+exp(-|u|/eps)).
                delta = delta+float(slopes[i]-slopes[i-1])*(ca.fmax(u, 0)+eps*ca.log1p(ca.exp(-ca.fabs(u)/eps)))
            # Bracketing rows: within a few eps of a kink the original slope is the left or the right
            # segment slope. The smoothed slope with every kink shifted right (left) by
            # BRACKET_SHIFT*eps reproduces the left (right) one there, so imposing the command/rate
            # rows with both bounds the original piecewise-linear delta_dot on both sides of a jump.
            target_dot = dt(target)
            bracket = []
            # The shift must stay well inside a table segment, or a bracket skips the middle slope.
            reach = min(self.BRACKET_SHIFT*eps, 0.25*float(np.min(np.diff(vals))))
            # Relative bound on the logistic tail left in a bracket slope: rate rows are tightened by it.
            self.bracket_relative_tail = float(1/(1+math.exp(reach/eps))*np.max(np.abs(np.diff(slopes)))/np.min(np.abs(slopes)))
            self.value_error_bound_rad = float(np.max(np.abs(np.diff(slopes))))*eps*math.log(2)
            for shift in (+reach, -reach):
                slope = float(slopes[0])
                for i in range(1, len(slopes)):
                    u = target-float(vals[i])-shift
                    slope = slope+float(slopes[i]-slopes[i-1])*(1+ca.tanh(u/(2*eps)))/2
                rate = slope*target_dot
                bracket += [delta+params.actuator.tau_elevator_s*rate, rate]
            self.bracket = ca.Function("dcm_bracket", [w], [ca.vertcat(*bracket)])
        if elevator_kink_width is None:
            self.bracket = None
        deltad = dt(delta)
        output = ca.vertcat(ad, add, a3, gamma+alpha, q, qd, qdd, T, Td, tau, taud,
                            delta, deltad, T+params.actuator.tau_thrust_s*Td,
                            delta+params.actuator.tau_elevator_s*deltad)
        raw = ca.jacobian(output, w)
        implicit = ca.horzcat(-Fg[1:5]/Fg[0], ca.SX.zeros(1, 6))
        jac = raw[:, 1:]+ca.mtimes(raw[:, 0], implicit)
        self.function = ca.Function("complete_Xi", [w], [output, F, Fg, target, B])
        self.derivative = ca.Function("complete_Xi_local_jacobian", [w], [jac])
        self.batch_functions = {}

    def values(self, alpha, values):
        """返回完整逆量、隐根残差/梯度和舵效域信息；无舍入或插值近似。"""
        out, F, grad, target, B = self.function(np.r_[alpha, values])
        return np.asarray(out).reshape(-1), float(F), np.asarray(grad).reshape(-1), float(target), float(B)

    def jacobian(self, query, values):
        """在已选择正则根上求 15×10 Jacobian；域外/分配失败应由调用者回退。"""
        if not query.model_valid or query.result is None or not math.isfinite(query.result.delta_edot_radps):
            raise ValueError("local inverse Jacobian unavailable outside the regular allocation domain")
        return np.asarray(self.derivative(np.r_[query.result.alpha_rad, values]), dtype=float)

    def reconstruct(self, values, alpha, branch_id, constraints):
        """以原约束定义装配 InverseResult；不外推有效物理模型域。"""
        from dr_tailsitter.aircraft.inverse import InverseResult
        from dr_tailsitter.aircraft.dynamics import constraint_values
        values = np.asarray(values, dtype=float)
        V, gamma, nx, nz = values[:4]
        if V <= 0 or not self.aero.domain.alpha_min_rad <= alpha < self.aero.domain.alpha_max_rad:
            raise ValueError("inverse input outside the aerodynamic model domain")
        output, F, Fg, target, B = self.values(alpha, values)
        p = self.params
        scale = max(1, p.m*p.g*(1+abs(nx)+abs(nz)))
        regular = math.isfinite(Fg[0]) and abs(Fg[0]) > 1e-9*scale
        fields = dict(zip(FIELDS, map(float, output)))
        allocated = bool(fields["thrust_N"] > 0 and B > 0 and self.aero.dcm[0] <= target <= self.aero.dcm[-1])
        reason = "ok" if allocated else ("negative_thrust" if fields["thrust_N"] < 0 else "requested_moment_outside_dcm_range")
        if not allocated:
            fields.update(delta_e_rad=math.nan, delta_edot_radps=math.nan, delta_command_rad=math.nan)
        residual = 0.0 if allocated else (abs(fields["tau_Nm"]-B*np.clip(target, self.aero.dcm[0], self.aero.dcm[-1])) if B > 0 else math.nan)
        result = InverseResult(y=values[:2].copy(), a=values[2:4].copy(), alpha_rad=float(alpha),
            **fields, allocation_residual_Nm=residual, root_residual_N=abs(F),
            force_residual_N=np.asarray([-F*math.sin(alpha), F*math.cos(alpha)]),
            planning_residual=np.asarray([F*math.sin(alpha)/p.m,-F*math.cos(alpha)/(p.m*V),0,0]), regular_alpha=regular,
            model_valid=bool(regular and abs(F) <= 1e-7*scale and np.all(np.isfinite(output[:11]))),
            branch_id=branch_id, reason=reason,
            diagnostics={"F_alpha_N": float(Fg[0]), "root_residual_N": abs(F),
                         "alpha_zeta": (-Fg[1:5]/Fg[0]).tolist(), "kernel": "implicit_total_derivative_AD",
                         "allocation": {"valid": allocated, "reason": reason, "B_Nm": B},
                         "root_force_scale_N": scale})
        result.constraints = constraint_values(result, p, constraints)
        result.feasible = bool(result.model_valid and allocated and all(math.isfinite(v) for v in result.constraints.values())
                               and max(result.constraints.values()) <= constraints.tolerance)
        if result.feasible:
            result.reason = "ok"
        elif result.model_valid and allocated:
            result.reason = max(result.constraints, key=result.constraints.get)
        return result

