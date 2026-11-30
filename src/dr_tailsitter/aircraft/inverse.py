# ============================================================================
# 中文注释： 完整逆动力学：全攻角求根与 (a,j,k,ell) 逆重构，分支延续。
# ============================================================================

"""All-root, branch-aware complete inverse dynamics.

The implementation follows the implicit derivatives in eq:alpha1,
eq:alpha2 and eq:alpha3.  A small third-order jet is used only to evaluate
derivatives of the scalar root equation; the root solver itself is never
automatically differentiated and branch continuation is explicit.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Iterable, Sequence

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from dr_tailsitter.aircraft.dynamics import (
    aero_forces,
    allocate_tau,
    cdelta_value_and_slope,
    constraint_values,
    planning_rhs,
    slipstream_speed,
)
from dr_tailsitter.aircraft.parameters import (
    AeroData,
    InverseConstraints,
    ModelParameters,
    coefficient_values,
    sine_fit,
)


class BranchContinuationError(RuntimeError):
    """A requested continuous regular branch could not be followed."""

    def __init__(self, reason: str, message: str | None = None) -> None:
        """Init."""
        self.reason = reason
        super().__init__(message or reason)


class _Jet:
    """Scalar third-order multivariate Taylor jet."""

    __slots__ = ("value", "grad", "hess", "third")

    def __init__(
        self,
        value: float,
        grad: np.ndarray | None = None,
        hess: np.ndarray | None = None,
        third: np.ndarray | None = None,
    ) -> None:
        """Init."""
        self.value = float(value)
        self.grad = np.zeros(5, dtype=float) if grad is None else np.asarray(grad, dtype=float)
        self.hess = np.zeros((5, 5), dtype=float) if hess is None else np.asarray(hess, dtype=float)
        self.third = (
            np.zeros((5, 5, 5), dtype=float)
            if third is None
            else np.asarray(third, dtype=float)
        )

    @staticmethod
    def variable(value: float, index: int) -> "_Jet":
        """Return the value and jet index of a variable."""
        grad = np.zeros(5, dtype=float)
        grad[index] = 1.0
        return _Jet(value, grad=grad)

    def __add__(self, other: float | "_Jet") -> "_Jet":
        """Add."""
        right = _as_jet(other)
        return _Jet(
            self.value + right.value,
            self.grad + right.grad,
            self.hess + right.hess,
            self.third + right.third,
        )

    __radd__ = __add__

    def __neg__(self) -> "_Jet":
        """Neg."""
        return _Jet(-self.value, -self.grad, -self.hess, -self.third)

    def __sub__(self, other: float | "_Jet") -> "_Jet":
        """Sub."""
        return self + (-_as_jet(other))

    def __rsub__(self, other: float | "_Jet") -> "_Jet":
        """Rsub."""
        return _as_jet(other) - self

    def __mul__(self, other: float | "_Jet") -> "_Jet":
        """Mul."""
        right = _as_jet(other)
        grad = self.grad * right.value + right.grad * self.value
        hess = (
            self.hess * right.value
            + right.hess * self.value
            + np.outer(self.grad, right.grad)
            + np.outer(right.grad, self.grad)
        )
        third = self.third * right.value + right.third * self.value
        third += np.einsum("ij,k->ijk", self.hess, right.grad)
        third += np.einsum("ik,j->ijk", self.hess, right.grad)
        third += np.einsum("jk,i->ijk", self.hess, right.grad)
        third += np.einsum("ij,k->ijk", right.hess, self.grad)
        third += np.einsum("ik,j->ijk", right.hess, self.grad)
        third += np.einsum("jk,i->ijk", right.hess, self.grad)
        return _Jet(self.value * right.value, grad, hess, third)

    __rmul__ = __mul__

    def __truediv__(self, other: float | "_Jet") -> "_Jet":
        """Truediv."""
        right = _as_jet(other)
        return self * _unary_with_value(
            right,
            1.0 / right.value,
            -1.0 / right.value**2,
            2.0 / right.value**3,
            -6.0 / right.value**4,
        )

    def __rtruediv__(self, other: float | "_Jet") -> "_Jet":
        """Rtruediv."""
        return _as_jet(other) / self


def _as_jet(value: float | _Jet) -> _Jet:
    """As jet."""
    return value if isinstance(value, _Jet) else _Jet(float(value))


def _sin(value: _Jet) -> _Jet:
    """Sin."""
    return _unary_with_value(
        value,
        math.sin(value.value),
        math.cos(value.value),
        -math.sin(value.value),
        -math.cos(value.value),
    )


def _cos(value: _Jet) -> _Jet:
    """Cos."""
    return _unary_with_value(
        value,
        math.cos(value.value),
        -math.sin(value.value),
        -math.cos(value.value),
        math.sin(value.value),
    )


def _unary_with_value(
    value: _Jet,
    output: float,
    first: float,
    second: float,
    third: float,
) -> _Jet:
    """Unary with value."""
    grad = first * value.grad
    hess = first * value.hess + second * np.einsum("i,j->ij", value.grad, value.grad)
    tensor = first * value.third
    tensor += third * np.einsum("i,j,k->ijk", value.grad, value.grad, value.grad)
    tensor += second * np.einsum("ij,k->ijk", value.hess, value.grad)
    tensor += second * np.einsum("ik,j->ijk", value.hess, value.grad)
    tensor += second * np.einsum("jk,i->ijk", value.hess, value.grad)
    return _Jet(output, grad, hess, tensor)


@dataclass(frozen=True)
class RootCandidate:
    alpha_rad: float
    residual_N: float
    F_alpha_N: float
    thrust_N: float
    discovery: str


@dataclass(frozen=True)
class RootCoefficientKernel:
    """Preprocessed D/L sine-fit coefficients for scalar root discovery."""

    drag_amplitude: np.ndarray
    drag_frequency_deg: np.ndarray
    drag_phase: np.ndarray
    lift_amplitude: np.ndarray
    lift_frequency_deg: np.ndarray
    lift_phase: np.ndarray
    alpha_min_rad: float
    alpha_max_rad: float

    @staticmethod
    def _parts(coefficients: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Decompose a jet into its Taylor parts."""
        terms = np.asarray(coefficients, dtype=float).reshape(-1, 3)
        amplitude = np.array(terms[:, 0], dtype=float, copy=True)
        frequency = np.array(terms[:, 1], dtype=float, copy=True)
        phase = np.array(terms[:, 2], dtype=float, copy=True)
        for value in (amplitude, frequency, phase):
            value.setflags(write=False)
        return amplitude, frequency, phase

    @classmethod
    def from_aero(cls, aero: AeroData) -> "RootCoefficientKernel":
        """Copy only coefficients used by the root equation into fixed arrays."""

        drag = cls._parts(aero.cDfit)
        lift = cls._parts(aero.cLfit)
        return cls(
            *drag,
            *lift,
            float(aero.domain.alpha_min_rad),
            float(aero.domain.alpha_max_rad),
        )

    @staticmethod
    def _fit_scalar(alpha_rad: float, amplitude: np.ndarray, frequency_deg: np.ndarray, phase: np.ndarray) -> tuple[float, float]:
        """Fit a scalar quantity with its derivatives."""
        alpha_deg = float(alpha_rad) * (180.0 / math.pi)
        angle = frequency_deg * alpha_deg + phase
        value = float(np.sum(amplitude * np.sin(angle)))
        first = float(np.sum(amplitude * frequency_deg * (180.0 / math.pi) * np.cos(angle)))
        return value, first

    @staticmethod
    def _fit_vector(alpha_rad: np.ndarray, amplitude: np.ndarray, frequency_deg: np.ndarray, phase: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Fit a vector quantity with its derivatives."""
        alpha_values = np.asarray(alpha_rad, dtype=float).reshape(-1)
        alpha_deg = alpha_values[None, :] * (180.0 / math.pi)
        angle = frequency_deg[:, None] * alpha_deg + phase[:, None]
        value = np.sum(amplitude[:, None] * np.sin(angle), axis=0)
        first = np.sum(
            amplitude[:, None] * frequency_deg[:, None] * (180.0 / math.pi) * np.cos(angle),
            axis=0,
        )
        return np.asarray(value, dtype=float), np.asarray(first, dtype=float)

    def scalar(self, alpha_rad: float) -> tuple[float, float, float, float]:
        """Scalar."""
        if not (self.alpha_min_rad <= float(alpha_rad) < self.alpha_max_rad):
            raise ValueError("alpha is outside the declared aerodynamic data domain")
        drag, drag_first = self._fit_scalar(
            alpha_rad, self.drag_amplitude, self.drag_frequency_deg, self.drag_phase
        )
        lift, lift_first = self._fit_scalar(
            alpha_rad, self.lift_amplitude, self.lift_frequency_deg, self.lift_phase
        )
        return drag, drag_first, lift, lift_first

    def vector(self, alpha_rad: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Vector."""
        values = np.asarray(alpha_rad, dtype=float).reshape(-1)
        if not np.all((values >= self.alpha_min_rad) & (values < self.alpha_max_rad)):
            raise ValueError("alpha scan is outside the declared aerodynamic data domain")
        drag, drag_first = self._fit_vector(
            values, self.drag_amplitude, self.drag_frequency_deg, self.drag_phase
        )
        lift, lift_first = self._fit_vector(
            values, self.lift_amplitude, self.lift_frequency_deg, self.lift_phase
        )
        return drag, drag_first, lift, lift_first


@dataclass(frozen=True)
class BranchAnchor:
    """A point on a selected regular branch used for continuation."""

    alpha_rad: float
    y: tuple[float, float]
    a: tuple[float, float]
    branch_id: str = "selected"


@dataclass
class InverseResult:
    """Complete inverse output with units and auditable failure state."""

    y: np.ndarray
    a: np.ndarray
    alpha_rad: float = math.nan
    alpha_dot_radps: float = math.nan
    alpha_ddot_radps2: float = math.nan
    alpha_d3_radps3: float = math.nan
    theta_rad: float = math.nan
    q_radps: float = math.nan
    qdot_radps2: float = math.nan
    qddot_radps3: float = math.nan
    thrust_N: float = math.nan
    thrust_dot_Nps: float = math.nan
    tau_Nm: float = math.nan
    taudot_Nmps: float = math.nan
    delta_e_rad: float = math.nan
    delta_edot_radps: float = math.nan
    thrust_command_N: float = math.nan
    delta_command_rad: float = math.nan
    allocation_residual_Nm: float = math.nan
    root_residual_N: float = math.nan
    force_residual_N: np.ndarray = field(default_factory=lambda: np.full(2, np.nan))
    planning_residual: np.ndarray = field(default_factory=lambda: np.full(4, np.nan))
    constraints: dict[str, float] = field(default_factory=dict)
    regular_alpha: bool = False
    model_valid: bool = False
    feasible: bool = False
    branch_id: str = "unknown"
    reason: str = "uninitialized"
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def anchor(self) -> BranchAnchor:
        """Anchor."""
        return BranchAnchor(
            alpha_rad=float(self.alpha_rad),
            y=(float(self.y[0]), float(self.y[1])),
            a=(float(self.a[0]), float(self.a[1])),
            branch_id=self.branch_id,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize this object to a plain dict for JSON output."""
        result = {
            "y": self.y.tolist(),
            "a": self.a.tolist(),
            "alpha_rad": self.alpha_rad,
            "alpha_dot_radps": self.alpha_dot_radps,
            "alpha_ddot_radps2": self.alpha_ddot_radps2,
            "alpha_d3_radps3": self.alpha_d3_radps3,
            "theta_rad": self.theta_rad,
            "q_radps": self.q_radps,
            "qdot_radps2": self.qdot_radps2,
            "qddot_radps3": self.qddot_radps3,
            "thrust_N": self.thrust_N,
            "thrust_dot_Nps": self.thrust_dot_Nps,
            "tau_Nm": self.tau_Nm,
            "taudot_Nmps": self.taudot_Nmps,
            "delta_e_rad": self.delta_e_rad,
            "delta_edot_radps": self.delta_edot_radps,
            "thrust_command_N": self.thrust_command_N,
            "delta_command_rad": self.delta_command_rad,
            "allocation_residual_Nm": self.allocation_residual_Nm,
            "root_residual_N": self.root_residual_N,
            "force_residual_N": self.force_residual_N.tolist(),
            "planning_residual": self.planning_residual.tolist(),
            "constraints": self.constraints,
            "regular_alpha": self.regular_alpha,
            "model_valid": self.model_valid,
            "feasible": self.feasible,
            "branch_id": self.branch_id,
            "reason": self.reason,
            "diagnostics": self.diagnostics,
        }
        return result


def _root_jet(alpha: float, V: float, gamma: float, nx: float, nz: float, params: ModelParameters, aero: AeroData) -> _Jet:
    """Evaluate F and D^1--D^3F for eq:root."""

    aa, vv, gg, xx, zz = (
        _Jet.variable(alpha, 0),
        _Jet.variable(V, 1),
        _Jet.variable(gamma, 2),
        _Jet.variable(nx, 3),
        _Jet.variable(nz, 4),
    )
    coeff_D = _sine_fit_jet(aa, aero.cDfit)
    coeff_L = _sine_fit_jet(aa, aero.cLfit)
    qscale = 0.5 * params.rho * params.S * vv * vv
    drag = qscale * coeff_D
    lift = qscale * coeff_L
    X = params.m * params.g * (xx + _sin(gg)) + drag
    Z = params.m * params.g * (zz + _cos(gg)) - lift
    return X * _sin(aa) - Z * _cos(aa)


def _sine_fit_jet(alpha: _Jet, coeff: np.ndarray) -> _Jet:
    """Sine fit jet."""
    result = _Jet(0.0)
    scale = 180.0 / math.pi
    for amplitude, frequency_deg, phase in np.asarray(coeff, dtype=float).reshape(-1, 3):
        argument = frequency_deg * scale * alpha + phase
        result = result + amplitude * _sin(argument)
    return result


def _force_terms(
    alpha: float,
    V: float,
    gamma: float,
    nx: float,
    nz: float,
    params: ModelParameters,
    aero: AeroData,
) -> tuple[float, float, float, float]:
    """Force terms."""
    coefficients = coefficient_values(alpha, aero)
    coeff_D = coefficients["cD_0"]
    coeff_L = coefficients["cL_0"]
    qbarS = 0.5 * params.rho * V**2 * params.S
    drag = qbarS * coeff_D
    lift = qbarS * coeff_L
    X = params.m * params.g * (nx + math.sin(gamma)) + drag
    Z = params.m * params.g * (nz + math.cos(gamma)) - lift
    thrust = X * math.cos(alpha) + Z * math.sin(alpha)
    residual = X * math.sin(alpha) - Z * math.cos(alpha)
    return float(X), float(Z), float(thrust), float(residual)


def _root_values(
    alpha: float,
    V: float,
    gamma: float,
    nx: float,
    nz: float,
    params: ModelParameters,
    aero: AeroData,
    *,
    root_kernel: RootCoefficientKernel | None = None,
) -> tuple[float, float, float]:
    """Root values."""
    if root_kernel is None:
        coefficients = coefficient_values(alpha, aero)
        coeff_D = coefficients["cD_0"]
        coeff_L = coefficients["cL_0"]
        coeff_D_alpha = coefficients["cD_1"]
        coeff_L_alpha = coefficients["cL_1"]
    else:
        coeff_D, coeff_D_alpha, coeff_L, coeff_L_alpha = root_kernel.scalar(alpha)
    qscale = 0.5 * params.rho * params.S * V**2
    drag = qscale * coeff_D
    lift = qscale * coeff_L
    drag_alpha = qscale * coeff_D_alpha
    lift_alpha = qscale * coeff_L_alpha
    X = params.m * params.g * (nx + math.sin(gamma)) + drag
    Z = params.m * params.g * (nz + math.cos(gamma)) - lift
    residual = X * math.sin(alpha) - Z * math.cos(alpha)
    derivative = (
        drag_alpha * math.sin(alpha)
        + X * math.cos(alpha)
        + lift_alpha * math.cos(alpha)
        + Z * math.sin(alpha)
    )
    thrust = X * math.cos(alpha) + Z * math.sin(alpha)
    return float(residual), float(derivative), float(thrust)


def _root_values_vectorized(
    alpha: np.ndarray,
    V: float,
    gamma: float,
    nx: float,
    nz: float,
    params: ModelParameters,
    aero: AeroData,
    *,
    root_kernel: RootCoefficientKernel | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate the root residual on an alpha scan without changing its formula.

    ``alpha_roots`` still uses scalar Brent corrections and the same tangent
    search.  Only the fixed scan-grid evaluation is vectorized; this keeps the
    all-root semantics while removing the Python loop over the scan points.
    """

    values = np.asarray(alpha, dtype=float).reshape(-1)
    if values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("alpha scan must be finite and nonempty")
    if root_kernel is None:
        cD, cD_alpha = sine_fit(values, aero.cDfit)[:2]
        cL, cL_alpha = sine_fit(values, aero.cLfit)[:2]
    else:
        cD, cD_alpha, cL, cL_alpha = root_kernel.vector(values)
    qscale = 0.5 * params.rho * params.S * float(V) ** 2
    drag = qscale * cD
    lift = qscale * cL
    X = params.m * params.g * (float(nx) + math.sin(float(gamma))) + drag
    Z = params.m * params.g * (float(nz) + math.cos(float(gamma))) - lift
    sin_alpha = np.sin(values)
    cos_alpha = np.cos(values)
    residual = X * sin_alpha - Z * cos_alpha
    derivative = (
        qscale * cD_alpha * sin_alpha
        + X * cos_alpha
        + qscale * cL_alpha * cos_alpha
        + Z * sin_alpha
    )
    thrust = X * cos_alpha + Z * sin_alpha
    return (
        np.asarray(residual, dtype=float),
        np.asarray(derivative, dtype=float),
        np.asarray(thrust, dtype=float),
    )


def alpha_roots(
    y: Iterable[float],
    a: Iterable[float],
    params: ModelParameters,
    aero: AeroData,
    *,
    scan_points: int = 721,
    residual_tolerance: float = 1e-9,
    derivative_tolerance: float = 1e-9,
    root_kernel: RootCoefficientKernel | None = None,
) -> list[RootCandidate]:
    """在申明的迎角范围内搜索全部正则根与切触根，不提前替换或筛成单一分支。"""

    state = np.asarray(tuple(y), dtype=float).reshape(-1)
    maneuver = np.asarray(tuple(a), dtype=float).reshape(-1)
    if state.size != 2 or maneuver.size != 2:
        raise ValueError("y must be (V,gamma) and a must be (nx,nz)")
    V, gamma = map(float, state)
    nx, nz = map(float, maneuver)
    if not np.all(np.isfinite(np.r_[state, maneuver])) or V <= 0.0:
        raise ValueError("alpha root query requires finite V > 0")
    if scan_points < 33:
        raise ValueError("scan_points must be at least 33")
    lower = float(aero.domain.alpha_min_rad)
    upper = float(aero.domain.alpha_max_rad)
    upper_eval = float(np.nextafter(upper, lower))
    grid = np.linspace(lower, upper_eval, int(scan_points) + 1)
    values, slopes, _thrusts = _root_values_vectorized(
        grid, V, gamma, nx, nz, params, aero, root_kernel=root_kernel
    )

    def evaluate_root(alpha: float) -> tuple[float, float, float]:
        """Evaluate the root function, its derivative, and residual at alpha."""
        return _root_values(
            alpha, V, gamma, nx, nz, params, aero, root_kernel=root_kernel
        )
    scale = max(
        1.0,
        params.m * params.g * (1.0 + abs(nx) + abs(nz)),
        float(np.max(np.abs(values))),
    )
    discovery_tol = residual_tolerance * scale * 10.0
    candidates: list[tuple[float, str]] = []

    for index in range(grid.size - 1):
        left, right = float(grid[index]), float(grid[index + 1])
        f_left, f_right = float(values[index]), float(values[index + 1])
        if abs(f_left) <= discovery_tol:
            candidates.append((left, "grid-zero"))
        if f_left * f_right < 0.0:
            root = brentq(
                lambda value: evaluate_root(value)[0],
                left,
                right,
                xtol=1e-13,
                rtol=4.0 * np.finfo(float).eps,
                maxiter=100,
            )
            candidates.append((float(root), "sign-bracket"))
    if abs(values[-1]) <= discovery_tol:
        candidates.append((float(grid[-1]), "grid-zero"))

    # Search local minima of |F| and stationary points to catch even roots.
    for index in range(1, grid.size - 1):
        local_min_abs = abs(values[index]) <= abs(values[index - 1]) and abs(values[index]) <= abs(values[index + 1])
        slope_turn = slopes[index - 1] * slopes[index + 1] <= 0.0
        if not (local_min_abs or slope_turn):
            continue
        left, right = float(grid[index - 1]), float(grid[index + 1])
        polished = minimize_scalar(
            lambda value: abs(
                evaluate_root(value)[0]
            ),
            bounds=(left, right),
            method="bounded",
            options={"xatol": 1e-14, "maxiter": 100},
        )
        if float(polished.fun) <= discovery_tol:
            candidates.append((float(polished.x), "tangent-search"))

    unique: list[RootCandidate] = []
    for alpha, discovery in sorted(candidates, key=lambda item: item[0]):
        if alpha < lower or alpha >= upper:
            continue
        residual, derivative, thrust = evaluate_root(alpha)
        # tangent-search 与 sign-bracket 可能命中同一根；去重前把正则根
        # 修正到浮点精度，避免先保留略偏的切触搜索点使局部 Jacobian 受噪声污染。
        for _polish in range(3):
            if abs(derivative) <= derivative_tolerance or abs(residual) <= 1e-13 * scale:
                break
            correction = residual / derivative
            corrected = alpha - correction
            if abs(correction) > 1e-6 or not lower <= corrected < upper:
                break
            alpha = float(corrected)
            residual, derivative, thrust = evaluate_root(alpha)
        if abs(residual) > discovery_tol:
            # A tangent minimizer may be slightly off the exact root.  A
            # Newton correction is useful when the stationary point is
            # regular enough, but a singular root remains excluded below.
            if abs(derivative) > derivative_tolerance:
                corrected = alpha - residual / derivative
                if lower <= corrected < upper:
                    alpha = float(corrected)
                    residual, derivative, thrust = evaluate_root(alpha)
        if abs(residual) > residual_tolerance * scale * 100.0:
            continue
        if any(abs(alpha - item.alpha_rad) <= 1e-7 for item in unique):
            continue
        unique.append(
            RootCandidate(
                alpha_rad=float(alpha),
                residual_N=float(abs(residual)),
                F_alpha_N=float(derivative),
                thrust_N=float(thrust),
                discovery=discovery,
            )
        )
    return unique


def _zeta_derivatives(
    y: np.ndarray,
    a: np.ndarray,
    adot: np.ndarray,
    addot: np.ndarray,
    a3: np.ndarray,
    params: ModelParameters,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Zeta derivatives."""
    V, _ = map(float, y)
    nx, nz = map(float, a)
    nx_dot, nz_dot = map(float, adot)
    nx_ddot, nz_ddot = map(float, addot)
    nx_d3, nz_d3 = map(float, a3)
    g = params.g
    Vdot = g * nx
    gammadot = g * nz / V
    gammaddot = g * nz_dot / V - g * Vdot * nz / V**2
    gamma3 = (
        g * nz_ddot / V
        - g**2 * (2.0 * nx * nz_dot + nx_dot * nz) / V**2
        + 2.0 * g**3 * nx**2 * nz / V**3
    )
    zeta_dot = np.array([Vdot, gammadot, nx_dot, nz_dot], dtype=float)
    zeta_ddot = np.array([g * nx_dot, gammaddot, nx_ddot, nz_ddot], dtype=float)
    zeta_d3 = np.array([g * nx_ddot, gamma3, nx_d3, nz_d3], dtype=float)
    return zeta_dot, zeta_ddot, zeta_d3


def _failed(
    y: np.ndarray,
    a: np.ndarray,
    reason: str,
    *,
    branch_id: str = "unknown",
    diagnostics: dict[str, Any] | None = None,
) -> InverseResult:
    """Failed."""
    return InverseResult(
        y=y.copy(),
        a=a.copy(),
        branch_id=branch_id,
        reason=reason,
        diagnostics={} if diagnostics is None else diagnostics,
    )


def _reconstruct_at_alpha(
    y: np.ndarray,
    a: np.ndarray,
    adot: np.ndarray,
    addot: np.ndarray,
    a3: np.ndarray,
    alpha: float,
    params: ModelParameters,
    aero: AeroData,
    constraints: InverseConstraints,
    *,
    branch_id: str,
    root_discovery: str = "explicit",
) -> InverseResult:
    """Reconstruct at alpha."""
    V, gamma = map(float, y)
    nx, nz = map(float, a)
    root_jet = _root_jet(alpha, V, gamma, nx, nz, params, aero)
    F_value = float(root_jet.value)
    F_alpha = float(root_jet.grad[0])
    _, _, thrust, _ = _force_terms(alpha, V, gamma, nx, nz, params, aero)
    scale = max(1.0, params.m * params.g * (1.0 + abs(nx) + abs(nz)))
    regular = math.isfinite(F_alpha) and abs(F_alpha) > 1e-9 * scale
    diagnostics: dict[str, Any] = {
        "formula_labels": [
            "eq:root",
            "eq:alpha1",
            "eq:alpha2",
            "eq:alpha3",
            "eq:allocation-product",
            "eq:deltadot",
            "eq:commandlift",
        ],
        "root_discovery": root_discovery,
        "F_alpha_N": F_alpha,
        "root_residual_N": abs(F_value),
        "root_force_scale_N": scale,
    }
    if not regular:
        return _failed(
            y,
            a,
            "alpha_regular_branch_failure",
            branch_id=branch_id,
            diagnostics=diagnostics,
        )
    zeta_grad = root_jet.grad[1:]
    alpha_zeta = -zeta_grad / F_alpha
    zeta_dot, zeta_ddot, zeta_d3 = _zeta_derivatives(
        y, a, adot, addot, a3, params
    )
    s_dot = np.r_[0.0, zeta_dot]
    alpha_dot = -float(np.dot(zeta_grad, zeta_dot)) / F_alpha
    s_dot[0] = alpha_dot
    alpha_ddot = -(
        float(np.dot(zeta_grad, zeta_ddot))
        + float(np.einsum("ij,i,j", root_jet.hess, s_dot, s_dot))
    ) / F_alpha
    s_ddot = np.r_[alpha_ddot, zeta_ddot]
    h_sdot_sddot = float(np.einsum("ij,i,j", root_jet.hess, s_dot, s_ddot))
    t_sdot3 = float(np.einsum("ijk,i,j,k", root_jet.third, s_dot, s_dot, s_dot))
    alpha_d3 = -(
        float(np.dot(zeta_grad, zeta_d3))
        + 3.0 * h_sdot_sddot
        + t_sdot3
    ) / F_alpha
    g = params.g
    gammadot = g * nz / V
    gammaddot = zeta_ddot[1]
    gamma3 = zeta_d3[1]
    theta = gamma + alpha
    q = gammadot + alpha_dot
    qdot = gammaddot + alpha_ddot
    qddot = gamma3 + alpha_d3
    forces = aero_forces(V, alpha, params, aero)
    X, Z, thrust_check, residual_check = _force_terms(
        alpha, V, gamma, nx, nz, params, aero
    )
    thrust = thrust_check
    Vdot = zeta_dot[0]
    alpha_dot_force = alpha_dot
    Ddot = forces["D_V_Nps"] * Vdot + forces["D_alpha_N"] * alpha_dot_force
    Ldot = forces["L_V_Nps"] * Vdot + forces["L_alpha_N"] * alpha_dot_force
    nx_dot, nz_dot = map(float, adot)
    Xdot = params.m * params.g * (nx_dot + math.cos(gamma) * gammadot) + Ddot
    Zdot = params.m * params.g * (nz_dot - math.sin(gamma) * gammadot) - Ldot
    thrust_dot = Xdot * math.cos(alpha) + Zdot * math.sin(alpha)
    tau = params.Jy * qdot - forces["Ma_Nm"]
    Ma_dot = forces["Ma_V_Nmps"] * Vdot + forces["Ma_alpha_Nm"] * alpha_dot
    taudot = params.Jy * qddot - Ma_dot
    allocation: dict[str, Any]
    if thrust < 0.0:
        allocation = {
            "valid": False,
            "reason": "negative_thrust",
            "delta_rad": math.nan,
            "residual_Nm": math.nan,
            "capacity_lower_Nm": math.nan,
            "capacity_upper_Nm": math.nan,
        }
    else:
        allocation = allocate_tau(tau, thrust, V, alpha, params, aero)
    delta = float(allocation.get("delta_rad", math.nan))
    delta_dot = math.nan
    if bool(allocation.get("valid", False)):
        effective, B = slipstream_speed(thrust, V, alpha, params)
        cdelta, cdelta_prime = cdelta_value_and_slope(delta, aero)
        induced = math.sqrt(thrust / (2.0 * params.rho * params.prop_area_m2))
        if induced <= 0.0:
            allocation = dict(allocation)
            allocation["valid"] = False
            allocation["reason"] = "zero_thrust_derivative_domain"
        elif abs(B * cdelta_prime) <= np.finfo(float).tiny:
            allocation = dict(allocation)
            allocation["valid"] = False
            allocation["reason"] = "allocation_slope_singularity"
        else:
            induced_dot = thrust_dot / (
                4.0 * params.rho * params.prop_area_m2 * induced
            )
            effective_dot = (
                Vdot * math.cos(alpha)
                - V * math.sin(alpha) * alpha_dot
                + induced_dot
            )
            Bdot = params.rho * params.S * params.c * effective * effective_dot
            delta_dot = (taudot - Bdot * cdelta) / (B * cdelta_prime)
            diagnostics["B_Nm"] = B
            diagnostics["Bdot_Nmps"] = Bdot
            diagnostics["Cdelta"] = cdelta
            diagnostics["Cdelta_prime_per_rad"] = cdelta_prime
    allocation_residual = float(allocation.get("residual_Nm", math.nan))
    result = InverseResult(
        y=y.copy(),
        a=a.copy(),
        alpha_rad=float(alpha),
        alpha_dot_radps=float(alpha_dot),
        alpha_ddot_radps2=float(alpha_ddot),
        alpha_d3_radps3=float(alpha_d3),
        theta_rad=float(theta),
        q_radps=float(q),
        qdot_radps2=float(qdot),
        qddot_radps3=float(qddot),
        thrust_N=float(thrust),
        thrust_dot_Nps=float(thrust_dot),
        tau_Nm=float(tau),
        taudot_Nmps=float(taudot),
        delta_e_rad=delta,
        delta_edot_radps=float(delta_dot),
        thrust_command_N=float(thrust + params.actuator.tau_thrust_s * thrust_dot),
        delta_command_rad=float(delta + params.actuator.tau_elevator_s * delta_dot),
        allocation_residual_Nm=allocation_residual,
        root_residual_N=float(abs(F_value)),
        force_residual_N=np.array(
            [
                thrust * math.cos(alpha) - forces["D_N"] - params.m * params.g * math.sin(gamma) - params.m * g * nx,
                thrust * math.sin(alpha) + forces["L_N"] - params.m * g * math.cos(gamma) - params.m * g * nz,
            ],
            dtype=float,
        ),
        regular_alpha=regular,
        branch_id=branch_id,
        diagnostics=diagnostics,
    )
    plan_state = np.array([V, gamma, theta, q], dtype=float)
    plan_control = np.array([thrust, tau], dtype=float)
    result.planning_residual = np.array(
        [g * nx, gammadot, q, qdot], dtype=float
    ) - planning_rhs(plan_state, plan_control, params, aero)
    result.constraints = constraint_values(result, params, constraints)
    force_ok = float(np.max(np.abs(result.force_residual_N))) <= 1e-7 * scale
    model_allocation_ok = bool(
        allocation.get("valid", False)
        or allocation.get("reason")
        in {
            "negative_thrust",
            "requested_moment_outside_dcm_range",
            "zero_control_effectiveness",
            "zero_thrust_derivative_domain",
            "allocation_slope_singularity",
        }
    )
    result.model_valid = bool(
        regular
        and force_ok
        and np.all(np.isfinite(result.planning_residual))
        and model_allocation_ok
    )
    max_constraint = max(result.constraints.values()) if result.constraints else math.inf
    result.feasible = bool(
        result.model_valid
        and bool(allocation.get("valid", False))
        and max_constraint <= constraints.tolerance
    )
    if result.feasible:
        result.reason = "ok"
    elif not result.model_valid:
        result.reason = "inverse_model_invalid"
    elif allocation.get("reason") not in {"ok", None}:
        result.reason = str(allocation.get("reason"))
    else:
        result.reason = max(
            result.constraints,
            key=lambda name: result.constraints[name],
        )
    result.diagnostics.update(
        {
            "X_N": X,
            "Z_N": Z,
            "thrust_check_N": thrust_check,
            "force_equation_residual_N": residual_check,
            "allocation": allocation,
            "alpha_zeta": alpha_zeta.tolist(),
            "zeta_dot": zeta_dot.tolist(),
            "zeta_ddot": zeta_ddot.tolist(),
            "zeta_d3": zeta_d3.tolist(),
            "gamma3_radps3": gamma3,
        }
    )
    return result


def reconstruct_all(
    y: Iterable[float],
    a: Iterable[float],
    adot: Iterable[float],
    addot: Iterable[float],
    a3: Iterable[float],
    params: ModelParameters,
    aero: AeroData,
    *,
    constraints: InverseConstraints = InverseConstraints(),
    scan_points: int = 721,
    root_candidates: Sequence[RootCandidate] | None = None,
    root_kernel: RootCoefficientKernel | None = None,
) -> list[InverseResult]:
    """逐一重建全部已发现迎角根的逆动力学结果，保留分支身份和约束状态。"""

    yy = np.asarray(tuple(y), dtype=float).reshape(-1)
    aa = np.asarray(tuple(a), dtype=float).reshape(-1)
    adot_arr = np.asarray(tuple(adot), dtype=float).reshape(-1)
    addot_arr = np.asarray(tuple(addot), dtype=float).reshape(-1)
    a3_arr = np.asarray(tuple(a3), dtype=float).reshape(-1)
    if yy.size != 2 or aa.size != 2 or adot_arr.size != 2 or addot_arr.size != 2 or a3_arr.size != 2:
        raise ValueError("y, a, adot, addot and a3 must all have two components")
    # Root candidates are an immutable discovery cache boundary. Every one
    # still passes through the complete inverse and constraints below.
    roots = tuple(root_candidates) if root_candidates is not None else tuple(
        alpha_roots(yy, aa, params, aero, scan_points=scan_points, root_kernel=root_kernel)
    )
    return [
        _reconstruct_at_alpha(
            yy,
            aa,
            adot_arr,
            addot_arr,
            a3_arr,
            root.alpha_rad,
            params,
            aero,
            constraints,
            branch_id=f"root-{index}",
            root_discovery=root.discovery,
        )
        for index, root in enumerate(roots)
    ]


def continue_branch(
    anchor: BranchAnchor,
    y: Iterable[float],
    a: Iterable[float],
    params: ModelParameters,
    aero: AeroData,
    *,
    max_step: float = 0.15,
    scan_points: int = 721,
    max_corrector_jump_rad: float = 0.25,
    max_refinements: int = 24,
    root_kernel: RootCoefficientKernel | None = None,
) -> BranchAnchor:
    """Follow one regular branch by local predictor/corrector.

    Candidate roots are considered only after a local correction from the
    predictor.  A correction larger than the trust radius causes a finite
    recursive subdivision; if the regular branch ends or cannot be resolved,
    :class:`BranchContinuationError` is raised instead of selecting a root
    from another component.  The trust radius is a numerical continuation
    parameter, not a physical alpha or q limit.
    """

    yy = np.asarray(tuple(y), dtype=float).reshape(-1)
    aa = np.asarray(tuple(a), dtype=float).reshape(-1)
    old_y = np.asarray(anchor.y, dtype=float)
    old_a = np.asarray(anchor.a, dtype=float)
    if yy.size != 2 or aa.size != 2 or old_y.size != 2 or old_a.size != 2:
        raise ValueError("branch continuation expects two-dimensional y and a")
    if not math.isfinite(max_step) or max_step <= 0.0:
        raise ValueError("max_step must be positive and finite")
    if not math.isfinite(max_corrector_jump_rad) or max_corrector_jump_rad <= 0.0:
        raise ValueError("max_corrector_jump_rad must be positive and finite")
    if max_refinements < 1:
        raise ValueError("max_refinements must be positive")
    old_zeta = np.r_[old_y, old_a]
    new_zeta = np.r_[yy, aa]
    delta = new_zeta - old_zeta
    steps = max(1, int(math.ceil(float(np.linalg.norm(delta)) / max_step)))

    def corrector(
        current: BranchAnchor,
        target_y: np.ndarray,
        target_a: np.ndarray,
    ) -> tuple[RootCandidate, float, float, float]:
        """Run one Newton corrector step for the scalar root equation."""
        # 延拓仅需要一阶偏导；不重复生成完整三阶 5×5×5 张量。
        V0, gamma0 = current.y
        alpha0 = current.alpha_rad
        if root_kernel is None:
            force = aero_forces(V0, alpha0, params, aero)
            D, L = force["D_N"], force["L_N"]
            Da, La = force["D_alpha_N"], force["L_alpha_N"]
        else:
            cd, cl, cda, cla = root_kernel.scalar(alpha0)
            scale0 = .5*params.rho*params.S*V0**2
            D, L, Da, La = scale0*cd, scale0*cl, scale0*cda, scale0*cla
        X0 = params.m*params.g*(current.a[0]+math.sin(gamma0))+D
        Z0 = params.m*params.g*(current.a[1]+math.cos(gamma0))-L
        F_alpha = X0*math.cos(alpha0)+Z0*math.sin(alpha0)+Da*math.sin(alpha0)+La*math.cos(alpha0)
        zeta_gradient = np.asarray([(2*D/V0)*math.sin(alpha0)+(2*L/V0)*math.cos(alpha0),
            params.m*params.g*math.sin(alpha0+gamma0), params.m*params.g*math.sin(alpha0),
            -params.m*params.g*math.cos(alpha0)])
        if not math.isfinite(F_alpha) or abs(F_alpha) <= 1e-9:
            raise BranchContinuationError("regularity-loss-at-anchor")
        parameter_delta = np.r_[target_y, target_a] - np.r_[current.y, current.a]
        predictor = current.alpha_rad - float(np.dot(zeta_gradient, parameter_delta)) / F_alpha
        candidates = None
        if root_kernel is not None:
            # 小步连续预测后的 Newton 修正；导数同号、局部区间单调及
            # 下方两半步一致性保留。修正失败/不分离时才退回全域根发现。
            trial = float(predictor)
            target_V, target_gamma = target_y
            target_nx, target_nz = target_a
            local_scale = max(1.0, params.m*params.g*(1+abs(target_nx)+abs(target_nz)))
            for _newton in range(8):
                if not aero.domain.alpha_min_rad <= trial < aero.domain.alpha_max_rad:
                    break
                residual, derivative, thrust = _root_values(trial, target_V, target_gamma,
                    target_nx, target_nz, params, aero, root_kernel=root_kernel)
                if not math.isfinite(derivative) or derivative*F_alpha <= 0 or abs(derivative) <= 1e-9:
                    break
                if abs(residual) <= 1e-12*local_scale:
                    radius = min(.05, max_corrector_jump_rad)
                    probes = np.clip(np.asarray([trial-radius,trial,trial+radius]),
                        aero.domain.alpha_min_rad, np.nextafter(aero.domain.alpha_max_rad,aero.domain.alpha_min_rad))
                    _f, slopes, _t = _root_values_vectorized(probes,target_V,target_gamma,target_nx,target_nz,
                        params,aero,root_kernel=root_kernel)
                    if np.all(slopes*F_alpha > 0) and abs(trial-predictor) <= .1*max_corrector_jump_rad:
                        candidates=[RootCandidate(trial,abs(residual),derivative,thrust,"local-Newton")]
                    break
                trial -= residual/derivative
                if abs(trial-predictor) > .1*max_corrector_jump_rad:
                    break
        if candidates is None:
            candidates = alpha_roots(
                target_y, target_a, params, aero,
                scan_points=scan_points, root_kernel=root_kernel,
            )
        if not candidates:
            raise BranchContinuationError("no-root-at-continuation-step")
        ranked = sorted(
            candidates,
            key=lambda root: (
                abs(root.alpha_rad - predictor),
                abs(root.alpha_rad - current.alpha_rad),
            ),
        )
        chosen = ranked[0]
        correction = abs(float(chosen.alpha_rad) - predictor)
        if correction > max_corrector_jump_rad:
            raise BranchContinuationError(
                "corrector-jump-exceeds-trust-radius",
                f"corrector jump {correction:.6g} rad exceeds {max_corrector_jump_rad:.6g} rad",
            )
        if not math.isfinite(chosen.F_alpha_N) or abs(chosen.F_alpha_N) <= 1e-9:
            raise BranchContinuationError("regularity-loss-at-target")
        # A regular scalar root branch cannot change the sign of F_alpha
        # without passing through a fold.  This check rejects a nearby
        # surviving root after the selected branch has disappeared.
        if F_alpha * float(chosen.F_alpha_N) <= 0.0:
            raise BranchContinuationError("root-regularity-sign-changed")
        local_gap = math.inf
        if len(ranked) > 1:
            local_gap = abs(float(ranked[1].alpha_rad) - float(chosen.alpha_rad))
            # A predictor lying too close to the local separatrix is not
            # enough evidence for branch identity; force a smaller step.
            if not math.isfinite(local_gap) or correction >= 0.5 * local_gap:
                raise BranchContinuationError(
                    "local-root-ambiguity",
                    f"predictor correction {correction:.6g} is not separated from "
                    f"the next root by local gap {local_gap:.6g}",
                )
        return chosen, predictor, correction, local_gap

    def attempt(current: BranchAnchor, target_y: np.ndarray, target_a: np.ndarray) -> BranchAnchor:
        """Attempt a branch-continuation step to a target state/maneuver."""
        chosen, predictor, correction, local_gap = corrector(
            current,
            target_y,
            target_a,
        )
        segment = np.r_[target_y, target_a] - np.r_[current.y, current.a]
        if float(np.linalg.norm(segment)) > 1.0e-10:
            # Compare the direct corrector with two local half steps.  This
            # is a step-consistency test, not a second global root selector;
            # either half-step must pass the same regularity/sign/gap tests.
            midpoint = np.r_[current.y, current.a] + 0.5 * segment
            midpoint_choice, _, _, _ = corrector(
                current,
                midpoint[:2],
                midpoint[2:],
            )
            midpoint_anchor = BranchAnchor(
                alpha_rad=float(midpoint_choice.alpha_rad),
                y=(float(midpoint[0]), float(midpoint[1])),
                a=(float(midpoint[2]), float(midpoint[3])),
                branch_id=current.branch_id,
            )
            half_choice, _, _, _ = corrector(
                midpoint_anchor,
                target_y,
                target_a,
            )
            local_scale = (
                min(max_corrector_jump_rad, local_gap)
                if math.isfinite(local_gap)
                else max_corrector_jump_rad
            )
            consistency_tolerance = max(1.0e-7, 0.25 * local_scale)
            if abs(float(half_choice.alpha_rad) - float(chosen.alpha_rad)) > consistency_tolerance:
                raise BranchContinuationError(
                    "step-consistency-failure",
                    f"direct and two-half-step roots differ by "
                    f"{abs(float(half_choice.alpha_rad) - float(chosen.alpha_rad)):.6g} rad",
                )
        return BranchAnchor(
            alpha_rad=chosen.alpha_rad,
            y=(float(target_y[0]), float(target_y[1])),
            a=(float(target_a[0]), float(target_a[1])),
            branch_id=current.branch_id,
        )

    def advance(
        current: BranchAnchor,
        target_y: np.ndarray,
        target_a: np.ndarray,
        refinements: int,
    ) -> BranchAnchor:
        """Advance the branch by one predictor-corrector step."""
        try:
            return attempt(current, target_y, target_a)
        except BranchContinuationError as error:
            segment = np.r_[target_y, target_a] - np.r_[current.y, current.a]
            if refinements <= 0 or float(np.linalg.norm(segment)) <= 1.0e-10:
                raise BranchContinuationError(
                    "branch-continuation-unresolved",
                    f"{error.reason}: continuous regular branch was not resolved",
                ) from error
            midpoint = np.r_[current.y, current.a] + 0.5 * segment
            midpoint_anchor = advance(
                current,
                midpoint[:2],
                midpoint[2:],
                refinements - 1,
            )
            return advance(
                midpoint_anchor,
                target_y,
                target_a,
                refinements - 1,
            )

    current = anchor
    for step in range(1, steps + 1):
        fraction = step / steps
        target_y = old_y + fraction * (yy - old_y)
        target_a = old_a + fraction * (aa - old_a)
        current = advance(current, target_y, target_a, max_refinements)
    return current


def reconstruct(
    y: Iterable[float],
    a: Iterable[float],
    adot: Iterable[float],
    addot: Iterable[float],
    a3: Iterable[float],
    branch_anchor: BranchAnchor | None,
    params: ModelParameters,
    aero: AeroData,
    *,
    constraints: InverseConstraints = InverseConstraints(),
    scan_points: int = 721,
    root_candidates: Sequence[RootCandidate] | None = None,
    root_kernel: RootCoefficientKernel | None = None,
) -> InverseResult:
    """返回延续指定分支得到的可行逆解，或携带明确原因的失败见证。"""

    yy = np.asarray(tuple(y), dtype=float).reshape(-1)
    aa = np.asarray(tuple(a), dtype=float).reshape(-1)
    adot_arr = np.asarray(tuple(adot), dtype=float).reshape(-1)
    addot_arr = np.asarray(tuple(addot), dtype=float).reshape(-1)
    a3_arr = np.asarray(tuple(a3), dtype=float).reshape(-1)
    if yy.size != 2 or aa.size != 2 or any(item.size != 2 for item in (adot_arr, addot_arr, a3_arr)):
        raise ValueError("all inverse inputs must be two-vectors")
    if branch_anchor is not None:
        if root_candidates is not None:
            raise ValueError("cached root candidates cannot be combined with branch continuation")
        try:
            selected_anchor = continue_branch(
                branch_anchor,
                yy,
                aa,
                params,
                aero,
                scan_points=scan_points,
                root_kernel=root_kernel,
            )
        except BranchContinuationError as error:
            return _failed(
                yy,
                aa,
                f"branch-continuation-failure:{error.reason}",
                branch_id=branch_anchor.branch_id,
            )
        result = _reconstruct_at_alpha(
            yy,
            aa,
            adot_arr,
            addot_arr,
            a3_arr,
            selected_anchor.alpha_rad,
            params,
            aero,
            constraints,
            branch_id=selected_anchor.branch_id,
        )
        result.diagnostics["branch_anchor"] = {
            "alpha_rad": branch_anchor.alpha_rad,
            "y": list(branch_anchor.y),
            "a": list(branch_anchor.a),
            "branch_id": branch_anchor.branch_id,
        }
        return result
    results = reconstruct_all(
        yy,
        aa,
        adot_arr,
        addot_arr,
        a3_arr,
        params,
        aero,
        constraints=constraints,
        scan_points=scan_points,
        root_candidates=root_candidates,
        root_kernel=root_kernel,
    )
    if not results:
        return _failed(yy, aa, "no-root")
    feasible = [item for item in results if item.feasible]
    model_valid = [item for item in results if item.model_valid]
    selected = min(
        feasible or model_valid or results,
        key=lambda item: (abs(item.alpha_rad) if math.isfinite(item.alpha_rad) else math.inf, item.branch_id),
    )
    selected.diagnostics["all_branch_count"] = len(results)
    selected.diagnostics["all_branch_summary"] = [
        {
            "branch_id": item.branch_id,
            "alpha_rad": item.alpha_rad,
            "model_valid": item.model_valid,
            "feasible": item.feasible,
            "reason": item.reason,
        }
        for item in results
    ]
    return selected
