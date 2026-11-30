# ============================================================================
# 中文注释： 端点约束平坦输出 B 样条轨迹（决策/求值/细化）。
# ============================================================================

"""Compact, endpoint-constrained flat-output B-spline trajectories.

The trajectory is represented by two degree-seven splines in normalized time,
one for speed and one for flight-path angle. Endpoint values and four zero
derivatives are eliminated exactly, leaving nine free coordinates per curve.
The continuous path, including its position integral, is the source used by
reference sampling; callers must not resample it through a second interpolant.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property, lru_cache
import math
from typing import Any, Iterable

import numpy as np


DEGREE = 7
INTERVAL_COUNT = 12
COEFFICIENT_COUNT = INTERVAL_COUNT + DEGREE
FREE_PER_CURVE = COEFFICIENT_COUNT - 10
FREE_COUNT = 2 * FREE_PER_CURVE
TIME_INDEX = FREE_COUNT
DROP_INDEX = FREE_COUNT + 1
DECISION_COUNT = FREE_COUNT + 2
VELOCITY_FREE_SCALE = 20.0
GAMMA_FREE_SCALE = math.pi
TIME_DECISION_SCALE = 10.0
DROP_DECISION_SCALE = 10.0


def decision_count(interval_count: int) -> int:
    """Decision count."""
    intervals = int(interval_count)
    if intervals < 4 or intervals != interval_count:
        raise ValueError("spline interval count must be an integer of at least four")
    return 2 * (intervals + DEGREE - 10) + 2


def interval_count_from_decision(decision: np.ndarray) -> int:
    """Interval count from decision."""
    size = np.asarray(decision).size
    intervals = (size + 4) // 2
    if size != decision_count(intervals):
        raise ValueError("flat-spline decision has an invalid dimension")
    return intervals


@lru_cache(maxsize=8)
def _knot_vector(interval_count: int = INTERVAL_COUNT) -> np.ndarray:
    """Return the knot vector for the spline basis."""
    decision_count(interval_count)
    internal = np.arange(1, interval_count, dtype=float) / interval_count
    result = np.r_[np.zeros(DEGREE + 1), internal, np.ones(DEGREE + 1)]
    result.setflags(write=False)
    return result


@lru_cache(maxsize=8)
def _space(interval_count: int = INTERVAL_COUNT) -> tuple[Any, np.ndarray, np.ndarray, np.ndarray]:
    """Return the spline space metadata."""
    try:
        from scipy.interpolate import BSpline
    except Exception as error:  # pragma: no cover - SciPy is a package requirement
        raise RuntimeError("flat-spline parameterization requires scipy.interpolate.BSpline") from error

    knots = _knot_vector(interval_count)
    coefficient_count = interval_count + DEGREE
    free_per_curve = coefficient_count - 10
    identity = np.eye(coefficient_count, dtype=float)
    basis_spline = BSpline(knots, identity, DEGREE, axis=0, extrapolate=False)
    rows = []
    for endpoint in (0.0, 1.0):
        for derivative_order in range(5):
            rows.append(np.asarray(basis_spline(endpoint, nu=derivative_order), dtype=float))
    endpoint_matrix = np.vstack(rows)
    row_scales = np.linalg.norm(endpoint_matrix, axis=1)
    if np.any(row_scales <= 0.0):
        raise RuntimeError("endpoint constraint matrix contains an empty row")
    scaled_matrix = endpoint_matrix / row_scales[:, None]
    _u, singular, vh = np.linalg.svd(scaled_matrix, full_matrices=True)
    tolerance = max(scaled_matrix.shape) * np.finfo(float).eps * float(singular[0])
    rank = int(np.count_nonzero(singular > tolerance))
    if rank != 10 or vh.shape[0] - rank != free_per_curve:
        raise RuntimeError(
            f"endpoint elimination has unexpected rank/nullity: rank={rank}, "
            f"nullity={vh.shape[0] - rank}"
        )
    null_basis = vh[rank:].T.copy()
    # A least-squares left inverse gives a stable particular coefficient vector
    # for each endpoint contract.  The nullspace supplies all remaining DOF.
    particular_map = np.linalg.lstsq(scaled_matrix, np.diag(1.0 / row_scales), rcond=None)[0]
    for array in (endpoint_matrix, null_basis, particular_map):
        array.setflags(write=False)
    return basis_spline, endpoint_matrix, null_basis, particular_map


def endpoint_values(direction: str) -> tuple[tuple[float, float], tuple[float, float]]:
    """Return (start, end) endpoint values for (V, gamma)."""

    if direction == "forward":
        return (0.5, math.pi / 2.0), (20.0, 0.0)
    if direction == "backward":
        return (20.0, 0.0), (0.5, math.pi / 2.0)
    raise ValueError("direction must be forward or backward")


def _endpoint_rhs(start: float, end: float) -> np.ndarray:
    """Endpoint rhs."""
    # The row order matches _space(): value/derivatives 0..4 at each end.
    return np.asarray([start, 0.0, 0.0, 0.0, 0.0, end, 0.0, 0.0, 0.0, 0.0])


def basis_matrix(normalized_times: Iterable[float] | float, derivative_order: int = 0, *, interval_count: int = INTERVAL_COUNT) -> np.ndarray:
    """Evaluate the selected basis and its normalized-time derivatives."""

    order = int(derivative_order)
    if order < 0 or order > DEGREE:
        raise ValueError("derivative_order must be between zero and seven")
    times = np.asarray(normalized_times, dtype=float)
    if not np.all(np.isfinite(times)) or np.any(times < 0.0) or np.any(times > 1.0):
        raise ValueError("normalized times must be finite and lie in [0, 1]")
    basis = _space(interval_count)[0]
    return np.asarray(basis(times, nu=order), dtype=float)


def endpoint_elimination(direction: str, *, interval_count: int = INTERVAL_COUNT) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return exact endpoint particular vectors and the shared nullspace.

    The result is ``(v_particular, gamma_particular, null_basis)``. For any
    free vectors ``a`` and ``b``, ``p + null_basis @ a`` satisfies the ten
    endpoint equations to floating-point precision.
    """

    (v0, g0), (v1, g1) = endpoint_values(direction)
    _basis, endpoint_matrix, null_basis, particular_map = _space(interval_count)
    v_particular = particular_map @ _endpoint_rhs(v0, v1)
    gamma_particular = particular_map @ _endpoint_rhs(g0, g1)
    return v_particular.copy(), gamma_particular.copy(), null_basis.copy()


@lru_cache(maxsize=8)
def _variable_coefficient_bound_mask(interval_count: int) -> np.ndarray:
    """Select coefficient bounds that depend on a free spline coordinate.

    Endpoint value and four endpoint derivatives fix the first and last five
    control coefficients of each clamped degree-seven spline.  Bounds on those
    constants remain in ``coefficient_inequalities`` for independent audit,
    but add zero Jacobian rows to an NLP.
    """

    null_basis = _space(interval_count)[2]
    variable = np.linalg.norm(null_basis, axis=1) > 1e-11
    mask = np.tile(variable, 4)
    mask.setflags(write=False)
    return mask


def fit_quintic_seed(direction: str, *, interval_count: int = INTERVAL_COUNT) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares fit the existing quintic smoothstep seed under exact ends."""

    (v0, g0), (v1, g1) = endpoint_values(direction)
    v_particular, gamma_particular, null_basis = endpoint_elimination(direction, interval_count=interval_count)
    sample_times = np.linspace(0.0, 1.0, 4 * interval_count + 1)
    phase = sample_times
    smooth = phase**3 * (10.0 + phase * (-15.0 + 6.0 * phase))
    target_v = v0 + (v1 - v0) * smooth
    target_gamma = g0 + (g1 - g0) * smooth
    basis = basis_matrix(sample_times, interval_count=interval_count)
    reduced = basis @ null_basis
    free_v = np.linalg.lstsq(reduced, target_v - basis @ v_particular, rcond=None)[0]
    free_gamma = np.linalg.lstsq(reduced, target_gamma - basis @ gamma_particular, rcond=None)[0]
    return free_v, free_gamma


def seed_decision(
    direction: str,
    duration_s: float,
    *,
    height_drop_m: float = 0.0,
    initial_height_m: float = 50.0,
    gravity_mps2: float = 9.80665,
    free_velocity: np.ndarray | None = None,
    free_gamma: np.ndarray | None = None,
    interval_count: int = INTERVAL_COUNT,
) -> np.ndarray:
    """Pack a constrained initial seed into the normalized OCP coordinates."""

    duration = float(duration_s)
    drop = float(height_drop_m)
    if not math.isfinite(duration) or duration <= 0.0:
        raise ValueError("duration_s must be positive and finite")
    if not math.isfinite(drop) or drop < 0.0:
        raise ValueError("height_drop_m must be finite and nonnegative")
    fit_v, fit_gamma = fit_quintic_seed(direction, interval_count=interval_count)
    free_per_curve = (decision_count(interval_count) - 2) // 2
    fv = fit_v if free_velocity is None else np.asarray(free_velocity, dtype=float).reshape(-1)
    fg = fit_gamma if free_gamma is None else np.asarray(free_gamma, dtype=float).reshape(-1)
    if fv.size != free_per_curve or fg.size != free_per_curve or not np.all(np.isfinite(fv)) or not np.all(np.isfinite(fg)):
        raise ValueError(f"each spline must have {free_per_curve} finite free coefficients")
    q = np.r_[
        fv / VELOCITY_FREE_SCALE,
        fg / GAMMA_FREE_SCALE,
        duration / TIME_DECISION_SCALE,
        drop / DROP_DECISION_SCALE,
    ]
    q = restore_terminal_height(
        q, direction, gravity_mps2=gravity_mps2,
        initial_position_m=(0.0, float(initial_height_m)),
    )
    return q


def restore_terminal_height(
    decision: np.ndarray,
    direction: str,
    *,
    gravity_mps2: float,
    initial_position_m: tuple[float, float],
    tolerance_m: float = 1e-7,
    max_iterations: int = 30,
) -> np.ndarray:
    """Restore the same-height endpoint while preserving endpoint jets.

    A damped minimum-norm Newton correction is applied only to the nine free
    gamma coordinates. The exact endpoint elimination therefore remains
    intact. Corrections that violate the spline control-coefficient bounds are
    rejected by the line search.
    """

    q = np.asarray(decision, dtype=float).reshape(-1).copy()
    intervals = interval_count_from_decision(q)
    if not np.all(np.isfinite(q)):
        raise ValueError("decision must contain finite values")
    free_per_curve = (decision_count(intervals) - 2) // 2
    free_count = 2 * free_per_curve
    target = float(initial_position_m[1])
    for _ in range(int(max_iterations)):
        path = FlatSplineTrajectory(q, direction, gravity_mps2, initial_position_m)
        endpoint = path.sample_normalized(1.0)["h_m"]
        error = endpoint - target
        if abs(error) <= float(tolerance_m):
            return q
        _values, jacobian = path.sample_jacobian(1.0)
        gradient = jacobian["h_m"][free_per_curve:free_count]
        norm_squared = float(gradient @ gradient)
        if not math.isfinite(norm_squared) or norm_squared <= 1e-16:
            break
        correction = -error * gradient / norm_squared
        accepted = False
        fraction = 1.0
        for _line_search in range(24):
            candidate = q.copy()
            candidate[free_per_curve:free_count] += fraction * correction
            try:
                candidate_path = FlatSplineTrajectory(candidate, direction, gravity_mps2, initial_position_m)
                if float(np.min(candidate_path.coefficient_inequalities())) < -1e-9:
                    fraction *= 0.5
                    continue
                candidate_error = candidate_path.sample_normalized(1.0)["h_m"] - target
            except (ValueError, FloatingPointError):
                fraction *= 0.5
                continue
            if abs(candidate_error) < abs(error):
                q = candidate
                accepted = True
                break
            fraction *= 0.5
        if not accepted:
            break
    final_error = FlatSplineTrajectory(q, direction, gravity_mps2, initial_position_m).sample_normalized(1.0)["h_m"] - target
    if abs(final_error) > float(tolerance_m):
        raise ValueError(
            f"same-height seed restoration failed: residual={final_error:.6g} m "
            f"after at most {int(max_iterations)} iterations"
        )
    return q


def low_height_seed(direction, duration_s, *, interval_count, gravity_mps2, initial_height_m):
    """低空速先改变航迹角的同高初值；只是初始化，不改变规划目标。

先构造有界样条系数，再用端点高度解析梯度恢复同高。仅在固定时间下
做一个小型几何投影压低高度起伏，全部逆/执行器条件留给原 NLP。
"""
    from scipy.optimize import minimize
    from dr_tailsitter.reference.objectives import spline_height_integral
    vp,gp,null=endpoint_elimination(direction,interval_count=interval_count)
    f=null.shape[1]
    fraction=np.linspace(0,1,f+2)[1:-1]
    speed=vp.copy(); angle=gp.copy()
    movable=np.linalg.norm(null,axis=1)>1e-11
    speed[movable]=.5+19.5*fraction**2
    angle[movable]=-.04
    if direction=="backward":
        speed[movable]=speed[movable][::-1]
    fv=np.linalg.lstsq(null,speed-vp,rcond=None)[0]/VELOCITY_FREE_SCALE
    fg=np.linalg.lstsq(null,angle-gp,rcond=None)[0]/GAMMA_FREE_SCALE
    q=np.r_[fv,fg,float(duration_s)/10,0]
    q=restore_terminal_height(q,direction,gravity_mps2=gravity_mps2,
        initial_position_m=(0,float(initial_height_m)))
    def path(x): return FlatSplineTrajectory(np.r_[x,q[-2:]],direction,gravity_mps2,(0,initial_height_m))
    def objective(x):
        value,gradient,_=spline_height_integral(path(x),order=12)
        return value/100,gradient[:-2]/100
    def equality(x):
        sample,jac=path(x).sample_jacobian(1)
        return np.asarray([(sample["h_m"]-initial_height_m)/100]),jac["h_m"][None,:-2]/100
    cv=np.c_[null*VELOCITY_FREE_SCALE,np.zeros_like(null)]
    cg=np.c_[np.zeros_like(null),null*GAMMA_FREE_SCALE]
    matrix=np.vstack([cv,-cv,cg,-cg])[_variable_coefficient_bound_mask(interval_count)]
    result=minimize(lambda x:objective(x)[0],q[:-2],jac=lambda x:objective(x)[1],method="SLSQP",
        constraints=({"type":"eq","fun":lambda x:equality(x)[0],"jac":lambda x:equality(x)[1]},
            {"type":"ineq","fun":lambda x:path(x).optimization_coefficient_inequalities(),"jac":lambda x:matrix}),
        options={"maxiter":8,"ftol":1e-6})
    if np.all(np.isfinite(result.x)) and np.min(path(result.x).coefficient_inequalities()) >= -1e-9:
        try:
            q=restore_terminal_height(np.r_[result.x,q[-2:]],direction,gravity_mps2=gravity_mps2,
                initial_position_m=(0,initial_height_m))
        except ValueError:
            pass
    return q


@dataclass(frozen=True)
class FlatSplineTrajectory:
    """One continuous trajectory and exact coefficient-to-sample derivatives."""

    decision: np.ndarray
    direction: str
    gravity_mps2: float
    initial_position_m: tuple[float, float] = (0.0, 50.0)

    def __post_init__(self) -> None:
        """Post init."""
        q = np.asarray(self.decision, dtype=float).reshape(-1).copy()
        interval_count_from_decision(q)
        if not np.all(np.isfinite(q)):
            raise ValueError("flat-spline decision must contain finite values")
        if self.direction not in {"forward", "backward"}:
            raise ValueError("direction must be forward or backward")
        if not math.isfinite(float(self.gravity_mps2)) or float(self.gravity_mps2) <= 0.0:
            raise ValueError("gravity_mps2 must be positive and finite")
        if not np.all(np.isfinite(np.asarray(self.initial_position_m, dtype=float))) or len(self.initial_position_m) != 2:
            raise ValueError("initial_position_m must be a finite 2-vector")
        q.setflags(write=False)
        object.__setattr__(self, "decision", q)
        if self.duration_s <= 0.0 or self.height_drop_m < 0.0:
            raise ValueError("duration must be positive and drop must be nonnegative")

    @property
    def interval_count(self) -> int:
        """Number of spline intervals."""
        return interval_count_from_decision(self.decision)

    @property
    def free_per_curve(self) -> int:
        """Free variables per spline curve."""
        return (self.decision.size - 2) // 2

    @property
    def free_count(self) -> int:
        """Number of free decision variables."""
        return self.decision.size - 2

    @property
    def time_index(self) -> int:
        """Index of the current sample time."""
        return self.free_count

    @property
    def drop_index(self) -> int:
        """Index of the height-drop epigraph coordinate."""
        return self.free_count + 1

    @property
    def coefficient_count(self) -> int:
        """Number of flat-spline coefficients."""
        return self.interval_count + DEGREE

    @property
    def duration_s(self) -> float:
        """Duration of the reference transition in seconds."""
        return float(self.decision[self.time_index] * TIME_DECISION_SCALE)

    @property
    def height_drop_m(self) -> float:
        """Maximum height drop over the transition in metres."""
        return float(self.decision[self.drop_index] * DROP_DECISION_SCALE)

    @property
    def free_velocity(self) -> np.ndarray:
        """Free velocity decision entries."""
        return self.decision[:self.free_per_curve] * VELOCITY_FREE_SCALE

    @property
    def free_gamma(self) -> np.ndarray:
        """Free flight-path decision entries."""
        return self.decision[self.free_per_curve:self.free_count] * GAMMA_FREE_SCALE

    @cached_property
    def coefficients(self) -> tuple[np.ndarray, np.ndarray]:
        """Flat-spline polynomial coefficients."""
        v_particular, gamma_particular, null_basis = endpoint_elimination(self.direction, interval_count=self.interval_count)
        result = (
            v_particular + null_basis @ self.free_velocity,
            gamma_particular + null_basis @ self.free_gamma,
        )
        for array in result:
            array.setflags(write=False)
        return result

    @cached_property
    def _curve(self) -> Any:
        """Return the active spline curve."""
        from scipy.interpolate import BSpline

        speed, gamma = self.coefficients
        return BSpline(
            _knot_vector(self.interval_count), np.column_stack((speed, gamma)), DEGREE,
            axis=0, extrapolate=False,
        )

    def coefficient_inequalities(self) -> np.ndarray:
        """Conservative whole-curve bounds matching the execution-state domain."""

        speed, gamma = self.coefficients
        return np.r_[
            speed - 0.5, 25.0 - speed,
            gamma + math.pi / 2.0, math.pi / 2.0 - gamma,
        ]

    def optimization_coefficient_inequalities(self) -> np.ndarray:
        """Return the variable rows of the same conservative curve bounds."""

        margins = self.coefficient_inequalities()
        mask = _variable_coefficient_bound_mask(self.interval_count)
        if np.any(margins[~mask] < -1e-10):
            raise ValueError("fixed endpoint coefficient violates a curve bound")
        return margins[mask]

    def state_extrema_times(self) -> np.ndarray:
        """Find exact span-local stationary times of speed and flight-path angle."""

        from scipy.interpolate import PPoly

        knots = _knot_vector(self.interval_count)
        roots: list[float] = []
        for coefficients in self.coefficients:
            polynomial = PPoly.from_spline((knots, coefficients, DEGREE)).derivative()
            for index, (left, right) in enumerate(zip(polynomial.x[:-1], polynomial.x[1:])):
                width = float(right - left)
                if width <= 0.0:
                    continue
                source = np.asarray(polynomial.c[:, index], dtype=float)
                local = source * np.power(width, np.arange(DEGREE - 1, -1, -1, dtype=float))
                if float(np.max(np.abs(local))) <= 1e-12:
                    continue
                for candidate in np.roots(local):
                    if abs(float(np.imag(candidate))) > 1e-7:
                        continue
                    value = float(np.real(candidate))
                    if -1e-9 <= value <= 1.0 + 1e-9:
                        roots.append((float(left) + min(max(value, 0.0), 1.0) * width) * self.duration_s)
        return np.unique(np.asarray(roots, dtype=float))

    def height_extrema_times(self) -> np.ndarray:
        """Return exact spline roots where vertical position can be extremal.

        The control-coefficient speed lower bound makes V strictly positive,
        so ``dh/dt = V sin(gamma)`` vanishes only when gamma is an integer
        multiple of pi. The execution angle bounds leave zero as the only
        possible interior level. Roots are solved span-by-span in a unit local
        coordinate to avoid poor scaling on the short normalized knot spans.
        """

        try:
            from scipy.interpolate import PPoly
        except Exception as error:  # pragma: no cover - SciPy is a package requirement
            raise RuntimeError("height-extrema roots require scipy.interpolate.PPoly") from error
        gamma_coeff = self.coefficients[1]
        polynomial = PPoly.from_spline((_knot_vector(self.interval_count), gamma_coeff, DEGREE))
        roots: list[float] = []
        for index, (left, right) in enumerate(zip(polynomial.x[:-1], polynomial.x[1:])):
            width = float(right - left)
            if width <= 0.0:
                continue
            source = np.asarray(polynomial.c[:, index], dtype=float)
            local = source * np.power(width, np.arange(DEGREE, -1, -1, dtype=float))
            for level in (0.0,):
                shifted = local.copy()
                shifted[-1] -= level
                if float(np.max(np.abs(shifted))) <= 1e-12:
                    roots.extend((float(left) * self.duration_s, float(right) * self.duration_s))
                    continue
                candidates = np.roots(shifted)
                for candidate in candidates:
                    if abs(float(np.imag(candidate))) > 1e-7:
                        continue
                    local_root = float(np.real(candidate))
                    if -1e-9 <= local_root <= 1.0 + 1e-9:
                        normalized = float(left) + min(max(local_root, 0.0), 1.0) * width
                        roots.append(normalized * self.duration_s)
        return np.unique(np.asarray(roots, dtype=float))

    def _normalized_derivatives(self, u: float) -> tuple[np.ndarray, np.ndarray]:
        """Normalized derivatives."""
        if not math.isfinite(float(u)) or float(u) < 0.0 or float(u) > 1.0:
            raise ValueError("normalized time must be finite and lie in [0, 1]")
        derivatives = [np.asarray(self._curve(float(u), nu=order), dtype=float).reshape(2) for order in range(5)]
        return np.asarray([row[0] for row in derivatives]), np.asarray([row[1] for row in derivatives])

    @staticmethod
    def _legendre_rule() -> tuple[np.ndarray, np.ndarray]:
        """Return Gauss-Legendre nodes/weights for a window."""
        return np.polynomial.legendre.leggauss(20)

    def _position_integral(self, normalized_time: float) -> np.ndarray:
        """Integrate V[cos(gamma), sin(gamma)] in normalized time."""

        u = min(max(float(normalized_time), 0.0), 1.0)
        if u == 0.0:
            return np.zeros(2, dtype=float)
        knots = _knot_vector(self.interval_count)[DEGREE:self.coefficient_count + 1]
        span = min(int(u * self.interval_count), self.interval_count - 1)
        prefix = np.asarray(self._position_prefix[span], dtype=float)
        left = float(knots[span])
        if u <= left + 1e-15:
            return prefix.copy()
        nodes, weights = self._legendre_rule()
        half = 0.5 * (u - left)
        mid = 0.5 * (u + left)
        quadrature = mid + half * nodes
        speed_gamma = np.asarray(self._curve(quadrature, nu=0), dtype=float)
        speed = speed_gamma[:, 0]
        gamma = speed_gamma[:, 1]
        partial = np.asarray([
            half * np.sum(weights * speed * np.cos(gamma)),
            half * np.sum(weights * speed * np.sin(gamma)),
        ], dtype=float)
        if u >= 1.0 - 1e-15:
            return np.asarray(self._position_prefix[-1], dtype=float).copy()
        return prefix + partial

    @cached_property
    def _position_prefix(self) -> np.ndarray:
        """Compute the position prefix integral."""
        knots = _knot_vector(self.interval_count)[DEGREE:self.coefficient_count + 1]
        nodes, weights = self._legendre_rule()
        left = knots[:-1]
        right = knots[1:]
        half = 0.5 * (right - left)
        mid = 0.5 * (right + left)
        quadrature = mid[:, None] + half[:, None] * nodes[None, :]
        speed_gamma = np.asarray(self._curve(quadrature, nu=0), dtype=float)
        speed = speed_gamma[:, :, 0]
        gamma = speed_gamma[:, :, 1]
        increments = np.column_stack((
            half * np.sum(weights[None, :] * speed * np.cos(gamma), axis=1),
            half * np.sum(weights[None, :] * speed * np.sin(gamma), axis=1),
        ))
        return np.vstack((np.zeros((1, 2), dtype=float), np.cumsum(increments, axis=0)))

    def sample_normalized(self, normalized_time: float) -> dict[str, float]:
        """Sample the exact B-spline flat map at normalized time ``u``."""

        u = min(max(float(normalized_time), 0.0), 1.0)
        speed_d, gamma_d = self._normalized_derivatives(u)
        duration = self.duration_s
        speed_t = speed_d / np.asarray([duration**order for order in range(5)])
        gamma_t = gamma_d / np.asarray([duration**order for order in range(5)])
        v, vd, vdd, vddd, v4 = speed_t
        gamma, gd, gdd, gddd, g4 = gamma_t
        g = float(self.gravity_mps2)
        pos = np.asarray(self.initial_position_m, dtype=float) + duration * self._position_integral(u)
        return {
            "px_m": float(pos[0]), "h_m": float(pos[1]),
            "V_mps": float(v), "gamma_rad": float(gamma),
            "nx": float(vd / g), "nz": float(v * gd / g),
            "jx": float(vdd / g), "jz": float((vd * gd + v * gdd) / g),
            "kx": float(vddd / g),
            "kz": float((vdd * gd + 2.0 * vd * gdd + v * gddd) / g),
            "ellx": float(v4 / g),
            "ellz": float((vddd * gd + 3.0 * vdd * gdd + 3.0 * vd * gddd + v * g4) / g),
        }

    def sample_time(self, time_s: float) -> dict[str, float]:
        """Sample time."""
        return self.sample_normalized(float(time_s) / self.duration_s)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "FlatSplineTrajectory":
        """Rebuild the object from a saved dictionary."""
        if str(payload.get("schema_version")) != "dr-tailsitter-flat-spline-v1":
            raise ValueError("unsupported flat-spline schema version")
        interval_count = int(payload.get("interval_count", -1))
        decision_count(interval_count)
        if int(payload.get("degree", -1)) != DEGREE:
            raise ValueError("serialized flat-spline basis does not match the implemented basis")
        if not np.allclose(np.asarray(payload.get("knots"), dtype=float), _knot_vector(interval_count), rtol=0.0, atol=0.0):
            raise ValueError("serialized flat-spline knot vector does not match the implemented basis")
        direction = str(payload["direction"])
        speed = np.asarray(payload["speed_coefficients_mps"], dtype=float).reshape(-1)
        gamma = np.asarray(payload["gamma_coefficients_rad"], dtype=float).reshape(-1)
        if speed.size != interval_count + DEGREE or gamma.size != interval_count + DEGREE:
            raise ValueError("serialized flat-spline coefficient count is invalid")
        v_particular, gamma_particular, null_basis = endpoint_elimination(direction, interval_count=interval_count)
        _basis, endpoint_matrix, _null, _map = _space(interval_count)
        (v0, gamma0), (v1, gamma1) = endpoint_values(direction)
        row_scales = np.linalg.norm(endpoint_matrix, axis=1)
        v_error = (endpoint_matrix @ speed - _endpoint_rhs(v0, v1)) / row_scales
        gamma_error = (endpoint_matrix @ gamma - _endpoint_rhs(gamma0, gamma1)) / row_scales
        if max(float(np.max(np.abs(v_error))), float(np.max(np.abs(gamma_error)))) > 1e-9:
            raise ValueError("serialized coefficients violate the exact endpoint jet contract")
        free_v = null_basis.T @ (speed - v_particular)
        free_gamma = null_basis.T @ (gamma - gamma_particular)
        decision = np.r_[
            free_v / VELOCITY_FREE_SCALE,
            free_gamma / GAMMA_FREE_SCALE,
            float(payload["duration_s"]) / TIME_DECISION_SCALE,
            float(payload.get("height_drop_m", 0.0)) / DROP_DECISION_SCALE,
        ]
        initial_position = tuple(float(value) for value in payload["initial_position_m"])
        return cls(decision, direction, float(payload["gravity_mps2"]), initial_position)

    def to_dict(self) -> dict[str, Any]:
        """Serialize this object to a plain dict for JSON output."""
        speed, gamma = self.coefficients
        return {
            "schema_version": "dr-tailsitter-flat-spline-v1",
            "degree": DEGREE,
            "interval_count": self.interval_count,
            "knots": _knot_vector(self.interval_count).tolist(),
            "direction": self.direction,
            "duration_s": self.duration_s,
            "height_drop_m": self.height_drop_m,
            "gravity_mps2": float(self.gravity_mps2),
            "initial_position_m": [float(value) for value in self.initial_position_m],
            "speed_coefficients_mps": speed.tolist(),
            "gamma_coefficients_rad": gamma.tolist(),
        }

    def samples_at_times(self, times_s: Iterable[float]) -> list[dict[str, float]]:
        """Samples at times."""
        times = np.asarray(tuple(times_s), dtype=float).reshape(-1)
        if not np.all(np.isfinite(times)):
            raise ValueError("sample times must be finite")
        if np.any(times < -1e-12) or np.any(times > self.duration_s + 1e-12):
            raise ValueError("sample times must lie within the spline duration")
        return [self.sample_time(float(time_s)) for time_s in times]

    def sample_jacobian(self, normalized_time: float) -> tuple[dict[str, float], dict[str, np.ndarray]]:
        """Return flat-map fields and analytic derivatives by normalized OCP q.

        The duration column includes the q-to-seconds scale. Position
        sensitivities include the full prefix integral from u=0, not only the
        current knot span.
        """

        u = min(max(float(normalized_time), 0.0), 1.0)
        values = self.sample_normalized(u)
        qdim = self.decision.size
        v_coeff, gamma_coeff = self.coefficients
        basis_spline = _space(self.interval_count)[0]
        duration = self.duration_s
        deriv_values: list[tuple[float, np.ndarray]] = []
        for order in range(5):
            basis = np.asarray(basis_spline(u, nu=order), dtype=float)
            normalized_v = float(basis @ v_coeff)
            normalized_gamma = float(basis @ gamma_coeff)
            v_value = normalized_v / duration**order
            gamma_value = normalized_gamma / duration**order
            v_jac = np.zeros(qdim, dtype=float)
            gamma_jac = np.zeros(qdim, dtype=float)
            _vp, _gp, null_basis = endpoint_elimination(self.direction, interval_count=self.interval_count)
            v_jac[:self.free_per_curve] = (basis @ null_basis) * VELOCITY_FREE_SCALE / duration**order
            gamma_jac[self.free_per_curve:self.free_count] = (basis @ null_basis) * GAMMA_FREE_SCALE / duration**order
            if order:
                v_jac[self.time_index] = -order * v_value * TIME_DECISION_SCALE / duration
                gamma_jac[self.time_index] = -order * gamma_value * TIME_DECISION_SCALE / duration
            deriv_values.append((v_value, v_jac))
            deriv_values.append((gamma_value, gamma_jac))

        (v, vj), (gamma, gj), (vd, vdj), (gd, gdj), (vdd, vddj), (gdd, gddj), (vddd, vdddj), (gddd, gdddj), (v4, v4j), (g4, g4j) = deriv_values
        gravity = float(self.gravity_mps2)

        def product(left: float, left_jac: np.ndarray, right: float, right_jac: np.ndarray) -> tuple[float, np.ndarray]:
            """Multiply two jet quantities with their Jacobians."""
            return left * right, left_jac * right + right_jac * left

        vgd, vgdj = product(v, vj, gd, gdj)
        vdgd, vdgdj = product(vd, vdj, gd, gdj)
        vgdd, vgddj = product(v, vj, gdd, gddj)
        vddgd, vddgdj = product(vdd, vddj, gd, gdj)
        vdgdd, vdgddj = product(vd, vdj, gdd, gddj)
        vgddd, vgdddj = product(v, vj, gddd, gdddj)
        vdddgd, vdddgdj = product(vddd, vdddj, gd, gdj)
        vddgdd, vddgddj = product(vdd, vddj, gdd, gddj)
        vdgddd, vdgdddj = product(vd, vdj, gddd, gdddj)
        vg4, vg4j = product(v, vj, g4, g4j)

        position_jac = np.zeros((2, qdim), dtype=float)
        knots = _knot_vector(self.interval_count)[DEGREE:self.coefficient_count + 1]
        left_edges = knots[:-1]
        right_edges = np.minimum(knots[1:], u)
        active = right_edges > left_edges
        if np.any(active):
            nodes, weights = self._legendre_rule()
            left = left_edges[active]
            right = right_edges[active]
            mid = 0.5 * (left + right)
            half = 0.5 * (right - left)
            quadrature = mid[:, None] + half[:, None] * nodes[None, :]
            basis = np.asarray(basis_spline(quadrature, nu=0), dtype=float)
            speed = basis @ v_coeff
            angle = basis @ gamma_coeff
            speed_free = (basis @ endpoint_elimination(self.direction, interval_count=self.interval_count)[2]) * VELOCITY_FREE_SCALE
            gamma_free = (basis @ endpoint_elimination(self.direction, interval_count=self.interval_count)[2]) * GAMMA_FREE_SCALE
            wx = half[:, None] * weights[None, :]
            x_integrand = speed * np.cos(angle)
            h_integrand = speed * np.sin(angle)
            position_jac[0, :self.free_per_curve] = duration * np.sum(wx[:, :, None] * speed_free * np.cos(angle)[:, :, None], axis=(0, 1))
            position_jac[1, :self.free_per_curve] = duration * np.sum(wx[:, :, None] * speed_free * np.sin(angle)[:, :, None], axis=(0, 1))
            position_jac[0, self.free_per_curve:self.free_count] = duration * np.sum(wx[:, :, None] * (-speed * np.sin(angle))[:, :, None] * gamma_free, axis=(0, 1))
            position_jac[1, self.free_per_curve:self.free_count] = duration * np.sum(wx[:, :, None] * (speed * np.cos(angle))[:, :, None] * gamma_free, axis=(0, 1))
            integral = np.sum(wx[:, :, None] * np.stack((x_integrand, h_integrand), axis=-1), axis=(0, 1))
            position_jac[:, self.time_index] = integral * TIME_DECISION_SCALE

        jacobian = {
            "px_m": position_jac[0], "h_m": position_jac[1],
            "V_mps": vj, "gamma_rad": gj,
            "nx": vdj / gravity,
            "nz": vgdj / gravity,
            "jx": vddj / gravity,
            "jz": (vdgdj + vgddj) / gravity,
            "kx": vdddj / gravity,
            "kz": (vddgdj + 2.0 * vdgddj + vgdddj) / gravity,
            "ellx": v4j / gravity,
            "ellz": (vdddgdj + 3.0 * vddgddj + 3.0 * vdgdddj + vg4j) / gravity,
        }
        return values, jacobian


def refine_decision(
    decision: np.ndarray,
    direction: str,
    target_interval_count: int,
    *,
    gravity_mps2: float = 9.80665,
    initial_position_m: tuple[float, float] = (0.0, 50.0),
) -> np.ndarray:
    """Insert knots into the same continuous curve for a nested spline basis."""

    source = FlatSplineTrajectory(decision, direction, gravity_mps2, initial_position_m)
    target = int(target_interval_count)
    decision_count(target)
    if target == source.interval_count:
        return source.decision.copy()
    if target < source.interval_count or target % source.interval_count:
        raise ValueError("target spline basis must be an integer refinement of the source")
    curve = source._curve
    source_internal = _knot_vector(source.interval_count)[DEGREE + 1:-(DEGREE + 1)]
    for knot in _knot_vector(target)[DEGREE + 1:-(DEGREE + 1)]:
        if not np.any(np.isclose(source_internal, knot, rtol=0.0, atol=1e-14)):
            curve = curve.insert_knot(float(knot))
    target_knots = _knot_vector(target)
    if not np.allclose(curve.t, target_knots, rtol=0.0, atol=1e-14):
        raise RuntimeError("inserted spline knots differ from the requested nested basis")
    speed_coeff, gamma_coeff = np.asarray(curve.c, dtype=float).T
    v_particular, gamma_particular, null_basis = endpoint_elimination(direction, interval_count=target)
    free_v = null_basis.T @ (speed_coeff - v_particular)
    free_gamma = null_basis.T @ (gamma_coeff - gamma_particular)
    refined = np.r_[
        free_v / VELOCITY_FREE_SCALE,
        free_gamma / GAMMA_FREE_SCALE,
        source.decision[source.time_index], source.decision[source.drop_index],
    ]
    reconstructed = FlatSplineTrajectory(refined, direction, gravity_mps2, initial_position_m)
    for actual, expected in zip(reconstructed.coefficients, (speed_coeff, gamma_coeff)):
        if float(np.max(np.abs(actual - expected))) > 1e-8:
            raise RuntimeError("refined decision failed to reconstruct the inserted spline")
    return refined
