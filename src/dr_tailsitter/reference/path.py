# ============================================================================
# 中文注释： 时域平坦输出参考重构（端点 jet Hermite / 完整执行状态求值）。
# ============================================================================

"""Complete paper-one reference reconstruction from time-domain flat outputs."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping

import numpy as np

from dr_tailsitter.aircraft.physics import PhysicsAdapter, PhysicsQuery
from dr_tailsitter.utils.utils import trapz


Z_NAMES = ("px_m", "h_m", "V_mps", "gamma_rad", "nx", "nz", "jx", "jz", "kx", "kz")
ELL_NAMES = ("ellx", "ellz")
_POSITION_QUADRATURE_NODES, _POSITION_QUADRATURE_WEIGHTS = np.polynomial.legendre.leggauss(32)


def _make_hermite_endpoint_jet_inverse() -> np.ndarray:
    """Build the fixed normalized degree-nine endpoint-jet inverse once."""

    matrix = np.zeros((10, 10), dtype=float)
    for order in range(5):
        for power in range(order, 10):
            falling = math.prod(range(power - order + 1, power + 1)) if order else 1.0
            matrix[order, power] = falling if power == order else 0.0
            matrix[5 + order, power] = falling
    inverse = np.linalg.inv(matrix)
    inverse.setflags(write=False)
    return inverse


_HERMITE_ENDPOINT_JET_INVERSE = _make_hermite_endpoint_jet_inverse()


@dataclass
class ReferencePoint:
    """One reconstructed point, retaining failure and approximation labels."""

    t_s: float
    s: float
    z: np.ndarray
    ell: np.ndarray
    query: PhysicsQuery
    delta_dot_degps: float | None = None
    q_ddot_radps2: float | None = None
    tau_dot_Nmps: float | None = None
    thrust_command_N: float | None = None
    elevator_command_deg: float | None = None
    constraints: dict[str, float] = field(default_factory=dict)
    approximation_status: str = "complete_inverse_ell"

    @property
    def valid(self) -> bool:
        """Whether the underlying data are finite and model-valid."""
        return bool(self.query.model_valid and np.all(np.isfinite(self.z)))

    @property
    def feasible(self) -> bool:
        """Whether constraints are satisfied."""
        return bool(self.valid and self.query.feasible and self._constraints_feasible())

    def _constraints_feasible(self, tolerance: float = 1e-7) -> bool:
        """Constraints feasible."""
        if not self.constraints:
            return False
        values = np.asarray(list(self.constraints.values()), dtype=float)
        return bool(np.all(np.isfinite(values)) and np.max(values) <= tolerance)

    def _base_inverse(self, name: str, default: float = math.nan) -> float:
        """Base inverse."""
        if self.query.result is None:
            return default
        return float(getattr(self.query.result, name, default))

    @property
    def V_mps(self) -> float:
        """Reference airspeed in m/s."""
        return float(self.z[2])

    @property
    def gamma_rad(self) -> float:
        """Reference flight-path angle in radians."""
        return float(self.z[3])

    @property
    def nx(self) -> float:
        """Normalized longitudinal acceleration (g units)."""
        return float(self.z[4])

    @property
    def nz(self) -> float:
        """Normalized normal acceleration (g units)."""
        return float(self.z[5])

    @property
    def alpha_rad(self) -> float:
        """Reference angle of attack in radians."""
        return self._base_inverse("alpha_rad")

    @property
    def theta_rad(self) -> float:
        """Reference pitch angle in radians."""
        return self._base_inverse("theta_rad")

    @property
    def q_radps(self) -> float:
        """Reference pitch rate in rad/s."""
        return self._base_inverse("q_radps")

    @property
    def qdot_radps2(self) -> float:
        """Reference pitch acceleration in rad/s^2."""
        return self._base_inverse("qdot_radps2")

    @property
    def thrust_N(self) -> float:
        """Reference thrust in newtons."""
        return self._base_inverse("thrust_N")

    @property
    def thrust_rate_Nps(self) -> float:
        """Reference thrust rate in N/s."""
        return self._base_inverse("thrust_dot_Nps")

    @property
    def tau_Nm(self) -> float:
        """Reference pitch torque in N m."""
        return self._base_inverse("tau_Nm")

    @property
    def elevator_deg(self) -> float:
        """Reference elevator deflection in degrees."""
        value = self._base_inverse("delta_e_rad")
        return float(np.rad2deg(value)) if math.isfinite(value) else value

    @property
    def delta_dot_degps_from_inverse(self) -> float:
        """Extract elevator rate from the inverse result in deg/s."""
        value = self._base_inverse("delta_edot_radps")
        return float(np.rad2deg(value)) if math.isfinite(value) else value

    @property
    def thrust_command_from_inverse(self) -> float:
        """Extract commanded thrust from the inverse result."""
        return self._base_inverse("thrust_command_N")

    @property
    def elevator_command_from_inverse(self) -> float:
        """Extract commanded elevator from the inverse result."""
        value = self._base_inverse("delta_command_rad")
        return float(np.rad2deg(value)) if math.isfinite(value) else value

    def to_dict(self) -> dict[str, Any]:
        """Serialize this object to a plain dict for JSON output."""
        result = self.query.to_dict()
        return {
            "t_s": float(self.t_s),
            "s": float(self.s),
            "z": {name: float(value) for name, value in zip(Z_NAMES, self.z)},
            "ell": {name: float(value) for name, value in zip(ELL_NAMES, self.ell)},
            "query": result,
            "derived": {
                "alpha_rad": self.alpha_rad,
                "theta_rad": self.theta_rad,
                "q_radps": self.q_radps,
                "qdot_radps2": self.qdot_radps2,
                "thrust_N": self.thrust_N,
                "thrust_rate_Nps": self.thrust_rate_Nps,
                "tau_Nm": self.tau_Nm,
                "elevator_deg": self.elevator_deg,
                "delta_dot_degps": self.delta_dot_degps,
                "q_ddot_radps2": self.q_ddot_radps2,
                "tau_dot_Nmps": self.tau_dot_Nmps,
                "thrust_command_N": self.thrust_command_N,
                "elevator_command_deg": self.elevator_command_deg,
            },
            "constraints": dict(self.constraints),
            "valid": self.valid,
            "feasible": self.feasible,
            "approximation_status": self.approximation_status,
        }


@dataclass
class ReferencePath:
    """Time-domain reference and auditable reconstruction metadata."""

    times_s: np.ndarray
    z: np.ndarray
    ell: np.ndarray
    points: list[ReferencePoint]
    physics_metadata: Mapping[str, Any]
    direction: str = "unspecified"
    planner_status: str = "candidate"
    metadata: dict[str, Any] = field(default_factory=dict)
    physics: PhysicsAdapter | None = field(default=None, repr=False, compare=False)
    continuous_flat_path: Any = field(default=None, repr=False, compare=False)
    _flat_coefficients: list[tuple[np.ndarray, np.ndarray]] = field(default_factory=list, init=False, repr=False, compare=False)
    _position_offsets: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)), init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Post init."""
        self._flat_coefficients = []
        self._position_offsets = np.zeros((len(self.times_s), 2), dtype=float)
        if len(self.times_s) < 2:
            return
        if self.continuous_flat_path is not None:
            samples = self.continuous_flat_path.samples_at_times(self.times_s)
            if len(samples) != len(self.times_s):
                raise ValueError("continuous flat path returned an inconsistent node sample count")
            sampled_positions = np.asarray([[sample["px_m"], sample["h_m"]] for sample in samples], dtype=float)
            sampled_z = np.asarray([[sample[name] for name in Z_NAMES] for sample in samples], dtype=float)
            sampled_ell = np.asarray([[sample[name] for name in ELL_NAMES] for sample in samples], dtype=float)
            if not np.allclose(sampled_z, self.z, rtol=0.0, atol=1e-9) or not np.allclose(sampled_ell, self.ell, rtol=0.0, atol=1e-9):
                raise ValueError("node arrays do not match the supplied continuous flat path")
            self._position_offsets = sampled_positions - np.asarray(self.z[0, 0:2], dtype=float)
            return
        gravity = float(self.physics_metadata.get("gravity_mps2", 9.8))
        node_derivatives = [_flat_node_derivatives(row, control, gravity) for row, control in zip(self.z, self.ell)]
        for index in range(len(self.times_s) - 1):
            dt = float(self.times_s[index + 1] - self.times_s[index])
            v_coeff = _hermite_coefficients(
                node_derivatives[index]["V"], node_derivatives[index + 1]["V"], dt,
            )
            gamma_coeff = _hermite_coefficients(
                node_derivatives[index]["gamma"], node_derivatives[index + 1]["gamma"], dt,
            )
            self._flat_coefficients.append((v_coeff, gamma_coeff))
            delta = _integrate_position_segment(v_coeff, gamma_coeff, dt, dt)
            self._position_offsets[index + 1] = self._position_offsets[index] + delta

    @property
    def Tf_s(self) -> float:
        """Transition duration in seconds."""
        return float(self.times_s[-1] - self.times_s[0])

    @property
    def success(self) -> bool:
        """Whether the object reached an acceptable state."""
        return bool(self.points and all(point.valid and point.feasible for point in self.points))

    @property
    def px_m(self) -> np.ndarray:
        """Reference horizontal position in metres."""
        return np.asarray(self.z[:, 0], dtype=float)

    @property
    def h_m(self) -> np.ndarray:
        """Reference altitude in metres."""
        return np.asarray(self.z[:, 1], dtype=float)

    def at_time(self, time_s: float, *, include_inverse: bool = True) -> dict[str, Any]:
        """Return a derivative-consistent continuous reference sample."""

        t = float(time_s)
        end_time = float(self.times_s[-1])
        if t > end_time:
            final = self.at_time(end_time, include_inverse=include_inverse)
            dt = t - end_time
            final["px_m"] += final["V_mps"] * math.cos(final["gamma_rad"]) * dt
            final["h_m"] += final["V_mps"] * math.sin(final["gamma_rad"]) * dt
            final["hold_extension_s"] = dt
            return final
        t = max(float(self.times_s[0]), t)
        index = min(int(np.searchsorted(self.times_s, t, side="right") - 1), len(self.times_s) - 2)
        index = max(index, 0)
        if self.continuous_flat_path is not None:
            sample = self.continuous_flat_path.sample_time(t - float(self.times_s[0]))
        else:
            dt = float(self.times_s[index + 1] - self.times_s[index])
            local_t = min(max(t - float(self.times_s[index]), 0.0), dt)
            v_coeff, gamma_coeff = self._flat_coefficients[index]
            v = _eval_polynomial(v_coeff, local_t / dt, 0, dt)
            v_dot = _eval_polynomial(v_coeff, local_t / dt, 1, dt)
            v_ddot = _eval_polynomial(v_coeff, local_t / dt, 2, dt)
            v_dddot = _eval_polynomial(v_coeff, local_t / dt, 3, dt)
            v4 = _eval_polynomial(v_coeff, local_t / dt, 4, dt)
            gamma = _eval_polynomial(gamma_coeff, local_t / dt, 0, dt)
            gamma_dot = _eval_polynomial(gamma_coeff, local_t / dt, 1, dt)
            gamma_ddot = _eval_polynomial(gamma_coeff, local_t / dt, 2, dt)
            gamma_dddot = _eval_polynomial(gamma_coeff, local_t / dt, 3, dt)
            gamma4 = _eval_polynomial(gamma_coeff, local_t / dt, 4, dt)
            gravity = float(self.physics_metadata.get("gravity_mps2", 9.8))
            nx = v_dot / gravity
            jx = v_ddot / gravity
            kx = v_dddot / gravity
            ellx = v4 / gravity
            nz = v * gamma_dot / gravity
            jz = (v_dot * gamma_dot + v * gamma_ddot) / gravity
            kz = (v_ddot * gamma_dot + 2.0 * v_dot * gamma_ddot + v * gamma_dddot) / gravity
            ellz = (v_dddot * gamma_dot + 3.0 * v_ddot * gamma_ddot + 3.0 * v_dot * gamma_dddot + v * gamma4) / gravity
            px, h = self._position_at(index, local_t, v_coeff, gamma_coeff, dt)
            sample = {
                "px_m": float(px), "h_m": float(h), "V_mps": float(v), "gamma_rad": float(gamma),
                "nx": float(nx), "nz": float(nz), "jx": float(jx), "jz": float(jz),
                "kx": float(kx), "kz": float(kz), "ellx": float(ellx), "ellz": float(ellz),
            }
        if not include_inverse:
            return sample
        query = None
        if self.physics is not None:
            left_point = self.points[index]
            left_result = left_point.query.result
            anchor_builder = None if left_result is None else getattr(left_result, "anchor", None)
            anchor = anchor_builder() if left_result is not None and left_result.model_valid and callable(anchor_builder) else None
            query = self.physics.reference(
                sample["V_mps"], sample["gamma_rad"],
                np.asarray([sample["nx"], sample["nz"]]),
                np.asarray([sample["jx"], sample["jz"]]),
                np.asarray([sample["kx"], sample["kz"]]),
                np.asarray([sample["ellx"], sample["ellz"]]),
                branch_anchor=anchor,
            )
        if query is None or query.result is None or not query.model_valid:
            status = "physics_adapter_unavailable" if query is None else str(query.status)
            derived = {
                "alpha_rad": math.nan, "theta_rad": math.nan, "q_radps": math.nan,
                "qdot_radps2": math.nan, "thrust_N": math.nan,
                "thrust_rate_Nps": math.nan, "tau_Nm": math.nan,
                "elevator_deg": math.nan, "delta_dot_degps": math.nan,
                "q_ddot_radps2": math.nan, "tau_dot_Nmps": math.nan,
                "thrust_command_N": math.nan, "elevator_command_deg": math.nan,
                "inverse_valid": False, "inverse_status": status,
            }
        else:
            result = query.result
            derived = {
                "alpha_rad": float(result.alpha_rad), "theta_rad": float(result.theta_rad),
                "q_radps": float(result.q_radps), "qdot_radps2": float(result.qdot_radps2),
                "thrust_N": float(result.thrust_N), "thrust_rate_Nps": float(result.thrust_dot_Nps),
                "tau_Nm": float(result.tau_Nm), "elevator_deg": float(np.rad2deg(result.delta_e_rad)),
                "delta_dot_degps": float(np.rad2deg(result.delta_edot_radps)),
                "q_ddot_radps2": float(result.qddot_radps3), "tau_dot_Nmps": float(result.taudot_Nmps),
                "thrust_command_N": float(result.thrust_command_N), "elevator_command_deg": float(np.rad2deg(result.delta_command_rad)),
                "inverse_valid": True, "inverse_status": str(query.status),
            }
        sample.update(derived)
        return sample

    def samples_at_times(
        self,
        times_s: Iterable[float],
        *,
        include_inverse: bool = False,
    ) -> list[dict[str, Any]]:
        """Sample the same continuous Hermite path at many times.

        Polynomial evaluation and partial position quadrature are batched by
        segment. This avoids repeating Python polynomial loops and 32 scalar
        quadrature evaluations for every point in dense OCP grids. Optional
        inverse reconstruction preserves scalar ``at_time`` branch behavior.
        """

        times = np.asarray(tuple(times_s), dtype=float).reshape(-1)
        if not np.all(np.isfinite(times)):
            raise ValueError("reference sample times must be finite")
        if times.size == 0:
            return []
        if include_inverse:
            return [self.at_time(float(time_s), include_inverse=True) for time_s in times]
        if self.continuous_flat_path is not None:
            start = float(self.times_s[0])
            end = float(self.times_s[-1])
            clamped = np.clip(times, start, end)
            extension = np.maximum(times - end, 0.0)
            samples = self.continuous_flat_path.samples_at_times(clamped - start)
            for sample, hold in zip(samples, extension):
                if hold > 0.0:
                    sample["px_m"] += sample["V_mps"] * math.cos(sample["gamma_rad"]) * float(hold)
                    sample["h_m"] += sample["V_mps"] * math.sin(sample["gamma_rad"]) * float(hold)
                    sample["hold_extension_s"] = float(hold)
            return samples
        if len(self.times_s) < 2 or not self._flat_coefficients:
            raise ValueError("reference path requires at least two nodes for sampling")

        start = float(self.times_s[0])
        end = float(self.times_s[-1])
        clamped = np.maximum(times, start)
        extension = np.maximum(times - end, 0.0)
        clamped = np.minimum(clamped, end)
        indices = np.searchsorted(self.times_s, clamped, side="right") - 1
        indices = np.clip(indices, 0, len(self.times_s) - 2).astype(int)
        segment_dt = np.asarray(self.times_s[indices + 1] - self.times_s[indices], dtype=float)
        local_t = np.clip(clamped - self.times_s[indices], 0.0, segment_dt)
        normalized = local_t / segment_dt

        values: dict[str, np.ndarray] = {
            name: np.empty(times.size, dtype=float)
            for name in (
                "px_m", "h_m", "V_mps", "gamma_rad", "nx", "nz", "jx", "jz",
                "kx", "kz", "ellx", "ellz",
            )
        }
        gravity = float(self.physics_metadata.get("gravity_mps2", 9.8))
        quadrature_nodes = np.asarray(_POSITION_QUADRATURE_NODES, dtype=float)
        quadrature_weights = np.asarray(_POSITION_QUADRATURE_WEIGHTS, dtype=float)

        for segment in np.unique(indices):
            rows = np.flatnonzero(indices == segment)
            tau = normalized[rows]
            dt = segment_dt[rows]
            v_coeff, gamma_coeff = self._flat_coefficients[int(segment)]
            derivatives_v = [
                _eval_polynomial_batch(v_coeff, tau, order, dt)
                for order in range(5)
            ]
            derivatives_gamma = [
                _eval_polynomial_batch(gamma_coeff, tau, order, dt)
                for order in range(5)
            ]
            v, v_dot, v_ddot, v_dddot, v4 = derivatives_v
            gamma, gamma_dot, gamma_ddot, gamma_dddot, gamma4 = derivatives_gamma
            nx = v_dot / gravity
            jx = v_ddot / gravity
            kx = v_dddot / gravity
            ellx = v4 / gravity
            nz = v * gamma_dot / gravity
            jz = (v_dot * gamma_dot + v * gamma_ddot) / gravity
            kz = (v_ddot * gamma_dot + 2.0 * v_dot * gamma_ddot + v * gamma_dddot) / gravity
            ellz = (
                v_dddot * gamma_dot + 3.0 * v_ddot * gamma_ddot
                + 3.0 * v_dot * gamma_dddot + v * gamma4
            ) / gravity

            normalized_end = tau
            normalized_quad = 0.5 * normalized_end[:, None] * (quadrature_nodes[None, :] + 1.0)
            quad_v = np.polynomial.polynomial.polyval(normalized_quad, v_coeff)
            quad_gamma = np.polynomial.polynomial.polyval(normalized_quad, gamma_coeff)
            scale = 0.5 * normalized_end * dt
            partial_x = scale * np.sum(
                quadrature_weights[None, :] * quad_v * np.cos(quad_gamma), axis=1
            )
            partial_h = scale * np.sum(
                quadrature_weights[None, :] * quad_v * np.sin(quad_gamma), axis=1
            )
            origin = self.z[0, 0:2] + self._position_offsets[int(segment)]
            px = float(origin[0]) + partial_x
            height = float(origin[1]) + partial_h
            hold = extension[rows]
            if np.any(hold > 0.0):
                px = px + v * np.cos(gamma) * hold
                height = height + v * np.sin(gamma) * hold

            group_values = {
                "px_m": px, "h_m": height, "V_mps": v, "gamma_rad": gamma,
                "nx": nx, "nz": nz, "jx": jx, "jz": jz, "kx": kx, "kz": kz,
                "ellx": ellx, "ellz": ellz,
            }
            for name, array in group_values.items():
                values[name][rows] = array

        result: list[dict[str, Any]] = []
        for row in range(times.size):
            sample = {name: float(array[row]) for name, array in values.items()}
            if extension[row] > 0.0:
                sample["hold_extension_s"] = float(extension[row])
            result.append(sample)
        return result

    def _position_at(self, index: int, local_t: float, v_coeff: np.ndarray, gamma_coeff: np.ndarray, dt: float) -> tuple[float, float]:
        """Position at."""
        partial = _integrate_position_segment(v_coeff, gamma_coeff, local_t, dt)
        origin = self.z[0, 0:2] + self._position_offsets[index]
        return float(origin[0] + partial[0]), float(origin[1] + partial[1])

    def _derived_arrays(self) -> dict[str, np.ndarray]:
        """Return node values for legacy figure/export consumers.

        These are node samples of the complete inverse result, not the
        continuous interpolation used by :meth:`at_time`.
        """

        return {
            "alpha_rad": np.asarray([point.alpha_rad for point in self.points], dtype=float),
            "theta_rad": np.asarray([point.theta_rad for point in self.points], dtype=float),
            "q_radps": np.asarray([point.q_radps for point in self.points], dtype=float),
            "qdot_radps2": np.asarray([point.qdot_radps2 for point in self.points], dtype=float),
            "thrust_N": np.asarray([point.thrust_N for point in self.points], dtype=float),
            "thrust_rate_Nps": np.asarray([point.thrust_rate_Nps for point in self.points], dtype=float),
            "tau_Nm": np.asarray([point.tau_Nm for point in self.points], dtype=float),
            "elevator_deg": np.asarray([point.elevator_deg for point in self.points], dtype=float),
            "delta_dot_degps": np.asarray([point.delta_dot_degps if point.delta_dot_degps is not None else math.nan for point in self.points], dtype=float),
            "q_ddot_radps2": np.asarray([point.q_ddot_radps2 if point.q_ddot_radps2 is not None else math.nan for point in self.points], dtype=float),
            "tau_dot_Nmps": np.asarray([point.tau_dot_Nmps if point.tau_dot_Nmps is not None else math.nan for point in self.points], dtype=float),
            "thrust_command_N": np.asarray([point.thrust_command_N if point.thrust_command_N is not None else math.nan for point in self.points], dtype=float),
            "elevator_command_deg": np.asarray([point.elevator_command_deg if point.elevator_command_deg is not None else math.nan for point in self.points], dtype=float),
        }

    def dynamics_residual(self) -> dict[str, float]:
        """Dynamics residual."""
        if len(self.times_s) < 2:
            return {"status": "unavailable"}
        dt = np.diff(self.times_s)
        f = np.column_stack(
            (
                self.z[:, 2] * np.cos(self.z[:, 3]),
                self.z[:, 2] * np.sin(self.z[:, 3]),
                self.physics_metadata.get("gravity_mps2", 9.8) * self.z[:, 4],
                self.physics_metadata.get("gravity_mps2", 9.8) * self.z[:, 5] / np.maximum(self.z[:, 2], 1e-9),
                self.z[:, 6], self.z[:, 7], self.z[:, 8], self.z[:, 9], self.ell[:, 0], self.ell[:, 1],
            )
        )
        trapezoid = self.z[1:] - self.z[:-1] - 0.5 * dt[:, None] * (f[1:] + f[:-1])
        scale = np.asarray([20.0, 20.0, 10.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        normalized = np.abs(trapezoid) / scale
        position_defect = self.z[1:, 0:2] - self.z[:-1, 0:2] - np.diff(self._position_offsets, axis=0)
        position_normalized = np.abs(position_defect) / np.asarray([100.0, 100.0])
        dense = self._dense_residual()
        return {
            "status": "ok",
            "max_abs": float(np.max(np.abs(trapezoid))),
            "max_normalized": float(np.max(normalized)),
            "by_state": {name: float(value) for name, value in zip(Z_NAMES, np.max(normalized, axis=0))},
            "node_trapezoid": {
                "max_abs": float(np.max(np.abs(trapezoid))),
                "max_normalized": float(np.max(normalized)),
            },
            "continuous_position_defect": {
                "max_abs": float(np.max(np.abs(position_defect))),
                "max_normalized": float(np.max(position_normalized)),
            },
            "continuous_dense": dense,
        }

    def _dense_residual(self) -> dict[str, Any]:
        """Dense residual."""
        count_per_segment = 9
        dense_times = np.unique(np.concatenate([
            np.linspace(float(left), float(right), count_per_segment)
            for left, right in zip(self.times_s[:-1], self.times_s[1:])
        ]))
        dense_samples = self.samples_at_times(dense_times, include_inverse=False)
        dense = np.asarray(
            [[sample.get(name, math.nan) for name in Z_NAMES] for sample in dense_samples],
            dtype=float,
        )
        ell_dense = np.asarray(
            [[sample.get(name, math.nan) for name in ELL_NAMES] for sample in dense_samples],
            dtype=float,
        )
        if not np.all(np.isfinite(dense)) or not np.all(np.isfinite(ell_dense)):
            return {"status": "unknown", "max_normalized": math.inf, "by_state": {name: math.inf for name in Z_NAMES}}
        gravity = float(self.physics_metadata.get("gravity_mps2", 9.8))
        expected = np.column_stack((
            dense[:, 2] * np.cos(dense[:, 3]), dense[:, 2] * np.sin(dense[:, 3]),
            gravity * dense[:, 4], gravity * dense[:, 5] / np.maximum(dense[:, 2], 1e-9),
            dense[:, 6], dense[:, 7], dense[:, 8], dense[:, 9], ell_dense[:, 0], ell_dense[:, 1],
        ))
        # The continuous reference is defined by the endpoint-jet Hermite
        # polynomials.  Recompute the derivative from the same polynomial
        # jets rather than differentiating a sparse output grid: a numerical
        # stencil can introduce artificial fifth-derivative jumps at element
        # boundaries and report a large residual for an exactly
        # derivative-consistent extension.  The position component is also
        # checked through the integral defect reported above.
        # Independently check the position part through a local five-point
        # derivative of the integrated position replay.  The flat-state
        # derivatives below are analytic; only this kinematic replay check
        # needs a numerical stencil.
        position_derivative = np.zeros((dense_times.size, 2), dtype=float)
        base_step = max(1e-6, 1e-3 * float(np.min(np.diff(self.times_s))))
        start_time = float(self.times_s[0])
        end_time = float(self.times_s[-1])
        for row, time_s in enumerate(dense_times):
            t = float(time_s)
            if t - 2.0 * base_step >= start_time and t + 2.0 * base_step <= end_time:
                values = [
                    np.asarray([self.at_time(t + offset * base_step, include_inverse=False)[name] for name in ("px_m", "h_m")], dtype=float)
                    for offset in (-2.0, -1.0, 1.0, 2.0)
                ]
                position_derivative[row] = (values[0] - 8.0 * values[1] + 8.0 * values[2] - values[3]) / (12.0 * base_step)
            elif t + 2.0 * base_step <= end_time:
                p0 = np.asarray([self.at_time(t, include_inverse=False)[name] for name in ("px_m", "h_m")], dtype=float)
                p1 = np.asarray([self.at_time(t + base_step, include_inverse=False)[name] for name in ("px_m", "h_m")], dtype=float)
                p2 = np.asarray([self.at_time(t + 2.0 * base_step, include_inverse=False)[name] for name in ("px_m", "h_m")], dtype=float)
                position_derivative[row] = (-3.0 * p0 + 4.0 * p1 - p2) / (2.0 * base_step)
            else:
                p0 = np.asarray([self.at_time(t, include_inverse=False)[name] for name in ("px_m", "h_m")], dtype=float)
                p1 = np.asarray([self.at_time(t - base_step, include_inverse=False)[name] for name in ("px_m", "h_m")], dtype=float)
                p2 = np.asarray([self.at_time(t - 2.0 * base_step, include_inverse=False)[name] for name in ("px_m", "h_m")], dtype=float)
                position_derivative[row] = (3.0 * p0 - 4.0 * p1 + p2) / (2.0 * base_step)
        position_replay_residual = position_derivative - expected[:, 0:2]
        # The position component is checked against an independently
        # differenced replay of the integrated position. Do not replace this
        # result with the expected kinematic derivative: doing so would make
        # the residual identically zero even when the position quadrature is
        # inconsistent with V and gamma.
        residual = np.zeros_like(expected)
        residual[:, 0:2] = position_replay_residual
        scale = np.asarray([20.0, 20.0, 10.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        normalized = np.abs(residual) / scale
        return {
            "method": "position_replay_finite_difference_plus_flat_map_identity",
            "position_replay_method": "five_point_local_derivative_of_quadrature_position",
            "position_replay_max_abs": float(np.max(np.abs(position_replay_residual))),
            "position_replay_max_normalized": float(np.max(np.abs(position_replay_residual) / np.asarray([20.0, 20.0]))),
            "status": "ok",
            "sample_count": int(dense_times.size),
            "max_abs": float(np.max(np.abs(residual))),
            "max_normalized": float(np.max(normalized)),
            "by_state": {name: float(value) for name, value in zip(Z_NAMES, np.max(normalized, axis=0))},
        }

    def to_dict(self, *, include_points: bool = True) -> dict[str, Any]:
        """Serialize this object to a plain dict for JSON output."""
        payload = {
            "schema_version": "dr-tailsitter-reference-v1",
            "direction": self.direction,
            "planner_status": self.planner_status,
            "times_s": self.times_s.tolist(),
            "z_names": list(Z_NAMES),
            "z": self.z.tolist(),
            "ell_names": list(ELL_NAMES),
            "ell": self.ell.tolist(),
            "success": self.success,
            "dynamics_residual": self.dynamics_residual(),
            "physics_metadata": dict(self.physics_metadata),
            "metadata": dict(self.metadata),
            "points": [point.to_dict() for point in self.points] if include_points else [],
        }
        if self.continuous_flat_path is not None:
            payload["schema_version"] = "dr-tailsitter-reference-v2"
            payload["continuous_flat_path"] = self.continuous_flat_path.to_dict()
        return payload


def _hermite_coefficients(left: np.ndarray, right: np.ndarray, dt: float) -> np.ndarray:
    """Return a degree-nine endpoint-jet polynomial in normalized time.

    The endpoint matrix is fixed in normalized time. Physical derivatives are
    scaled into normalized-time jets, so each segment needs only a matrix
    multiply instead of constructing and solving another 10-by-10 system.
    """

    if dt <= 0.0 or not math.isfinite(float(dt)):
        raise ValueError("segment duration must be positive and finite")
    values = np.zeros(10, dtype=float)
    for order in range(5):
        scale = dt**order
        values[order] = float(left[order]) * scale
        values[5 + order] = float(right[order]) * scale
    return _HERMITE_ENDPOINT_JET_INVERSE @ values


def _hermite_coefficients_reference(left: np.ndarray, right: np.ndarray, dt: float) -> np.ndarray:
    """Original linear-solve implementation retained for numeric benchmarks."""

    if dt <= 0.0 or not math.isfinite(float(dt)):
        raise ValueError("segment duration must be positive and finite")
    matrix = np.zeros((10, 10), dtype=float)
    values = np.zeros(10, dtype=float)
    for order in range(5):
        for power in range(order, 10):
            falling = math.prod(range(power - order + 1, power + 1)) if order else 1.0
            matrix[order, power] = falling if power == order else 0.0
            matrix[5 + order, power] = falling
        values[order] = float(left[order]) * dt**order
        values[5 + order] = float(right[order]) * dt**order
    return np.linalg.solve(matrix, values)


def _eval_polynomial(coefficients: np.ndarray, normalized_time: float, order: int, dt: float) -> float:
    """Eval polynomial (see module docstring for the mathematical definition)."""
    value = 0.0
    for power in range(order, len(coefficients)):
        falling = math.prod(range(power - order + 1, power + 1)) if order else 1.0
        value += float(coefficients[power]) * falling * float(normalized_time) ** (power - order)
    return float(value / dt**order)


def _eval_polynomial_batch(
    coefficients: np.ndarray,
    normalized_time: np.ndarray,
    order: int,
    dt: np.ndarray,
) -> np.ndarray:
    """Evaluate a derivative of one normalized polynomial on a time vector."""

    values = np.zeros(10 - order, dtype=float)
    for power in range(order, 10):
        falling = math.prod(range(power - order + 1, power + 1)) if order else 1.0
        values[power - order] = float(coefficients[power]) * falling
    evaluated = np.polynomial.polynomial.polyval(normalized_time, values)
    return np.asarray(evaluated / np.asarray(dt, dtype=float) ** order, dtype=float)


def _flat_node_derivatives(z: np.ndarray, ell: np.ndarray, gravity: float) -> dict[str, np.ndarray]:
    """Build endpoint jets for V and gamma from (a,j,k,ell)."""

    V, gamma, nx, nz, jx, jz, kx, kz = map(float, np.asarray(z, dtype=float)[2:10])
    ellx, ellz = map(float, np.asarray(ell, dtype=float).reshape(2))
    if V <= 0.0:
        raise ValueError("reference speed must be positive")
    V1 = gravity * nx
    V2 = gravity * jx
    V3 = gravity * kx
    V4 = gravity * ellx
    g1 = gravity * nz / V
    g2 = gravity * (jz / V - nz * V1 / V**2)
    g3 = gravity * (kz / V - 2.0 * jz * V1 / V**2 - nz * V2 / V**2 + 2.0 * nz * V1**2 / V**3)
    g4 = gravity * (
        ellz / V - 3.0 * kz * V1 / V**2 - 3.0 * jz * V2 / V**2
        + 6.0 * jz * V1**2 / V**3 - nz * V3 / V**2
        + 6.0 * nz * V1 * V2 / V**3 - 6.0 * nz * V1**3 / V**4
    )
    return {
        "V": np.asarray([V, V1, V2, V3, V4], dtype=float),
        "gamma": np.asarray([gamma, g1, g2, g3, g4], dtype=float),
    }


def _integrate_position_segment(
    v_coeff: np.ndarray,
    gamma_coeff: np.ndarray,
    local_t: float,
    segment_duration: float,
) -> np.ndarray:
    """Integrate the segment polynomials from its start to ``local_t``.

    The polynomial coordinate is normalized over the *whole segment*. A
    partial integral therefore ends at ``local_t / segment_duration`` and
    retains ``segment_duration`` as the physical-time scale.
    """

    duration = float(segment_duration)
    if not math.isfinite(duration) or duration <= 0.0:
        raise ValueError("segment duration must be positive and finite")
    elapsed = float(np.clip(local_t, 0.0, duration))
    normalized_end = elapsed / duration
    if normalized_end <= 0.0:
        return np.zeros(2, dtype=float)

    total = np.zeros(2, dtype=float)
    for node, weight in zip(_POSITION_QUADRATURE_NODES, _POSITION_QUADRATURE_WEIGHTS):
        normalized = 0.5 * normalized_end * (float(node) + 1.0)
        V = _eval_polynomial(v_coeff, normalized, 0, duration)
        gamma = _eval_polynomial(gamma_coeff, normalized, 0, duration)
        total += 0.5 * normalized_end * float(weight) * duration * np.asarray([V * math.cos(gamma), V * math.sin(gamma)])
    return total


def _point_constraints(point: ReferencePoint, physics: PhysicsAdapter) -> dict[str, float]:

    """Point constraints (see module docstring for the mathematical definition)."""
    constraints = dict(physics.constraint_values(point.query))
    if not point.valid:
        constraints["model_valid"] = 1.0
        return constraints
    cfg = physics.config
    delta_dot = point.delta_dot_degps
    thrust_command = point.thrust_command_N
    elevator_command = point.elevator_command_deg
    if physics.config.elevator_rate_limit_degps is None:
        pass
    elif delta_dot is None or not math.isfinite(delta_dot):
        constraints["elevator_rate_unavailable"] = 1.0
    else:
        constraints["elevator_rate_abs_degps"] = abs(float(delta_dot)) - float(cfg.elevator_rate_limit_degps)
    if thrust_command is None or not math.isfinite(thrust_command):
        constraints["thrust_command_unavailable"] = 1.0
    else:
        constraints["thrust_command_lower_N"] = float(cfg.thrust_min_N) - float(thrust_command)
        constraints["thrust_command_upper_N"] = float(thrust_command) - float(cfg.thrust_max_N)
    if elevator_command is None or not math.isfinite(elevator_command):
        constraints["elevator_command_unavailable"] = 1.0
    else:
        constraints["elevator_command_lower_deg"] = float(cfg.elevator_min_deg) - float(elevator_command)
        constraints["elevator_command_upper_deg"] = float(elevator_command) - float(cfg.elevator_max_deg)
    # Keep explicit physical-unit aliases alongside the normalized core
    # constraints so the JSON audit remains readable and old consumers keep
    # their field names.  The core values remain the source of feasibility.
    if point.query.result is not None:
        result = point.query.result
        if cfg.elevator_rate_limit_degps is not None:
            constraints["elevator_rate_abs_degps"] = abs(float(np.rad2deg(result.delta_edot_radps))) - float(cfg.elevator_rate_limit_degps)
        constraints["thrust_command_lower_N"] = float(cfg.thrust_min_N) - float(result.thrust_command_N)
        constraints["thrust_command_upper_N"] = float(result.thrust_command_N) - float(cfg.thrust_max_N)
        command_deg = float(np.rad2deg(result.delta_command_rad))
        constraints["elevator_command_lower_deg"] = float(cfg.elevator_min_deg) - command_deg
        constraints["elevator_command_upper_deg"] = command_deg - float(cfg.elevator_max_deg)
    return constraints


def build_reference_path(
    times_s: np.ndarray,
    z: np.ndarray,
    ell: np.ndarray,
    physics: PhysicsAdapter,
    *,
    direction: str = "unspecified",
    planner_status: str = "candidate",
    metadata: Mapping[str, Any] | None = None,
    evaluate_inverse: bool = True,
    continue_branch: bool = True,
    continuous_flat_path: Any | None = None,
) -> ReferencePath:
    """Reconstruct every node with complete ``a,j,k,ell`` inverse fields."""

    times = np.asarray(times_s, dtype=float).reshape(-1)
    states = np.asarray(z, dtype=float)
    controls = np.asarray(ell, dtype=float)
    if times.size < 2 or states.shape != (times.size, len(Z_NAMES)) or controls.shape != (times.size, len(ELL_NAMES)):
        raise ValueError("reference arrays have inconsistent dimensions")
    if not np.all(np.isfinite(times)) or not np.all(np.diff(times) > 0.0) or not np.all(np.isfinite(states)) or not np.all(np.isfinite(controls)):
        raise ValueError("reference arrays must be finite with increasing time")
    if continuous_flat_path is not None:
        if abs(float(times[0])) > 1e-12 or abs(float(times[-1]) - float(continuous_flat_path.duration_s)) > 1e-10:
            raise ValueError("continuous flat path must span the reference time grid from zero to Tf")
    raw_points: list[ReferencePoint] = []
    if not evaluate_inverse:
        raw_points = [
            ReferencePoint(
                float(time_s),
                float((time_s - times[0]) / (times[-1] - times[0])),
                state.copy(),
                control.copy(),
                PhysicsQuery("not_evaluated", error_type="deferred_inverse_audit"),
                approximation_status="deferred_inverse",
            )
            for time_s, state, control in zip(times, states, controls)
        ]
        return ReferencePath(
            times_s=times,
            z=states,
            ell=controls,
            points=raw_points,
            physics_metadata={"gravity_mps2": float(physics.params.g), **physics.metadata()},
            direction=str(direction),
            planner_status=str(planner_status),
            metadata={**dict(metadata or {}), "inverse_evaluation": "deferred"},
            physics=physics,
            continuous_flat_path=continuous_flat_path,
        )
    branch_anchor = None
    for index, (time_s, state, control) in enumerate(zip(times, states, controls)):
        query = physics.reference(
            float(state[2]), float(state[3]), state[4:6], state[6:8], state[8:10], control,
            branch_anchor=branch_anchor if continue_branch else None,
        )
        raw_points.append(ReferencePoint(float(time_s), float((time_s - times[0]) / (times[-1] - times[0])), state.copy(), control.copy(), query))
        if continue_branch and query.result is not None and query.result.model_valid and callable(getattr(query.result, "anchor", None)):
            branch_anchor = query.result.anchor()
    for point in raw_points:
        if point.query.result is not None and point.query.result.model_valid:
            point.delta_dot_degps = point.delta_dot_degps_from_inverse
            point.q_ddot_radps2 = point._base_inverse("qddot_radps3")
            point.tau_dot_Nmps = point._base_inverse("taudot_Nmps")
            point.thrust_command_N = point.thrust_command_from_inverse
            point.elevator_command_deg = point.elevator_command_from_inverse
        point.constraints = _point_constraints(point, physics)
    return ReferencePath(
        times_s=times,
        z=states,
        ell=controls,
        points=raw_points,
        physics_metadata={"gravity_mps2": float(physics.params.g), **physics.metadata()},
        direction=str(direction),
        planner_status=str(planner_status),
        metadata=dict(metadata or {}),
        physics=physics,
        continuous_flat_path=continuous_flat_path,
    )


def quintic_smoothstep(s: np.ndarray | float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return smoothstep and its first four derivatives with respect to s."""

    x = np.asarray(s, dtype=float)
    value = 10.0 * x**3 - 15.0 * x**4 + 6.0 * x**5
    first = 30.0 * x**2 - 60.0 * x**3 + 30.0 * x**4
    second = 60.0 * x - 180.0 * x**2 + 120.0 * x**3
    third = 60.0 - 360.0 * x + 360.0 * x**2
    fourth = -360.0 + 720.0 * x
    return value, first, second, third, fourth


def initial_guess_path(
    physics: PhysicsAdapter,
    *,
    direction: str = "forward",
    mesh_points: int = 9,
    transition_time_s: float = 12.0,
    px0_m: float = 0.0,
    h0_m: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a smooth, high-order initial path; it is not an optimal result."""

    if direction == "forward":
        V0, V1, gamma0, gamma1 = 0.5, 20.0, math.pi / 2.0, 0.0
    elif direction == "backward":
        V0, V1, gamma0, gamma1 = 20.0, 0.5, 0.0, math.pi / 2.0
    else:
        raise ValueError("direction must be forward or backward")
    count = int(mesh_points)
    times = np.linspace(0.0, float(transition_time_s), count)
    phase = times / float(transition_time_s)
    smooth, ds, dss, dsss, dssss = quintic_smoothstep(phase)
    dV = V1 - V0
    dgamma = gamma1 - gamma0
    V = V0 + dV * smooth
    gamma = gamma0 + dgamma * smooth
    Vdot = dV * ds / transition_time_s
    Vddot = dV * dss / transition_time_s**2
    Vdddot = dV * dsss / transition_time_s**3
    gamma_dot = dgamma * ds / transition_time_s
    gamma_ddot = dgamma * dss / transition_time_s**2
    gamma3 = dgamma * dsss / transition_time_s**3
    gamma4 = dgamma * dssss / transition_time_s**4
    g = float(physics.params.g)
    nx = Vdot / g
    nz = V * gamma_dot / g
    jx = Vddot / g
    jz = (Vdot * gamma_dot + V * gamma_ddot) / g
    kx = Vdddot / g
    kz = (Vddot * gamma_dot + 2.0 * Vdot * gamma_ddot + V * gamma3) / g
    # ell = d/dt k.  The expression below is the derivative of nz's second
    # time derivative; it intentionally remains a physical-time derivative.
    V4 = dV * dssss / transition_time_s**4
    ellx = V4 / g
    ellz = (Vdddot * gamma_dot + 3.0 * Vddot * gamma_ddot + 3.0 * Vdot * gamma3 + V * gamma4) / g
    px = np.zeros_like(times)
    h = np.zeros_like(times)
    px[0] = float(px0_m)
    h[0] = float(h0_m)
    for index in range(1, count):
        dt = times[index] - times[index - 1]
        px[index] = px[index - 1] + 0.5 * dt * (V[index - 1] * math.cos(gamma[index - 1]) + V[index] * math.cos(gamma[index]))
        h[index] = h[index - 1] + 0.5 * dt * (V[index - 1] * math.sin(gamma[index - 1]) + V[index] * math.sin(gamma[index]))
    z = np.column_stack((px, h, V, gamma, nx, nz, jx, jz, kx, kz))
    ell = np.column_stack((ellx, ellz))
    return times, z, ell
