"""Sequential direct transcription of the flat-spline reference OCP (alpha eliminated inside each evaluation).

Split from planning/ocp.py on 2026-10-28 without changing any computation.
"""
from __future__ import annotations

import hashlib
import math
from collections import OrderedDict
from contextlib import nullcontext
from typing import Any, Iterable, Mapping

import numpy as np

from dr_tailsitter.capability.demand import DemandTemplate
from dr_tailsitter.reference.flat_spline import (
    FlatSplineTrajectory,
    decision_count as flat_spline_decision_count,
    seed_decision as flat_spline_seed_decision,
)
from dr_tailsitter.aircraft.physics import PhysicsAdapter
from dr_tailsitter.capability.maneuver import constant_on_branch, query_anchor
from dr_tailsitter.reference.objectives import reference_height_integral, spline_height_integral
from dr_tailsitter.capability.reserve_profile import physical_demand_scale
from dr_tailsitter.reference.path import ELL_NAMES, Z_NAMES, ReferencePath, build_reference_path, initial_guess_path
from dr_tailsitter.utils.telemetry import OCPTelemetry


from dr_tailsitter.ocp.config import OCPConfig, display_mode_label, reserve_mode_witness_points


Z_SCALE = np.asarray([100.0, 100.0, 20.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=float)


ELL_SCALE = np.asarray([2.0, 2.0], dtype=float)


DYNAMICS_SCALE = np.asarray([20.0, 20.0, 10.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=float)


DENSE_XI_CACHE_MAX_BYTES = 4 * 1024 * 1024


def load_minimize() -> Any:
    """Load minimize."""
    try:
        from scipy.optimize import minimize
    except Exception as error:  # pragma: no cover - exercised on unsupported runtimes
        raise RuntimeError("paper-one OCP requires scipy.optimize.minimize") from error
    return minimize


class FixedCoordinateMap:
    """Keep the reference/checkpoint format while removing fixed NLP coordinates.

    A shortest-time spline has no free drop epigraph.  A fixed-duration spline
    has no free time coordinate.  The full vector is retained at every audit
    and serialization boundary, but neither constant is passed to a solver.
    """

    def __init__(self, config: OCPConfig, full_size: int) -> None:
        """Init."""
        if config.state_bound_mode != "spline_coefficients":
            raise NotImplementedError("sampled_path state bounds are implemented in the lifted transcription only")
        self.full_size = int(full_size)
        fixed: dict[int, float] = {}
        if config.parameterization == "flat_spline":
            if self.full_size != flat_spline_decision_count(config.spline_intervals):
                raise ValueError("flat-spline decision dimension differs from configuration")
            if config.objective_kind != "minimum_max_height_drop":
                fixed[self.full_size - 1] = 0.0
            if config.fixed_transition_time_s is not None:
                fixed[self.full_size - 2] = float(config.fixed_transition_time_s) / 10.0
        self.fixed = fixed
        if config.parameterization != "flat_spline" and config.objective_kind in (
            "minimum_height_deviation_integral", "time_plus_weighted_height_integral",
        ):
            fixed[self.full_size - 1] = 0.0
        self.free_indices = np.asarray(
            [index for index in range(self.full_size) if index not in fixed], dtype=int,
        )
        self.drop_fixed_time_equality = bool(
            config.parameterization == "flat_spline" and config.fixed_transition_time_s is not None
        )

    def reduce(self, full: np.ndarray) -> np.ndarray:
        """Reduce."""
        values = np.asarray(full, dtype=float).reshape(-1)
        if values.size != self.full_size:
            raise ValueError("full decision has an incompatible dimension")
        return values[self.free_indices].copy()

    def expand(self, reduced: np.ndarray) -> np.ndarray:
        """Expand."""
        values = np.asarray(reduced, dtype=float).reshape(-1)
        if values.size != self.free_indices.size:
            raise ValueError("reduced decision has an incompatible dimension")
        full = np.empty(self.full_size, dtype=float)
        full[self.free_indices] = values
        for index, value in self.fixed.items():
            full[index] = value
        return full

    def canonicalize(self, full: np.ndarray) -> np.ndarray:
        """Canonicalize."""
        return self.expand(self.reduce(full))

    def bounds(self, full_bounds: list[tuple[float | None, float | None]]) -> list[tuple[float | None, float | None]]:
        """Bounds."""
        if len(full_bounds) != self.full_size:
            raise ValueError("full bounds have an incompatible dimension")
        return [full_bounds[index] for index in self.free_indices]


class ReducedNLP:
    """Apply the fixed-coordinate chain rule to one full transcription oracle."""

    def __init__(self, problem: DirectTranscription, coordinates: FixedCoordinateMap) -> None:
        """Init."""
        self.problem = problem
        self.coordinates = coordinates
        self.config = getattr(problem, "config", None)

    def objective(self, x: np.ndarray) -> float:
        """Objective."""
        return self.problem.objective(self.coordinates.expand(x))

    def objective_jacobian(self, x: np.ndarray) -> np.ndarray:
        """Objective jacobian."""
        gradient = self.problem.objective_jacobian(self.coordinates.expand(x))
        return np.asarray(gradient, dtype=float)[self.coordinates.free_indices]

    def equality(self, x: np.ndarray) -> np.ndarray:
        """Equality."""
        values = np.asarray(self.problem.equality(self.coordinates.expand(x)), dtype=float)
        return values[:-1] if self.coordinates.drop_fixed_time_equality else values

    def equality_jacobian(self, x: np.ndarray) -> np.ndarray:
        """Equality jacobian."""
        matrix = np.asarray(self.problem.equality_jacobian(self.coordinates.expand(x)), dtype=float)
        if self.coordinates.drop_fixed_time_equality:
            matrix = matrix[:-1]
        return matrix[:, self.coordinates.free_indices]

    def inequality(self, x: np.ndarray) -> np.ndarray:
        """Inequality."""
        return self.problem.inequality(self.coordinates.expand(x))

    def inequality_jacobian(self, x: np.ndarray) -> np.ndarray:
        """Inequality jacobian."""
        if self.config is not None and self.config.parameterization == "flat_spline":
            return np.asarray(self.problem.inequality_jacobian(
                self.coordinates.expand(x), active_columns=self.coordinates.free_indices,
            ), dtype=float)
        matrix = np.asarray(self.problem.inequality_jacobian(self.coordinates.expand(x)), dtype=float)
        return matrix[:, self.coordinates.free_indices]

    def bounds(self) -> list[tuple[float | None, float | None]]:
        """Bounds."""
        return self.coordinates.bounds(self.problem.bounds())


def direction_endpoints(direction: str) -> tuple[np.ndarray, np.ndarray]:
    """Direction endpoints."""
    if direction == "forward":
        return np.asarray([0.5, math.pi / 2.0]), np.asarray([20.0, 0.0])
    if direction == "backward":
        return np.asarray([20.0, 0.0]), np.asarray([0.5, math.pi / 2.0])
    raise ValueError(f"unknown direction {direction!r}")


def pack_decision(z: np.ndarray, ell: np.ndarray, tf_s: float, *, height_drop_m: float = 0.0) -> np.ndarray:
    """Pack."""
    return np.concatenate((
        np.asarray(z, dtype=float).reshape(-1) / np.tile(Z_SCALE, len(z)),
        np.asarray(ell, dtype=float).reshape(-1) / np.tile(ELL_SCALE, len(ell)),
        [float(tf_s) / 10.0, float(height_drop_m) / 10.0],
    ))


def unpack_decision(q: np.ndarray, mesh_points: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Unpack."""
    qv = np.asarray(q, dtype=float).reshape(-1)
    z_size = int(mesh_points) * len(Z_NAMES)
    ell_size = int(mesh_points) * len(ELL_NAMES)
    z = qv[:z_size].reshape(mesh_points, len(Z_NAMES)) * np.tile(Z_SCALE, mesh_points).reshape(mesh_points, -1)
    ell = qv[z_size:z_size + ell_size].reshape(mesh_points, len(ELL_NAMES)) * np.tile(ELL_SCALE, mesh_points).reshape(mesh_points, -1)
    tf_s = float(qv[z_size + ell_size] * 10.0)
    return z, ell, tf_s


def _same_time_constraint_values(physics: PhysicsAdapter, y: np.ndarray, acceleration: np.ndarray, anchor: Any = None) -> np.ndarray:
    """Same time constraint values."""
    query = constant_on_branch(physics, y, acceleration, anchor)
    return physics.constraint_inequalities(query)


class DirectTranscription:
    def __init__(
        self,
        physics: PhysicsAdapter,
        demand: DemandTemplate,
        config: OCPConfig,
        extra_points: Iterable[np.ndarray] = (),
        extra_witnesses: Iterable[tuple[float, np.ndarray]] = (),
        extra_path_times: Iterable[float] = (),
        telemetry: OCPTelemetry | None = None,
        exchange_round: int = 0,
        objective_stage: str = "primary",
        primary_best: float | None = None,
    ):
        """Init."""
        self.physics = physics
        self.demand = demand
        self.config = config
        self.telemetry = telemetry
        self.exchange_round = int(exchange_round)
        self.objective_stage = str(objective_stage)
        self.primary_best = None if primary_best is None else float(primary_best)
        self.mesh_points = int(config.mesh_points)
        self.extra_points = [np.asarray(point, dtype=float).reshape(2) for point in extra_points]
        self.extra_witnesses = [
            (float(sigma), np.asarray(point, dtype=float).reshape(2))
            for sigma, point in extra_witnesses
        ]
        self.extra_path_times = sorted({float(sigma) for sigma in extra_path_times})
        if any(not math.isfinite(sigma) or sigma < 0.0 or sigma > 1.0 for sigma in self.extra_path_times):
            raise ValueError("path witness times must lie in [0, 1]")
        self.W = np.asarray(config.W, dtype=float).reshape(2, 2)
        if abs(float(np.linalg.det(self.W))) <= 1e-12:
            raise ValueError("W must be nonsingular")
        self.start_y, self.end_y = direction_endpoints(config.direction)
        self._cache_key: bytes | None = None
        self._cache: tuple[np.ndarray, np.ndarray, float, ReferencePath] | None = None
        self._physical_cache: tuple[bytes, ReferencePath] | None = None
        self._dense_physical_cache_key: bytes | None = None
        self._dense_physical_cache_value: np.ndarray | None = None
        self._dense_physical_cache_branch_signature: list[dict[str, str | None | bool]] | None = None
        self._dense_physical_cache_stats = {
            "hits": 0, "misses": 0, "evictions": 0, "skipped_oversize": 0,
        }
        self._node_nonfinite_constraint_count = 0
        self._node_invalid_query_count = 0
        self._dense_physical_last_invalid_query_count = 0
        self._dense_physical_last_nonfinite_constraint_count = 0
        self._dense_physical_last_nonfinite_point_count = 0
        self._dense_physical_last_query_status_counts: dict[str, int] = {}
        self._dense_physical_last_nonfinite_by_constraint: dict[str, int] = {}
        self._dense_physical_last_branch_signature: list[dict[str, str | None | bool]] = []
        self._witness_cache_key: bytes | None = None
        self._witness_cache_value: np.ndarray | None = None
        self._witness_cache_stats = {
            "hits": 0, "misses": 0, "evictions": 0, "skipped_oversize": 0,
        }
        self._last_inequality_jacobian_report: list[dict[str, Any]] = []
        self._inequality_jacobian_call_count = 0
        self._inequality_jacobian_wall_total_s = 0.0
        self._inequality_jacobian_exclusive_wall_total_s = 0.0
        self._last_inequality_jacobian_timing: dict[str, float] = {}
        self._last_inequality_family_summary: dict[str, dict[str, float | int]] = {}
        self._observed: OrderedDict[bytes, dict[str, float]] = OrderedDict()

    @staticmethod
    def _decision_key(q: np.ndarray) -> bytes:
        """Return a stable decision key for caching."""
        return hashlib.sha256(np.asarray(q, dtype="<f8").reshape(-1).tobytes()).digest()

    @property
    def _parameterization(self) -> str:
        """Return the active parameterization descriptor."""
        return str(getattr(self.config, "parameterization", "hermite_nodes"))

    def _component_measure(self, name: str):
        """Component measure."""
        return nullcontext() if self.telemetry is None else self.telemetry.measure(
            name, cache_stats_provider=self.cache_stats,
        )

    def dense_xi_cache_stats(self) -> dict[str, int]:
        """Dense xi cache stats."""
        stats = dict(self._dense_physical_cache_stats)
        value = self._dense_physical_cache_value
        return {
            **{name: int(count) for name, count in stats.items()},
            "entries": int(value is not None),
            "estimated_bytes": 0 if value is None else int(value.nbytes),
            "max_entries": 1,
            "max_bytes": int(DENSE_XI_CACHE_MAX_BYTES),
        }

    def cache_stats(self) -> dict[str, Any]:
        """Combine model-level and bounded transcription-cache counters."""

        stats: dict[str, Any] = physics_cache_stats(self.physics)
        stats.update({
            f"transcription_dense_xi_{name}": value
            for name, value in self.dense_xi_cache_stats().items()
        })
        stats.update({
            f"transcription_witness_{name}": value
            for name, value in self.witness_cache_stats().items()
        })
        stats.update({
            "transcription_node_nonfinite_constraint_count": int(self._node_nonfinite_constraint_count),
            "transcription_node_invalid_query_count": int(self._node_invalid_query_count),
            "transcription_dense_last_invalid_query_count": int(self._dense_physical_last_invalid_query_count),
            "transcription_dense_last_nonfinite_constraint_count": int(self._dense_physical_last_nonfinite_constraint_count),
            "transcription_dense_last_nonfinite_point_count": int(self._dense_physical_last_nonfinite_point_count),
            "transcription_dense_last_query_status_counts": dict(self._dense_physical_last_query_status_counts),
            "transcription_dense_last_nonfinite_by_constraint": dict(self._dense_physical_last_nonfinite_by_constraint),
        })
        return stats

    def dense_branch_signature(self) -> list[dict[str, str | None | bool]]:
        """Return branch/status identities from the latest dense Xi evaluation."""

        return [dict(row) for row in self._dense_physical_last_branch_signature]

    def witness_cache_stats(self) -> dict[str, int]:
        """Witness cache stats."""
        stats = dict(self._witness_cache_stats)
        value = self._witness_cache_value
        return {
            **{name: int(count) for name, count in stats.items()},
            "entries": int(value is not None),
            "estimated_bytes": 0 if value is None else int(value.nbytes),
            "max_entries": 1,
            "max_bytes": int(DENSE_XI_CACHE_MAX_BYTES),
        }

    def _dense_physical_cache_semantics(self) -> bytes:
        """Dense physical cache semantics."""
        physics_config = getattr(self.physics, "config", None)
        config_getter = getattr(physics_config, "to_dict", None)
        physics_config_value = config_getter() if callable(config_getter) else repr(physics_config)
        task_config_getter = getattr(self.config, "to_dict", None)
        task_config_value = task_config_getter() if callable(task_config_getter) else repr(self.config)
        constraint_getter = getattr(self.physics, "constraint_names", None)
        constraint_names = tuple(constraint_getter()) if callable(constraint_getter) else ()
        payload = repr((
            getattr(self.physics, "_model_signature", id(self.physics)),
            physics_config_value,
            repr(getattr(self.physics, "inverse_constraints", None)),
            constraint_names,
            task_config_value,
            "exact-binary64-query/no-branch-anchor-canonical-selection/dense-xi-v1",
        ))
        return hashlib.sha256(payload.encode("utf-8")).digest()

    def _dense_physical_key(
        self, trajectory_key: bytes | None, times_s: np.ndarray,
    ) -> bytes | None:
        """Dense physical key."""
        if trajectory_key is None:
            return None
        digest = hashlib.sha256()
        digest.update(self._dense_physical_cache_semantics())
        digest.update(trajectory_key)
        digest.update(np.asarray(times_s, dtype="<f8").reshape(-1).tobytes())
        return digest.digest()

    def _witness_key(self, trajectory_key: bytes | None) -> bytes | None:
        """Witness key."""
        if trajectory_key is None:
            return None
        metadata_getter = getattr(self.demand, "metadata", None)
        demand_metadata = metadata_getter() if callable(metadata_getter) else repr(self.demand)
        digest = hashlib.sha256()
        digest.update(self._dense_physical_cache_semantics())
        digest.update(trajectory_key)
        digest.update(repr(demand_metadata).encode("utf-8"))
        digest.update(repr(self.config.reserve_radius_profile).encode("utf-8"))
        digest.update(np.asarray(self.W, dtype="<f8").reshape(-1).tobytes())
        for points in (self.extra_points,):
            digest.update(len(points).to_bytes(8, "little", signed=False))
            for point in points:
                values = np.asarray(point, dtype="<f8").reshape(-1)
                digest.update(repr(values.shape).encode("ascii"))
                digest.update(values.tobytes())
        digest.update(len(self.extra_witnesses).to_bytes(8, "little", signed=False))
        for sigma, point in self.extra_witnesses:
            digest.update(np.asarray([sigma], dtype="<f8").tobytes())
            values = np.asarray(point, dtype="<f8").reshape(-1)
            digest.update(repr(values.shape).encode("ascii"))
            digest.update(values.tobytes())
        digest.update(b"same-time-physical-center-and-demand-witness-v1")
        return digest.digest()

    @staticmethod
    def _trajectory_key(q: np.ndarray) -> bytes:
        """Key only the variables that define the flat trajectory.

        The final decision coordinate is the height-drop epigraph. Changing
        it changes the objective/inequality value but leaves z, ell, and Tf
        unchanged, so it must not trigger another Hermite reference build.
        Exact bytes also keep finite-difference perturbations distinct.
        """

        values = np.asarray(q, dtype="<f8").reshape(-1)
        if values.size < 2:
            raise ValueError("OCP decision vector is too short for a trajectory key")
        return hashlib.sha256(values[:-1].tobytes()).digest()

    def metrics_at(self, q: np.ndarray) -> dict[str, float]:
        """Metrics at."""
        return dict(self._observed.get(self._decision_key(q), {}))

    def _remember(self, q: np.ndarray, name: str, value: Any) -> None:
        """Remember."""
        key = self._decision_key(q)
        metrics = self._observed.setdefault(key, {})
        if name == "objective":
            metrics[name] = float(value) / self.config.primary_solver_factor if self.objective_stage == "primary" else float(value)
            metrics["solver_objective"] = float(value)
        elif name == "equality":
            values = np.asarray(value, dtype=float)
            metrics["equality_max_abs"] = float(np.max(np.abs(values))) if values.size else 0.0
        elif name == "inequality":
            values = np.asarray(value, dtype=float)
            metrics["inequality_max_violation"] = max(0.0, -float(np.min(values))) if values.size else 0.0
            for family, summary in self._last_inequality_family_summary.items():
                metrics[f"violation_{family}"] = float(summary["max_violation"])
        self._observed.move_to_end(key)
        while len(self._observed) > 8:
            self._observed.popitem(last=False)

    def unpack(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        """Unpack."""
        if self._parameterization == "flat_spline":
            path = self._flat_trajectory(q)
            z, ell = self._flat_node_arrays(path)
            return z, ell, path.duration_s
        return unpack_decision(q, self.mesh_points)

    def _flat_trajectory(self, q: np.ndarray) -> FlatSplineTrajectory:
        """Flat trajectory."""
        path = FlatSplineTrajectory(
            np.asarray(q, dtype=float).reshape(-1),
            self.config.direction,
            float(self.physics.params.g),
            (0.0, float(self.config.initial_height_m)),
        )
        if path.interval_count != int(self.config.spline_intervals):
            raise ValueError("flat-spline decision basis does not match the OCP config")
        return path

    def _flat_node_arrays(self, path: FlatSplineTrajectory) -> tuple[np.ndarray, np.ndarray]:
        """Flat node arrays."""
        times = np.linspace(0.0, path.duration_s, self.mesh_points)
        samples = path.samples_at_times(times)
        z = np.asarray([[sample[name] for name in Z_NAMES] for sample in samples], dtype=float)
        ell = np.asarray([[sample[name] for name in ELL_NAMES] for sample in samples], dtype=float)
        return z, ell

    def reference_from_q(
        self,
        q: np.ndarray,
        *,
        planner_status: str,
        evaluate_inverse: bool,
        continue_branch: bool = True,
        metadata: Mapping[str, Any] | None = None,
    ) -> ReferencePath:
        """Build the authoritative continuous reference for a decision vector."""

        path = self._flat_trajectory(q) if self._parameterization == "flat_spline" else None
        if path is None:
            z, ell, tf_s = unpack_decision(q, self.mesh_points)
        else:
            z, ell = self._flat_node_arrays(path)
            tf_s = path.duration_s
        details = {
            "ocp_mode": display_mode_label(self.config.mode),
            "tf_s": tf_s,
            "parameterization": self._parameterization,
            **dict(metadata or {}),
        }
        return build_reference_path(
            np.linspace(0.0, tf_s, self.mesh_points), z, ell, self.physics,
            direction=self.config.direction,
            planner_status=planner_status,
            metadata=details,
            evaluate_inverse=evaluate_inverse,
            continue_branch=continue_branch,
            continuous_flat_path=path,
        )

    def candidate(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, ReferencePath]:
        """Candidate."""
        key = self._trajectory_key(q)
        if self._cache_key == key and self._cache is not None:
            return self._cache
        if self._parameterization == "flat_spline":
            reference = self.reference_from_q(
                q,
                planner_status="direct_transcription_candidate",
                evaluate_inverse=False,
            )
            z, ell, tf_s = reference.z, reference.ell, reference.Tf_s
        else:
            z, ell, tf_s = self.unpack(q)
            reference = build_reference_path(
                np.linspace(0.0, tf_s, self.mesh_points), z, ell, self.physics,
                direction=self.config.direction,
                planner_status="direct_transcription_candidate",
                metadata={"ocp_mode": display_mode_label(self.config.mode), "tf_s": tf_s, "parameterization": self._parameterization},
                evaluate_inverse=False,
            )
        self._cache_key = key
        self._cache = (z, ell, tf_s, reference)
        return self._cache

    def physical_candidate(self, q: np.ndarray) -> ReferencePath:
        """Physical candidate."""
        key = self._trajectory_key(q)
        if self._physical_cache is not None and self._physical_cache[0] == key:
            return self._physical_cache[1]
        if self._parameterization == "flat_spline":
            reference = self.reference_from_q(
                q,
                planner_status="direct_transcription_physical_candidate",
                evaluate_inverse=True,
                continue_branch=True,
            )
        else:
            z, ell, tf_s = self.unpack(q)
            reference = build_reference_path(
                np.linspace(0.0, tf_s, self.mesh_points), z, ell, self.physics,
                direction=self.config.direction,
                planner_status="direct_transcription_physical_candidate",
                metadata={"ocp_mode": display_mode_label(self.config.mode), "tf_s": tf_s, "parameterization": self._parameterization},
                evaluate_inverse=True,
                continue_branch=True,
            )
        if self.extra_path_times:
            times = np.unique(np.r_[reference.times_s,
                float(reference.times_s[0]) + reference.Tf_s * np.asarray(self.extra_path_times)])
            samples = reference.samples_at_times(times, include_inverse=False)
            states = np.asarray([[sample[name] for name in Z_NAMES] for sample in samples])
            jets = np.asarray([[sample[name] for name in ELL_NAMES] for sample in samples])
            # Path contacts must enforce the same complete command/rate terms
            # as original nodes, in addition to the dense inverse constraints.
            reference = build_reference_path(times, states, jets, self.physics,
                direction=self.config.direction, planner_status="physical_candidate_with_path_witnesses",
                metadata={**reference.metadata, "path_witness_phases": list(self.extra_path_times)},
                evaluate_inverse=True, continue_branch=True,
                continuous_flat_path=reference.continuous_flat_path)
        self._physical_cache = (key, reference)
        return reference

    def objective(self, q: np.ndarray) -> float:
        """Objective."""
        context = nullcontext() if self.telemetry is None else self.telemetry.measure(
            "objective", cache_stats_provider=self.cache_stats,
        )
        with context:
            value = self._objective_impl(q)
        self._remember(q, "objective", value)
        return value

    def objective_jacobian(self, q: np.ndarray) -> np.ndarray:
        """Analytic primary-objective gradient for compact spline coordinates."""

        qv = np.asarray(q, dtype=float).reshape(-1)
        if self._parameterization != "flat_spline":
            raise ValueError("analytic objective gradient is only defined for flat_spline")
        if self.objective_stage == "primary":
            gradient = np.zeros(qv.size, dtype=float)
            if self.config.objective_kind == "shortest_time":
                gradient[-2] = 10.0
            elif self.config.objective_kind == "minimum_max_height_drop":
                gradient[-1] = 10.0
            elif self.config.objective_kind == "minimum_height_deviation_integral":
                _value, gradient, _report = spline_height_integral(
                    self._flat_trajectory(qv), order=self.config.height_integral_order,
                )
                gradient *= self.config.primary_solver_factor
            elif self.config.objective_kind == "time_plus_weighted_height_integral":
                _value, gradient, _report = spline_height_integral(
                    self._flat_trajectory(qv), order=self.config.height_integral_order,
                )
                gradient *= float(self.config.time_height_weight)
                gradient[-2] += 10.0
            else:
                raise ValueError(f"unsupported objective {self.config.objective_kind}")
            return gradient
        # The secondary objective is a legacy nodal penalty. Keep it explicit
        # and numerically differentiated until an integral secondary objective
        # is defined for the spline formulation.
        gradient = np.zeros(qv.size, dtype=float)
        for column in range(qv.size):
            step = 1e-6 * max(1.0, abs(float(qv[column])))
            plus = qv.copy()
            minus = qv.copy()
            plus[column] += step
            minus[column] -= step
            gradient[column] = (self._objective_impl(plus) - self._objective_impl(minus)) / (2.0 * step)
        return gradient

    def primary_objective_value(self, q: np.ndarray) -> float:
        """Primary objective value."""
        z, ell, tf_s, _ = self.candidate(q)
        if not np.all(np.isfinite(z)) or not np.all(np.isfinite(ell)) or not math.isfinite(tf_s):
            return 1e9
        if self.config.objective_kind == "minimum_max_height_drop":
            return float(max(0.0, float(np.asarray(q, dtype=float).reshape(-1)[-1])) * 10.0)
        if self.config.objective_kind == "minimum_height_deviation_integral":
            if self._parameterization == "flat_spline":
                return spline_height_integral(self._flat_trajectory(q), order=self.config.height_integral_order)[0]
            return float(reference_height_integral(self.candidate(q)[3], order=self.config.height_integral_order)["J_h_m2s"])
        if self.config.objective_kind == "shortest_time":
            return float(tf_s)
        if self.config.objective_kind == "time_plus_weighted_height_integral":
            if self._parameterization == "flat_spline":
                jh = spline_height_integral(self._flat_trajectory(q), order=self.config.height_integral_order)[0]
            else:
                jh = float(reference_height_integral(self.candidate(q)[3], order=self.config.height_integral_order)["J_h_m2s"])
            return float(tf_s) + float(self.config.time_height_weight) * float(jh)
        raise ValueError(f"unsupported objective {self.config.objective_kind}")

    def _objective_impl(self, q: np.ndarray) -> float:
        """Objective impl."""
        z, ell, _tf_s, _ = self.candidate(q)
        if not np.all(np.isfinite(z)) or not np.all(np.isfinite(ell)):
            return 1e9
        if self.objective_stage == "primary":
            return self.primary_objective_value(q) * self.config.primary_solver_factor
        if self.objective_stage != "secondary":
            raise ValueError(f"unknown objective stage {self.objective_stage!r}")
        if self.config.secondary_objective_kind == "minimum_jerk":
            return float(np.mean(z[:, 6:8] ** 2))
        if self.config.secondary_objective_kind == "minimum_snap":
            return float(np.mean((ell / ELL_SCALE) ** 2))
        raise ValueError("secondary objective stage requested without a configured secondary objective")

    def equality(self, q: np.ndarray) -> np.ndarray:
        """Equality."""
        context = nullcontext() if self.telemetry is None else self.telemetry.measure(
            "equality", cache_stats_provider=self.cache_stats,
        )
        with context:
            value = self._equality_impl(q)
        self._remember(q, "equality", value)
        return value

    def _equality_impl(self, q: np.ndarray) -> np.ndarray:
        """Equality impl."""
        z, ell, tf_s, reference = self.candidate(q)
        if self._parameterization == "flat_spline":
            target = self.config.terminal_height_target_m if self.config.terminal_height_target_m is not None else self.config.initial_height_m
            terminal_height = [(float(z[-1, 1]) - float(target)) / 100.0] if self.config.enforce_terminal_height else []
            fixed_time = [] if self.config.fixed_transition_time_s is None else [
                tf_s - float(self.config.fixed_transition_time_s)
            ]
            return np.asarray([*terminal_height, *fixed_time], dtype=float)
        # The continuous extension is a degree-nine endpoint-jet polynomial
        # in V and gamma.  Position is therefore constrained by its actual
        # quadrature integral, not by a second, inconsistent linear
        # interpolation/trapezoid model.  The remaining flat derivatives are
        # reconstructed from that polynomial and need no duplicated discrete
        # dynamics equation.
        position_defect = z[1:, 0:2] - z[:-1, 0:2] - np.diff(reference._position_offsets, axis=0)
        dynamic = position_defect / np.asarray([100.0, 100.0])
        start_position = np.asarray([z[0, 0], z[0, 1] - float(self.config.initial_height_m)])
        start = np.concatenate((start_position, z[0, 2:4] - self.start_y, z[0, 4:10], ell[0]))
        end = np.concatenate((np.asarray([z[-1, 1] - float(self.config.initial_height_m)]), z[-1, 2:4] - self.end_y, z[-1, 4:10], ell[-1]))
        fixed_time = [] if self.config.fixed_transition_time_s is None else [tf_s - float(self.config.fixed_transition_time_s)]
        return np.concatenate((dynamic.reshape(-1), start, end, np.asarray(fixed_time, dtype=float)))

    def equality_jacobian(self, q: np.ndarray) -> np.ndarray:
        """Analytic equality Jacobian for the endpoint-height spline gate."""

        if self._parameterization != "flat_spline":
            raise ValueError("analytic equality gradient is only defined for flat_spline")
        path = self._flat_trajectory(q)
        rows = []
        if self.config.enforce_terminal_height:
            _values, sample_jacobian = path.sample_jacobian(1.0)
            rows.append(sample_jacobian["h_m"] / 100.0)
        if self.config.fixed_transition_time_s is not None:
            time_row = np.zeros(path.decision.size, dtype=float)
            time_row[-2] = 10.0
            rows.append(time_row)
        return np.vstack(rows) if rows else np.zeros((0, path.decision.size), dtype=float)

    def _physical_node_inequality(self, reference: ReferencePath) -> np.ndarray:
        """Physical node inequality."""
        values: list[float] = []
        extra_names = (
            "elevator_rate_abs_degps", "thrust_command_lower_N", "thrust_command_upper_N",
            "elevator_command_lower_deg", "elevator_command_upper_deg",
        )
        for point in reference.points:
            core_values = np.asarray(self.physics.constraint_inequalities(point.query), dtype=float).reshape(-1)
            core_nonfinite = ~np.isfinite(core_values)
            self._node_nonfinite_constraint_count += int(np.count_nonzero(core_nonfinite))
            if np.any(core_nonfinite):
                core_values[core_nonfinite] = -1.0e6
            values.extend(float(value) for value in core_values)
            if point.query.result is None or not point.query.model_valid:
                self._node_invalid_query_count += 1
                values.extend([-1.0] * len(extra_names))
            else:
                # Reconstructed command/rate terms complete Xi; an absent
                # term is an evidence gap, not a silently passing constraint.
                extra_values = np.asarray([
                    -float(point.constraints.get(name, 1.0)) for name in extra_names
                ], dtype=float)
                extra_nonfinite = ~np.isfinite(extra_values)
                self._node_nonfinite_constraint_count += int(np.count_nonzero(extra_nonfinite))
                if np.any(extra_nonfinite):
                    extra_values[extra_nonfinite] = -1.0e6
                values.extend(float(value) for value in extra_values)
        return np.asarray(values if values else [0.0], dtype=float)

    def _physical_dense_inequality(
        self,
        reference: ReferencePath,
        *,
        trajectory_key: bytes | None = None,
    ) -> np.ndarray:
        """Enforce complete inverse constraints on the same dense audit grid."""

        count = int(self.config.dense_physical_grid_count)
        if count <= 0:
            count = max(17, 4 * len(reference.times_s) + 1)
        times = np.unique(np.r_[
            np.linspace(float(reference.times_s[0]), float(reference.times_s[-1]), max(count, 2)),
            float(reference.times_s[0]) + (float(reference.times_s[-1]) - float(reference.times_s[0])) * np.asarray(getattr(self, "extra_path_times", ()), dtype=float),
        ])
        cache_key = self._dense_physical_key(trajectory_key, times)
        if (
            cache_key is not None
            and cache_key == self._dense_physical_cache_key
            and self._dense_physical_cache_value is not None
        ):
            self._dense_physical_cache_stats["hits"] += 1
            self._dense_physical_last_branch_signature = [
                dict(row) for row in (self._dense_physical_cache_branch_signature or [])
            ]
            return self._dense_physical_cache_value.copy()
        self._dense_physical_cache_stats["misses"] += 1
        values: list[float] = []
        invalid_query_count = 0
        nonfinite_constraint_count = 0
        nonfinite_point_count = 0
        query_status_counts: dict[str, int] = {}
        nonfinite_by_constraint: dict[str, int] = {}
        branch_signature: list[dict[str, str | None | bool]] = []
        with self._component_measure("inequality_dense_reference_sampling"):
            samples = reference.samples_at_times(times, include_inverse=False)
        with self._component_measure("inequality_dense_complete_Xi"):
            anchor = None
            for sample in samples:
                branch_options = {} if anchor is None else {"branch_anchor": anchor}
                query = self.physics.reference(
                    sample["V_mps"], sample["gamma_rad"],
                    np.asarray([sample["nx"], sample["nz"]]),
                    np.asarray([sample["jx"], sample["jz"]]),
                    np.asarray([sample["kx"], sample["kz"]]),
                    np.asarray([sample["ellx"], sample["ellz"]]),
                    **branch_options,
                )
                anchor = query_anchor(query, anchor)
                query_status = str(query.status)
                query_status_counts[query_status] = query_status_counts.get(query_status, 0) + 1
                if query.result is None or not query.model_valid:
                    branch_signature.append({"status": query_status, "branch_id": None, "valid": False})
                    invalid_query_count += 1
                    values.extend([-1.0e6] * len(self.physics.constraint_names()))
                    continue
                constraints = self.physics.constraint_values(query)
                branch_signature.append({
                    "status": query_status,
                    "branch_id": str(getattr(query.result, "branch_id", "unknown")),
                    "valid": bool(
                        query_status in {"ok", "constraint_violation"}
                        and np.all(np.isfinite(np.asarray(list(constraints.values()), dtype=float)))
                    ),
                })
                point_nonfinite = False
                for name in self.physics.constraint_names():
                    item = float(constraints.get(name, math.inf))
                    if not math.isfinite(item):
                        nonfinite_constraint_count += 1
                        point_nonfinite = True
                        key = str(name)
                        nonfinite_by_constraint[key] = nonfinite_by_constraint.get(key, 0) + 1
                    values.append(-item if math.isfinite(item) else -1.0e6)
                nonfinite_point_count += int(point_nonfinite)
        self._dense_physical_last_invalid_query_count = invalid_query_count
        self._dense_physical_last_nonfinite_constraint_count = nonfinite_constraint_count
        self._dense_physical_last_nonfinite_point_count = nonfinite_point_count
        self._dense_physical_last_query_status_counts = query_status_counts
        self._dense_physical_last_nonfinite_by_constraint = nonfinite_by_constraint
        self._dense_physical_last_branch_signature = branch_signature
        result = np.asarray(values if values else [0.0], dtype=float)
        if cache_key is not None:
            if result.nbytes <= DENSE_XI_CACHE_MAX_BYTES:
                if self._dense_physical_cache_value is not None and cache_key != self._dense_physical_cache_key:
                    self._dense_physical_cache_stats["evictions"] += 1
                self._dense_physical_cache_key = cache_key
                self._dense_physical_cache_value = result.copy()
                self._dense_physical_cache_branch_signature = [dict(row) for row in branch_signature]
            else:
                self._dense_physical_cache_stats["skipped_oversize"] += 1
                if self._dense_physical_cache_value is not None:
                    self._dense_physical_cache_stats["evictions"] += 1
                self._dense_physical_cache_key = None
                self._dense_physical_cache_value = None
                self._dense_physical_cache_branch_signature = None
        return result

    def _witness_inequality(
        self,
        z: np.ndarray,
        reference: ReferencePath,
        *,
        trajectory_key: bytes | None = None,
    ) -> np.ndarray:
        """Witness inequality."""
        cache_key = self._witness_key(trajectory_key)
        if (
            cache_key is not None
            and cache_key == self._witness_cache_key
            and self._witness_cache_value is not None
        ):
            self._witness_cache_stats["hits"] += 1
            return self._witness_cache_value.copy()
        self._witness_cache_stats["misses"] += 1
        points = [
            (point, is_boundary)
            for point, is_boundary, _ in reserve_mode_witness_points(
                self.config.mode,
                self.demand,
                self.W,
                boundary_count=self.config.exchange_boundary_count,
                include_interior=self.config.include_interior_witnesses,
                extra_points=self.extra_points,
            )
        ]
        values: list[float] = []
        anchor = None
        center_anchors = []
        for sigma, state in zip(np.linspace(0.0, 1.0, len(z)), z):
            y = np.asarray(state[2:4], dtype=float)
            center = np.asarray(state[4:6], dtype=float)
            radius_scale = physical_demand_scale(self.demand, self.config.demand_mu, self.config.reserve_radius_profile, float(sigma))
            if points:
                anchor = query_anchor(constant_on_branch(self.physics, y, center, anchor), anchor)
            center_anchors.append((float(sigma), anchor))
            for point, _ in points:
                values.extend(_same_time_constraint_values(self.physics, y, center + radius_scale * point, anchor))
        # Exchange cuts carry both the demand point and the continuous time
        # at which it was found.  The reference is evaluated at that same
        # sigma; the witness is never silently attached to a neighbor node.
        witness_times = [
            float(reference.times_s[0] + sigma * reference.Tf_s)
            for sigma, _point in self.extra_witnesses
        ]
        witness_samples = reference.samples_at_times(witness_times, include_inverse=False)
        for (sigma, point), sample in zip(self.extra_witnesses, witness_samples):
            y = np.asarray([sample["V_mps"], sample["gamma_rad"]], dtype=float)
            center = np.asarray([sample["nx"], sample["nz"]], dtype=float)
            radius_scale = physical_demand_scale(self.demand, self.config.demand_mu, self.config.reserve_radius_profile, sigma)
            local_anchor = min(center_anchors, key=lambda entry: abs(entry[0] - sigma))[1] if center_anchors else None
            values.extend(_same_time_constraint_values(self.physics, y, center + radius_scale * point, local_anchor))
        result = np.asarray(values if values else [0.0], dtype=float)
        if cache_key is not None:
            if result.nbytes <= DENSE_XI_CACHE_MAX_BYTES:
                if self._witness_cache_value is not None and cache_key != self._witness_cache_key:
                    self._witness_cache_stats["evictions"] += 1
                self._witness_cache_key = cache_key
                self._witness_cache_value = result.copy()
            else:
                self._witness_cache_stats["skipped_oversize"] += 1
                if self._witness_cache_value is not None:
                    self._witness_cache_stats["evictions"] += 1
                self._witness_cache_key = None
                self._witness_cache_value = None
        return result

    def inequality(self, q: np.ndarray) -> np.ndarray:
        """Inequality."""
        context = nullcontext() if self.telemetry is None else self.telemetry.measure(
            "inequality", cache_stats_provider=self.cache_stats,
        )
        with context:
            value = self._inequality_impl(q)
        self._remember(q, "inequality", value)
        return value

    def _inequality_impl(self, q: np.ndarray) -> np.ndarray:
        """Inequality impl."""
        if self._parameterization == "flat_spline" and getattr(getattr(self.physics, "config", None), "implicit_kernel_enabled", False):
            from dr_tailsitter.ocp.derivatives import flat_constraints
            key = self._decision_key(q)
            if getattr(self, "_chain_cache_key", None) != key:
                self._chain_cache_value, self._chain_cache_jac = flat_constraints(
                    self, q, compute_jacobian=False,
                )
                self._chain_cache_key = key
            return self._chain_cache_value.copy()
        z, _, tf_s, reference = self.candidate(q)
        trajectory_key = self._trajectory_key(q)
        physical_reference = self.physical_candidate(q)
        with self._component_measure("inequality_node_complete_Xi"):
            node_physical = self._physical_node_inequality(physical_reference)
        with self._component_measure("inequality_dense_Xi"):
            dense_physical = self._physical_dense_inequality(
                reference, trajectory_key=trajectory_key,
            )
        with self._component_measure("inequality_witness_Xi0"):
            witness = self._witness_inequality(z, reference, trajectory_key=trajectory_key)
        families: list[tuple[str, np.ndarray]] = [
            ("node_complete_Xi", node_physical),
            ("dense_complete_Xi", dense_physical),
        ]
        # zero_reserve has no reserve demand: its witness callback otherwise contributes
        # one identically zero inequality and a zero active Jacobian row.
        if display_mode_label(self.config.mode) != "zero_reserve" or getattr(self, "extra_witnesses", ()):
            families.append(("reserve_witness", witness))
        if self._parameterization == "flat_spline":
            families.insert(0, ("spline_coefficients", self._flat_trajectory(q).optimization_coefficient_inequalities()))
        # Duration is already imposed by bounds() on the same time coordinate.
        families.append(("horizontal_progress", np.asarray([z[-1, 0] - float(self.config.terminal_px_min_m)], dtype=float)))
        # The spline coefficient lower bound guarantees V >= 0.5 m/s over the
        # entire path by the B-spline convex-hull property.  Preserve a node
        # speed row if a different model requests a stricter minimum.
        if self._parameterization != "flat_spline" or float(self.physics.params.minimum_speed_mps) > 0.5:
            families.append(("minimum_speed", np.asarray(z[:, 2] - float(self.physics.params.minimum_speed_mps), dtype=float)))
        audit_times = np.unique(np.r_[
            np.linspace(float(reference.times_s[0]), float(reference.times_s[-1]), max(33, 4 * self.mesh_points + 1)),
            float(reference.times_s[0]) + (float(reference.times_s[-1]) - float(reference.times_s[0])) * np.asarray(getattr(self, "extra_path_times", ()), dtype=float),
        ])
        audit_samples = reference.samples_at_times(audit_times, include_inverse=False)
        audit_heights = np.asarray([sample["h_m"] for sample in audit_samples], dtype=float)
        if self.config.minimum_height_limit_m is not None:
            families.append(("height_lower", audit_heights - self.config.minimum_height_limit_m))
        if self.config.maximum_height_limit_m is not None:
            families.append(("height_upper", self.config.maximum_height_limit_m - audit_heights))
        if self.config.objective_kind == "minimum_max_height_drop":
            drop_epigraph_m = max(0.0, float(np.asarray(q, dtype=float).reshape(-1)[-1])) * 10.0
            families.append(("height_drop_epigraph", drop_epigraph_m - (float(self.config.initial_height_m) - audit_heights)))
        if self.objective_stage == "secondary":
            if self.primary_best is None:
                raise ValueError("secondary objective requires a primary optimum")
            tolerance = self.config.primary_tolerance
            if tolerance is None:
                raise ValueError("secondary objective requires an explicit primary tolerance")
            families.append(("secondary_primary_limit", np.asarray([
                float(self.primary_best + float(tolerance)) - self.primary_objective_value(q)
            ], dtype=float)))
        self._last_inequality_family_summary = {
            name: {
                "row_count": int(np.asarray(values).size),
                "minimum_margin": float(np.min(values)),
                "max_violation": max(0.0, -float(np.min(values))),
            }
            for name, values in families
        }
        with self._component_measure("inequality_vector_assembly"):
            return np.concatenate([values for _name, values in families])

    def constraint_family_ledger(self, q: np.ndarray) -> dict[str, dict[str, float | int]]:
        """Return row counts and worst signed margins for this exact decision."""

        self.inequality(q)
        return {name: dict(summary) for name, summary in self._last_inequality_family_summary.items()}

    def inequality_jacobian(
        self, q: np.ndarray, *, active_columns: Iterable[int] | None = None,
    ) -> np.ndarray:
        """Controlled finite differences for spline physical Xi.

        A central stencil is used when both perturbations satisfy scalar bounds
        and flat-output coefficient limits. At an active boundary, the
        feasible one-sided stencil is retained. Endpoint/objective gradients
        are analytic; inverse physical constraints remain finite-differenced
        until their branch-stable implicit derivatives are independently
        validated.
        """

        if self._parameterization == "flat_spline" and getattr(getattr(self.physics, "config", None), "implicit_kernel_enabled", False):
            started = __import__("time").perf_counter()
            self.inequality(q)
            columns = list(range(len(q))) if active_columns is None else list(active_columns)
            self._inequality_jacobian_call_count += 1
            self._last_inequality_jacobian_report = [{"column": int(c), "stencil": "implicit_AD_chain"} for c in columns]
            if getattr(self, "_chain_cache_jac", None) is None:
                from dr_tailsitter.ocp.derivatives import flat_constraints_jacobian

                self._chain_cache_jac = flat_constraints_jacobian(self, q)
            self._inequality_jacobian_wall_total_s += __import__("time").perf_counter() - started
            return self._chain_cache_jac[:, columns].copy()
        if self._parameterization != "flat_spline":
            raise ValueError("controlled inequality differences are only defined for flat_spline")
        values = np.asarray(q, dtype=float).reshape(-1)
        if values.size != flat_spline_decision_count(self.config.spline_intervals) or not np.all(np.isfinite(values)):
            raise ValueError("flat-spline inequality Jacobian received an invalid decision vector")
        timer = __import__("time").perf_counter
        jacobian_started = timer()
        callback_wall = 0.0

        def evaluate(vector: np.ndarray) -> np.ndarray:
            """Evaluate the function value at a candidate vector."""
            nonlocal callback_wall
            callback_started = timer()
            result = np.asarray(self.inequality(vector), dtype=float).reshape(-1)
            callback_wall += max(0.0, timer() - callback_started)
            return result

        base = evaluate(values)
        if not np.all(np.isfinite(base)):
            raise ValueError("base inequality vector contains non-finite values")
        columns = list(range(values.size)) if active_columns is None else [int(index) for index in active_columns]
        if len(set(columns)) != len(columns) or any(index < 0 or index >= values.size for index in columns):
            raise ValueError("inequality Jacobian columns must be distinct valid decision indices")
        matrix = np.empty((base.size, len(columns)), dtype=float)
        bound_specs = self.bounds()
        report: list[dict[str, Any]] = []

        def control_feasible(candidate: np.ndarray) -> tuple[bool, float]:
            """Return whether a candidate satisfies control feasibility."""
            margins = self._flat_trajectory(candidate).coefficient_inequalities()
            return bool(np.all(np.isfinite(margins)) and np.min(margins) >= -1e-9), float(np.min(margins))

        for output_column, column in enumerate(columns):
            step = 1e-6 * max(1.0, abs(float(values[column])))
            lower, upper = bound_specs[column]
            if lower is not None and upper is not None and float(lower) == float(upper):
                # This coordinate is eliminated by the solver bounds.  It has
                # no feasible perturbation and its reduced-space derivative
                # is zero (the shortest-time drop epigraph is one example).
                matrix[:, output_column] = 0.0
                report.append({
                    "column": int(column), "step": 0.0, "stencil": "fixed", "side": "none",
                    "coefficient_feasible": True, "minimum_control_margin": float(np.min(
                        self._flat_trajectory(values).coefficient_inequalities()
                    )),
                    "sign_crossings": 0,
                })
                continue
            sign_options = [1.0, -1.0]
            if upper is not None and values[column] + step > float(upper):
                sign_options = [-1.0, 1.0]
            if lower is not None and values[column] - step < float(lower):
                sign_options = [1.0, -1.0]
            choices: list[tuple[float, bool, float]] = []
            for sign in sign_options:
                candidate = values.copy()
                candidate[column] += sign * step
                if lower is not None and candidate[column] < float(lower) - 1e-14:
                    continue
                if upper is not None and candidate[column] > float(upper) + 1e-14:
                    continue
                feasible, minimum_margin = control_feasible(candidate)
                choices.append((sign, feasible, minimum_margin))
            if not choices:
                raise ValueError(f"no finite-difference side remains within scalar bounds for column {column}")
            forward = next((choice for choice in choices if choice[0] > 0 and choice[1]), None)
            backward = next((choice for choice in choices if choice[0] < 0 and choice[1]), None)
            perturbed_values: list[np.ndarray] = []
            if forward is not None and backward is not None:
                plus_candidate = values.copy()
                plus_candidate[column] += step
                minus_candidate = values.copy()
                minus_candidate[column] -= step
                plus = evaluate(plus_candidate)
                minus = evaluate(minus_candidate)
                if (
                    plus.shape != base.shape or minus.shape != base.shape
                    or not np.all(np.isfinite(plus)) or not np.all(np.isfinite(minus))
                ):
                    raise ValueError(f"perturbed inequality vector is invalid for column {column}")
                matrix[:, output_column] = (plus - minus) / (2.0 * step)
                stencil = "central"
                side = "central"
                coefficient_feasible = True
                minimum_margin = min(float(forward[2]), float(backward[2]))
                perturbed_values.extend((plus, minus))
            else:
                sign, coefficient_feasible, minimum_margin = next(
                    (choice for choice in choices if choice[1]), choices[0],
                )
                candidate = values.copy()
                candidate[column] += sign * step
                perturbed = evaluate(candidate)
                if perturbed.shape != base.shape or not np.all(np.isfinite(perturbed)):
                    raise ValueError(f"perturbed inequality vector is invalid for column {column}")
                matrix[:, output_column] = (perturbed - base) / (sign * step)
                stencil = "one_sided"
                side = "forward" if sign > 0 else "backward"
                perturbed_values.append(perturbed)
            report.append({
                "column": int(column), "step": float(step), "stencil": stencil, "side": side,
                "coefficient_feasible": bool(coefficient_feasible),
                "minimum_control_margin": float(minimum_margin),
                "sign_crossings": int(sum(
                    np.count_nonzero((base == 0.0) | (perturbed == 0.0) | (np.signbit(base) != np.signbit(perturbed)))
                    for perturbed in perturbed_values
                )),
            })
        if not np.all(np.isfinite(matrix)):
            raise ValueError("controlled inequality Jacobian contains non-finite values")
        self._last_inequality_jacobian_report = report
        wall_s = max(0.0, timer() - jacobian_started)
        exclusive_s = max(0.0, wall_s - callback_wall)
        self._last_inequality_jacobian_timing = {
            "wall_s": wall_s,
            "inequality_callback_wall_s": callback_wall,
            "exclusive_assembly_wall_s": exclusive_s,
        }
        self._inequality_jacobian_call_count = int(getattr(self, "_inequality_jacobian_call_count", 0)) + 1
        self._inequality_jacobian_wall_total_s = float(getattr(self, "_inequality_jacobian_wall_total_s", 0.0)) + wall_s
        self._inequality_jacobian_exclusive_wall_total_s = float(getattr(self, "_inequality_jacobian_exclusive_wall_total_s", 0.0)) + exclusive_s
        return matrix

    def bounds(self) -> list[tuple[float, float]]:
        """Bounds."""
        if self._parameterization == "flat_spline":
            drop_bound = (
                (0.0, 0.0) if self.config.objective_kind != "minimum_max_height_drop"
                else (0.0, max(0.0, float(self.config.initial_height_m - self.config.minimum_height_m)) / 10.0)
            )
            return (
                [(None, None)] * (flat_spline_decision_count(self.config.spline_intervals) - 2)
                + [
                    (float(self.config.tf_min_s) / 10.0, float(self.config.tf_max_s) / 10.0),
                    drop_bound,
                ]
            )
        per_z = [(-500.0, 500.0), (-500.0, 500.0), (0.025, 25.0), (-math.pi, math.pi), (-3.0, 3.0), (-3.0, 3.0), (-20.0, 20.0), (-20.0, 20.0), (-50.0, 50.0), (-50.0, 50.0)]
        per_ell = [(-100.0, 100.0), (-100.0, 100.0)]
        bounds = []
        for _ in range(self.mesh_points):
            bounds.extend((lo / scale, hi / scale) for (lo, hi), scale in zip(per_z, Z_SCALE))
        for _ in range(self.mesh_points):
            bounds.extend((lo / scale, hi / scale) for (lo, hi), scale in zip(per_ell, ELL_SCALE))
        bounds.append((float(self.config.tf_min_s) / 10.0, float(self.config.tf_max_s) / 10.0))
        bounds.append(
            (0.0, 0.0) if self.config.objective_kind != "minimum_max_height_drop"
            else (0.0, max(0.0, float(self.config.initial_height_m - self.config.minimum_height_m)) / 10.0)
        )
        return bounds


def initial_decision(physics: PhysicsAdapter, config: OCPConfig) -> np.ndarray:
    """Initial q."""
    if config.parameterization == "flat_spline":
        duration_s = float(config.fixed_transition_time_s if config.fixed_transition_time_s is not None else config.initial_time_s)
        if config.initialization_kind == "low_height":
            from dr_tailsitter.reference.flat_spline import low_height_seed
            q = low_height_seed(config.direction, duration_s, interval_count=config.spline_intervals,
                gravity_mps2=physics.params.g, initial_height_m=config.initial_height_m)
        else:
            q = flat_spline_seed_decision(
            config.direction,
            duration_s,
            initial_height_m=float(config.initial_height_m),
            gravity_mps2=float(physics.params.g),
            interval_count=int(config.spline_intervals),
            )
        if float(config.initial_guess_jitter) > 0.0:
            from dr_tailsitter.reference.flat_spline import restore_terminal_height

            rng = np.random.default_rng(int(config.restart_seed))
            baseline = q.copy()
            for attempt in range(8):
                candidate = baseline.copy()
                candidate[:-2] += (
                    float(config.initial_guess_jitter) * (0.5**attempt)
                    * rng.standard_normal(candidate.size - 2)
                )
                try:
                    candidate = restore_terminal_height(
                        candidate,
                        config.direction,
                        gravity_mps2=float(physics.params.g),
                        initial_position_m=(0.0, float(config.initial_height_m)),
                    )
                    path = FlatSplineTrajectory(
                        candidate, config.direction, float(physics.params.g),
                        (0.0, float(config.initial_height_m)),
                    )
                    if float(np.min(path.coefficient_inequalities())) >= -1e-9:
                        q = candidate
                        break
                except ValueError:
                    continue
        path = FlatSplineTrajectory(q, config.direction, float(physics.params.g), (0.0, float(config.initial_height_m)))
        height_samples = path.samples_at_times(np.linspace(0.0, duration_s, 257))
        initial_drop = max(0.0, float(config.initial_height_m) - min(float(sample["h_m"]) for sample in height_samples))
        q[-1] = initial_drop / 10.0 if config.objective_kind == "minimum_max_height_drop" else 0.0
        return q
    times, z, ell = initial_guess_path(
        physics, direction=config.direction, mesh_points=config.mesh_points,
        transition_time_s=float(config.fixed_transition_time_s if config.fixed_transition_time_s is not None else config.initial_time_s),
        h0_m=float(config.initial_height_m),
    )
    if float(config.initial_guess_jitter) > 0.0:
        rng = np.random.default_rng(int(config.restart_seed))
        z = z.copy()
        z[:, 4:10] += float(config.initial_guess_jitter) * rng.standard_normal(z[:, 4:10].shape)
    initial_drop = max(0.0, float(config.initial_height_m) - float(np.min(z[:, 1])))
    return pack_decision(z, ell, float(times[-1]), height_drop_m=initial_drop)


def physics_cache_stats(physics: PhysicsAdapter) -> dict[str, Any]:
    """Physics cache stats."""
    getter = getattr(physics, "cache_stats", None)
    return dict(getter()) if callable(getter) else {}
