# ============================================================================
# 中文注释： 同刻需求集分离与见证（半无限约束 exchange）。
# ============================================================================

"""Same-time demand-set separation for the paper-one OCP.

The separation oracle is deliberately independent of the optimizer.  It
reconstructs the requested maneuver at a time/state pair and asks the fixed
physical adapter about the entire demand witness set at that same time.  A
failed model query is reported as ``unknown`` rather than silently treated as
an infeasible physical boundary.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Iterable, Mapping

import numpy as np

from dr_tailsitter.capability.demand import DemandTemplate
from dr_tailsitter.aircraft.physics import PhysicsAdapter, PhysicsQuery
from dr_tailsitter.capability.maneuver import constant_on_branch, query_anchor
from dr_tailsitter.reference.path import ReferencePath
from dr_tailsitter.capability.reserve_profile import physical_demand_scale


@dataclass(frozen=True)
class SeparationWitness:
    """One demand point checked at one reference time."""

    time_s: float
    node_index: int
    demand_point: np.ndarray
    acceleration: np.ndarray
    status: str
    violation: float | None
    active_constraint: str | None
    query: PhysicsQuery
    boundary: bool = True
    scale: float = 1.0

    @property
    def unknown(self) -> bool:
        """Whether any required query is unresolved."""
        return bool(self.status not in {"ok", "constraint_violation"} or not self.query.model_valid)

    @property
    def violated(self) -> bool:
        """Whether any witness is violated."""
        return bool(self.violation is not None and math.isfinite(float(self.violation)) and float(self.violation) > 0.0)

    def to_dict(self) -> dict[str, Any]:
        """To dict."""
        return {
            "time_s": float(self.time_s),
            "node_index": int(self.node_index),
            "demand_point": self.demand_point.tolist(),
            "acceleration": self.acceleration.tolist(),
            "status": self.status,
            "violation": self.violation,
            "active_constraint": self.active_constraint,
            "boundary": bool(self.boundary),
            "scale": float(self.scale),
            "query": self.query.to_dict(),
        }


@dataclass
class SeparationResult:
    """Independent separation result used by exchange and audit code."""

    demand_template: dict[str, Any]
    W: np.ndarray
    mu: float
    witnesses: list[SeparationWitness] = field(default_factory=list)
    tolerance: float = 1e-7
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def unknown_count(self) -> int:
        """Number of unresolved model queries."""
        return int(sum(witness.unknown for witness in self.witnesses))

    @property
    def finite_violations(self) -> list[SeparationWitness]:
        """List of witnesses with finite violations."""
        return [witness for witness in self.witnesses if witness.violated]

    @property
    def max_violation(self) -> float | None:
        """Maximum constraint violation observed."""
        values = [float(witness.violation) for witness in self.witnesses if witness.violation is not None and math.isfinite(float(witness.violation))]
        return max(values) if values else None

    @property
    def worst(self) -> SeparationWitness | None:
        """Worst witness by violation magnitude."""
        candidates = [witness for witness in self.witnesses if witness.violation is not None and math.isfinite(float(witness.violation))]
        return max(candidates, key=lambda witness: float(witness.violation)) if candidates else None

    @property
    def passed(self) -> bool:
        """Whether the audit/separation passed."""
        return bool(self.unknown_count == 0 and all((witness.violation is not None and float(witness.violation) <= self.tolerance) for witness in self.witnesses))

    @property
    def status(self) -> str:
        """Overall status string of this object."""
        if self.unknown_count:
            return "unknown_model_query"
        if self.finite_violations:
            return "violated"
        return "passed"

    def to_dict(self) -> dict[str, Any]:
        """To dict."""
        worst = self.worst
        return {
            "schema_version": "dr-tailsitter-separation-v1",
            "demand_template": dict(self.demand_template),
            "W": self.W.tolist(),
            "mu": float(self.mu),
            "status": self.status,
            "passed": self.passed,
            "unknown_count": self.unknown_count,
            "max_violation": self.max_violation,
            "worst": None if worst is None else worst.to_dict(),
            "tolerance": float(self.tolerance),
            "metadata": dict(self.metadata),
            "witnesses": [witness.to_dict() for witness in self.witnesses],
        }


def _constraint_violation(query: PhysicsQuery, physics: PhysicsAdapter) -> tuple[float | None, str | None]:
    """Constraint violation (see module docstring for the mathematical definition)."""
    if query.result is None or not query.model_valid:
        return None, None
    constraints = physics.constraint_values(query)
    if not constraints:
        return 0.0, "none"
    label, value = max(constraints.items(), key=lambda item: float(item[1]))
    return float(value), str(label)


def demand_witness_points(
    demand: DemandTemplate,
    W: np.ndarray,
    *,
    boundary_count: int = 32,
    include_interior: bool = True,
    extra_points: Iterable[np.ndarray] = (),
) -> list[tuple[np.ndarray, bool, float]]:
    """Return origin, boundary and interior witnesses without favorable-root logic."""

    boundary = np.asarray(demand.boundary_points(np.asarray(W, dtype=float), count=boundary_count), dtype=float).reshape(-1, 2)
    candidates: list[tuple[np.ndarray, bool, float]] = [(np.zeros(2, dtype=float), False, 0.0)]
    for point in boundary:
        candidates.append((point.copy(), True, 1.0))
        if include_interior:
            candidates.append((0.5 * point, False, 0.5))
    for point in extra_points:
        candidates.append((np.asarray(point, dtype=float).reshape(2).copy(), False, math.nan))
    unique: list[tuple[np.ndarray, bool, float]] = []
    for point, is_boundary, scale in candidates:
        if not np.all(np.isfinite(point)):
            continue
        if any(np.linalg.norm(point - old[0]) <= 1e-12 for old in unique):
            continue
        unique.append((point, is_boundary, scale))
    return unique


def separate_reference(
    reference: ReferencePath,
    physics: PhysicsAdapter,
    demand: DemandTemplate,
    W: np.ndarray | None = None,
    *,
    mu: float = 1.0,
    dense_count: int = 25,
    boundary_count: int = 32,
    tolerance: float = 1e-7,
    extra_points: Iterable[np.ndarray] = (),
    time_refinement_rounds: int = 2,
    center_only: bool = False,
    times_s: Iterable[float] | None = None,
    radius_profile: Mapping[str, Any] | None = None,
) -> SeparationResult:
    """Check demand witnesses, or only their center, at the same reference time/state.

    A uniform grid is recursively refined with interval midpoints.  Returned
    witnesses retain ``time_s`` so exchange can impose a cut at the exact
    violating continuous reference time.
    """

    Wm = np.eye(2, dtype=float) if W is None else np.asarray(W, dtype=float).reshape(2, 2)
    if abs(float(np.linalg.det(Wm))) <= 1e-12:
        raise ValueError("W must be nonsingular")
    demand_points = (
        [(np.zeros(2, dtype=float), False, 0.0)]
        if center_only else demand_witness_points(
            demand, Wm, boundary_count=boundary_count, include_interior=True, extra_points=extra_points,
        )
    )
    sample_times = (
        np.linspace(float(reference.times_s[0]), float(reference.times_s[-1]), max(int(dense_count), 2))
        if times_s is None else np.unique(np.concatenate((
            [float(reference.times_s[0]), float(reference.times_s[-1])],
            np.asarray(tuple(times_s), dtype=float),
        )))
    )
    if not np.all(np.isfinite(sample_times)) or np.any(sample_times < float(reference.times_s[0])) or np.any(sample_times > float(reference.times_s[-1])):
        raise ValueError("separation times must be finite and inside the reference interval")
    initial_time_sample_count = int(sample_times.size)
    refined_intervals = 0

    def scale_at(time_s: float) -> float:
        """Return the reserve scale at a phase time."""
        sigma = (float(time_s) - float(reference.times_s[0])) / float(reference.Tf_s)
        return physical_demand_scale(demand, mu, radius_profile, sigma)

    def time_score(time_s: float) -> float:
        """Return the time-score value at a phase time."""
        sample = reference.at_time(float(time_s), include_inverse=False)
        y = np.asarray([sample["V_mps"], sample["gamma_rad"]], dtype=float)
        center = np.asarray([sample["nx"], sample["nz"]], dtype=float)
        scores: list[float] = []
        anchor = query_anchor(physics.constant(y, center))
        for point, _, _ in demand_points:
            query = constant_on_branch(physics, y, center + scale_at(time_s) * point, anchor)
            violation, _ = _constraint_violation(query, physics)
            if violation is None or not math.isfinite(float(violation)):
                return math.inf
            scores.append(float(violation))
        return max(scores, default=0.0)

    # Refine intervals carrying a violation/unknown witness first.  If the
    # current grid is feasible, retain a deterministic top-scoring subset so
    # the audit still probes between nodes without pretending that a uniform
    # grid is an adaptive separation oracle.
    for _ in range(max(0, int(time_refinement_rounds))):
        scores = np.asarray([time_score(float(time_s)) for time_s in sample_times], dtype=float)
        interval_scores = np.maximum(scores[:-1], scores[1:])
        selected = np.where((interval_scores >= float(tolerance)) | ~np.isfinite(interval_scores))[0]
        if selected.size == 0 and interval_scores.size:
            keep = max(1, int(math.ceil(interval_scores.size / 4.0)))
            selected = np.argsort(-interval_scores)[:keep]
        if selected.size == 0:
            break
        midpoints = 0.5 * (sample_times[selected] + sample_times[selected + 1])
        sample_times = np.unique(np.concatenate((sample_times, midpoints)))
        refined_intervals += int(selected.size)
    witnesses: list[SeparationWitness] = []
    anchor = None
    for node_index, time_s in enumerate(sample_times):
        sample = reference.at_time(float(time_s), include_inverse=False)
        y = np.asarray([sample["V_mps"], sample["gamma_rad"]], dtype=float)
        center = np.asarray([sample["nx"], sample["nz"]], dtype=float)
        anchor = query_anchor(constant_on_branch(physics, y, center, anchor), anchor)
        for point, is_boundary, scale in demand_points:
            acceleration = center + scale_at(time_s) * point
            query = constant_on_branch(physics, y, acceleration, anchor)
            violation, active = _constraint_violation(query, physics)
            status = query.status if violation is None else ("ok" if query.feasible else "constraint_violation")
            witnesses.append(
                SeparationWitness(
                    float(time_s), int(node_index), point.copy(), acceleration, status,
                    violation, active, query, bool(is_boundary), float(scale),
                )
            )
    return SeparationResult(
        demand_template=demand.metadata(), W=Wm, mu=float(mu), witnesses=witnesses,
        tolerance=float(tolerance), metadata={
            "dense_count": int(dense_count), "boundary_count": int(boundary_count),
            "initial_time_sample_count": initial_time_sample_count,
            "initial_time_grid": "uniform" if times_s is None else "provided_independent_audit_times",
            "same_time_witness": True, "interior_witnesses_included": not center_only,
            "center_only": bool(center_only),
            "time_refinement_rounds": int(max(0, int(time_refinement_rounds))),
            "adaptive_time_grid": True,
            "refined_interval_count": int(refined_intervals),
            "witness_time_units": "seconds in the reference clock",
            "radius_profile": None if radius_profile is None else dict(radius_profile),
            "radius_scaling": "legacy template*mu once" if radius_profile is None else "unit_template*r(s) once",
        },
    )
