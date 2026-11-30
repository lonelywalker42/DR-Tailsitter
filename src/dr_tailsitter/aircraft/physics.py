# ============================================================================
# 中文注释： 物理装配/查询适配器：PhysicsAdapter/PhysicsQuery，缓存与约束向量。
# ============================================================================

"""Paper-one physics adapter backed by the portable complete inverse core.

The paper-one algorithms deliberately keep their own interfaces, but the
physical map is supplied by ``core``.  That core evaluates all
regular alpha roots, implicit first/second/third derivatives, actuator-rate
constraints, and lifted command bounds.  This adapter adds the optional
paper-one q constraint and converts the core's radian actuator coordinate to
the degree-labelled execution interface used by the rollout code.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field, fields, is_dataclass, replace
import hashlib
import json
import math
from pathlib import Path
import sys
from threading import RLock
from typing import Any, Mapping

import numpy as np

from dr_tailsitter.aircraft.dynamics import execution_rhs as core_execution_rhs, planning_rhs
from dr_tailsitter.aircraft.inverse import InverseResult, reconstruct
from dr_tailsitter.aircraft.parameters import ActuatorConfig, InverseConstraints, ModelParameters, load_model_bundle
from dr_tailsitter.aircraft.inverse import RootCandidate, RootCoefficientKernel, alpha_roots


_CACHE_SELECTION_SEMANTICS = "all-roots-feasible-then-model-valid-min-abs-alpha-v1"
_AERO_ARRAY_FIELDS = ("cDfit", "cLfit", "cmfit", "czfit", "elevator_rad", "dcm")


def _retained_size(value: Any, seen: set[int] | None = None) -> int:
    """Approximate the retained Python/NumPy object graph for cache budgets."""

    visited = set() if seen is None else seen
    identity = id(value)
    if identity in visited:
        return 0
    visited.add(identity)
    size = sys.getsizeof(value)
    if isinstance(value, np.ndarray):
        return size + int(value.nbytes)
    if is_dataclass(value) and not isinstance(value, type):
        attributes = getattr(value, "__dict__", None)
        if attributes is not None:
            return size + _retained_size(attributes, visited)
        return size + sum(_retained_size(getattr(value, item.name), visited) for item in fields(value))
    if isinstance(value, Mapping):
        return size + sum(
            _retained_size(key, visited) + _retained_size(item, visited)
            for key, item in value.items()
        )
    if isinstance(value, (tuple, list, set, frozenset)):
        return size + sum(_retained_size(item, visited) for item in value)
    if hasattr(value, "__dict__"):
        return size + _retained_size(vars(value), visited)
    return size


def _bounded_cache_item_size(key: Any, value: Any) -> int:
    """Bounded cache item size (see module docstring for the mathematical definition)."""
    # Include a small allowance for the OrderedDict node and size-index entry.
    return _retained_size(key) + _retained_size(value) + 96


@dataclass(frozen=True)
class PhysicsConfig:
    """Physical limits and numerical policy declared by a paper-one run."""

    thrust_min_N: float = 0.0
    thrust_max_N: float = 80.0
    elevator_min_deg: float = -20.0
    elevator_max_deg: float = 30.0
    elevator_rate_limit_degps: float | None = 300.0
    thrust_rate_limit_Nps: float | None = None
    actuator_tau_thrust_s: float = 0.10
    actuator_tau_elevator_s: float = 0.10
    q_limit_radps: float | None = None
    minimum_speed_mps: float = 0.5
    # Flight-path-angle domain of the execution state (degrees). The defaults are the historical
    # +-90 deg; a wider upper bound (e.g. 120 deg) is a declared task variant.
    gamma_min_deg: float = -90.0
    gamma_max_deg: float = 90.0
    alpha_derivative_tolerance: float = 1e-8
    sigma_min_Aq: float = 1e-9
    residual_tolerance_N: float = 1e-6
    inverse_scan_points: int = 121
    inverse_root_residual_tolerance: float = 1e-8
    inverse_query_cache_enabled: bool = True
    inverse_query_cache_max_entries: int = 256
    inverse_query_cache_max_bytes: int = 32 * 1024 * 1024
    root_candidate_cache_enabled: bool = True
    root_candidate_cache_max_entries: int = 128
    root_candidate_cache_max_bytes: int = 8 * 1024 * 1024
    lightweight_root_kernel_enabled: bool = True
    implicit_kernel_enabled: bool = False
    inverse_branch_max_refinements: int = 24

    def __post_init__(self) -> None:
        """Post init."""
        for name in (
            "inverse_query_cache_max_entries", "inverse_query_cache_max_bytes",
            "root_candidate_cache_max_entries", "root_candidate_cache_max_bytes",
        ):
            if int(getattr(self, name)) < 0:
                raise ValueError(f"{name} must be non-negative")
        if not float(self.gamma_min_deg) < float(self.gamma_max_deg):
            raise ValueError("gamma bounds must be ordered")

    def to_dict(self) -> dict[str, Any]:
        """To dict."""
        return {
            "thrust_min_N": float(self.thrust_min_N),
            "thrust_max_N": float(self.thrust_max_N),
            "elevator_min_deg": float(self.elevator_min_deg),
            "elevator_max_deg": float(self.elevator_max_deg),
            "elevator_rate_limit_degps": None if self.elevator_rate_limit_degps is None else float(self.elevator_rate_limit_degps),
            "thrust_rate_limit_Nps": None if self.thrust_rate_limit_Nps is None else float(self.thrust_rate_limit_Nps),
            "actuator_tau_thrust_s": float(self.actuator_tau_thrust_s),
            "actuator_tau_elevator_s": float(self.actuator_tau_elevator_s),
            "q_limit_radps": None if self.q_limit_radps is None else float(self.q_limit_radps),
            "minimum_speed_mps": float(self.minimum_speed_mps),
            "gamma_min_deg": float(self.gamma_min_deg),
            "gamma_max_deg": float(self.gamma_max_deg),
            "alpha_derivative_tolerance": float(self.alpha_derivative_tolerance),
            "sigma_min_Aq": float(self.sigma_min_Aq),
            "residual_tolerance_N": float(self.residual_tolerance_N),
            "inverse_scan_points": int(self.inverse_scan_points),
            "inverse_root_residual_tolerance": float(self.inverse_root_residual_tolerance),
            "inverse_query_cache_enabled": bool(self.inverse_query_cache_enabled),
            "inverse_query_cache_max_entries": int(self.inverse_query_cache_max_entries),
            "inverse_query_cache_max_bytes": int(self.inverse_query_cache_max_bytes),
            "root_candidate_cache_enabled": bool(self.root_candidate_cache_enabled),
            "root_candidate_cache_max_entries": int(self.root_candidate_cache_max_entries),
            "root_candidate_cache_max_bytes": int(self.root_candidate_cache_max_bytes),
            "lightweight_root_kernel_enabled": bool(self.lightweight_root_kernel_enabled),
            "implicit_kernel_enabled": bool(self.implicit_kernel_enabled),
            "inverse_branch_max_refinements": int(self.inverse_branch_max_refinements),
        }


@dataclass(frozen=True)
class PhysicsQuery:
    """Typed inverse result preserving model, constraint, and domain status."""

    status: str
    result: InverseResult | None = None
    error_type: str | None = None
    error_message: str | None = None
    context: Mapping[str, Any] = field(default_factory=dict)

    @property
    def model_valid(self) -> bool:
        """Whether the underlying model query is valid."""
        return bool(self.result is not None and self.result.model_valid)

    @property
    def feasible(self) -> bool:
        """Whether constraints are satisfied."""
        return bool(self.result is not None and self.result.feasible)

    def to_dict(self) -> dict[str, Any]:
        """To dict."""
        return {
            "status": self.status,
            "model_valid": self.model_valid,
            "feasible": self.feasible,
            "result": None if self.result is None else self.result.to_dict(),
            "error_type": self.error_type,
            "error_message": self.error_message,
            "context": dict(self.context),
        }


class PhysicsAdapter:
    """Single-valued paper-one access to the portable physical model."""

    def __init__(
        self,
        params: ModelParameters,
        aero: Any,
        source_manifest: Mapping[str, Any],
        *,
        config: PhysicsConfig | None = None,
    ) -> None:
        """Init."""
        base = config or PhysicsConfig()
        self.config = base
        actuator = ActuatorConfig(
            tau_thrust_s=float(base.actuator_tau_thrust_s),
            tau_elevator_s=float(base.actuator_tau_elevator_s),
            thrust_rate_limit_Nps=(math.inf if base.thrust_rate_limit_Nps is None else float(base.thrust_rate_limit_Nps)),
            elevator_rate_limit_radps=(math.inf if base.elevator_rate_limit_degps is None else math.radians(float(base.elevator_rate_limit_degps))),
        )
        self.params = replace(
            params,
            thrust_min_N=float(base.thrust_min_N),
            thrust_max_N=float(base.thrust_max_N),
            elevator_min_rad=math.radians(float(base.elevator_min_deg)),
            elevator_max_rad=math.radians(float(base.elevator_max_deg)),
            actuator=actuator,
            minimum_speed_mps=float(base.minimum_speed_mps),
        )
        aero_arrays: dict[str, np.ndarray] = {}
        for name in _AERO_ARRAY_FIELDS:
            values = np.array(getattr(aero, name), dtype="<f8", order="C", copy=True)
            values.setflags(write=False)
            aero_arrays[name] = values
        self.aero = replace(aero, **aero_arrays)
        self.source_manifest = dict(source_manifest)
        self.inverse_constraints = InverseConstraints(
            thrust_min_N=float(base.thrust_min_N),
            thrust_max_N=float(base.thrust_max_N),
            elevator_min_rad=math.radians(float(base.elevator_min_deg)),
            elevator_max_rad=math.radians(float(base.elevator_max_deg)),
            command_thrust_min_N=float(base.thrust_min_N),
            command_thrust_max_N=float(base.thrust_max_N),
            command_elevator_min_rad=math.radians(float(base.elevator_min_deg)),
            command_elevator_max_rad=math.radians(float(base.elevator_max_deg)),
            thrust_rate_limit_Nps=None if base.thrust_rate_limit_Nps is None else float(base.thrust_rate_limit_Nps),
            elevator_rate_limit_radps=None if base.elevator_rate_limit_degps is None else math.radians(float(base.elevator_rate_limit_degps)),
            tolerance=max(1e-10, float(base.residual_tolerance_N) / max(float(self.params.m), 1.0)),
        )
        self._model_signature = self._make_model_signature()
        self._query_cache: OrderedDict[tuple[Any, ...], PhysicsQuery] = OrderedDict()
        self._query_cache_sizes: dict[tuple[Any, ...], int] = {}
        self._root_cache: OrderedDict[tuple[Any, ...], tuple[RootCandidate, ...]] = OrderedDict()
        self._root_cache_sizes: dict[tuple[Any, ...], int] = {}
        self._root_cache_bytes = 0
        self._cache_lock = RLock()
        self._root_kernel: RootCoefficientKernel | None = None
        self._implicit_kernel = None
        self._query_stats = {
            "requests": 0,
            "cache_hits": 0,
            "cache_misses": 0,
            "cache_evictions": 0,
            "inverse_solves": 0,
            "inverse_errors": 0,
            "cache_estimated_bytes": 0,
            "root_cache_hits": 0,
            "root_cache_misses": 0,
            "root_cache_evictions": 0,
            "root_cache_estimated_bytes": 0,
        }

    def _make_model_signature(self) -> str:
        """Make model signature."""
        digest = hashlib.sha256()
        metadata = {
            "params": self.params.metadata(),
            "config": self.config.to_dict(),
            "source_manifest": self.source_manifest,
            "domain": self.aero.domain.metadata(),
            "inverse_constraints": repr(self.inverse_constraints),
            "selection_semantics": _CACHE_SELECTION_SEMANTICS,
        }
        digest.update(json.dumps(metadata, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8"))
        for name in _AERO_ARRAY_FIELDS:
            values = np.asarray(getattr(self.aero, name), dtype="<f8", order="C")
            digest.update(name.encode("ascii"))
            digest.update(repr(values.shape).encode("ascii"))
            digest.update(values.tobytes())
        return digest.hexdigest()

    def cache_stats(self) -> dict[str, int]:
        """Return bounded cache counters and current retained-byte estimates."""

        with self._cache_lock:
            return {
                **{name: int(value) for name, value in self._query_stats.items()},
                "cache_entries": int(len(self._query_cache)),
                "root_cache_entries": int(len(self._root_cache)),
                "cache_max_entries": int(self.config.inverse_query_cache_max_entries),
                "cache_max_bytes": int(self.config.inverse_query_cache_max_bytes),
                "root_cache_max_entries": int(self.config.root_candidate_cache_max_entries),
                "root_cache_max_bytes": int(self.config.root_candidate_cache_max_bytes),
            }

    @classmethod
    def from_project_root(
        cls,
        project_root: Path | None = None,
        *,
        config: PhysicsConfig | None = None,
    ) -> "PhysicsAdapter":
        """Build the adapter from the project root data sources."""
        # ``project_root`` is accepted for compatibility: it may point at a tree whose
        # ``data/model/aero_cfg2.json`` holds the public aerodynamic data, otherwise the
        # package default resolver is used.
        source_root: Path | None = None
        if project_root is not None:
            candidate = Path(project_root).resolve()
            for relative in ("data/model/aero_cfg2.json", "aero_cfg2.json"):
                if (candidate / relative).is_file():
                    source_root = candidate / relative
                    break
        params, aero, manifest = load_model_bundle(source_root)
        return cls(params, aero, manifest, config=config)

    def metadata(self) -> dict[str, Any]:
        """Metadata."""
        return {
            "model_version": "dr-tailsitter-core-complete-inverse-v1",
            "shared_parameters": self.params.metadata(),
            "physics_config": self.config.to_dict(),
            "aero_domain": self.aero.domain.metadata(),
            "source_manifest": self.source_manifest,
            "alpha_policy": "all regular roots are available in core diagnostics; one canonical feasible branch is consumed; no favorable-root or capacity union",
            "inverse_formulas": [
                "eq:root", "eq:alpha1", "eq:alpha2", "eq:alpha3",
                "eq:allocation-product", "eq:deltadot", "eq:commandlift",
            ],
            "ell_semantics": "ell=(d^3 nx/dt^3,d^3 nz/dt^3) is passed as the complete inverse a3 input",
            "disturbance_units": "wind interface uses inertial velocity m/s; no wind derivative is added to force acceleration",
        }

    @staticmethod
    def _query_values(
        V: float,
        gamma: float,
        a: np.ndarray,
        j: np.ndarray,
        k: np.ndarray,
        ell: np.ndarray,
    ) -> np.ndarray:
        """Evaluate raw query values for the physics adapter."""
        return np.r_[
            float(V), float(gamma),
            np.asarray(a, dtype=float).reshape(2),
            np.asarray(j, dtype=float).reshape(2),
            np.asarray(k, dtype=float).reshape(2),
            np.asarray(ell, dtype=float).reshape(2),
        ]

    def _root_candidates(self, V: float, gamma: float, a: np.ndarray) -> tuple[RootCandidate, ...]:
        """Root candidates."""
        query = (float(V), float(gamma), float(a[0]), float(a[1]))
        # Root discovery uses the fixed solver tolerances in alpha_roots;
        # include both tolerances and the configured scan density in identity.
        key = (
            self._model_signature,
            int(self.config.inverse_scan_points),
            1e-9,
            1e-9,
            *query,
        )
        cache_enabled = bool(self.config.root_candidate_cache_enabled)
        if cache_enabled:
            with self._cache_lock:
                cached = self._root_cache.get(key)
                if cached is not None:
                    self._root_cache.move_to_end(key)
                    self._query_stats["root_cache_hits"] += 1
                    return cached
                self._query_stats["root_cache_misses"] += 1

        root_kernel = self._root_kernel_for_search()
        roots = tuple(alpha_roots(
            np.asarray([V, gamma], dtype=float),
            np.asarray(a, dtype=float),
            self.params,
            self.aero,
            scan_points=int(self.config.inverse_scan_points),
            root_kernel=root_kernel,
        ))
        if not cache_enabled:
            return roots

        limit_entries = int(self.config.root_candidate_cache_max_entries)
        limit_bytes = int(self.config.root_candidate_cache_max_bytes)
        if limit_entries <= 0 or limit_bytes <= 0:
            return roots
        item_size = _bounded_cache_item_size(key, roots)
        if item_size > limit_bytes:
            return roots
        with self._cache_lock:
            prior_size = self._root_cache_sizes.pop(key, 0)
            if key in self._root_cache:
                del self._root_cache[key]
                self._root_cache_bytes -= prior_size
            self._root_cache[key] = roots
            self._root_cache_sizes[key] = item_size
            self._root_cache_bytes += item_size
            while (
                len(self._root_cache) > limit_entries
                or self._root_cache_bytes > limit_bytes
            ):
                evicted_key, _ = self._root_cache.popitem(last=False)
                self._root_cache_bytes -= self._root_cache_sizes.pop(evicted_key, 0)
                self._query_stats["root_cache_evictions"] += 1
            self._query_stats["root_cache_estimated_bytes"] = self._root_cache_bytes
        return roots

    def _root_kernel_for_search(self) -> RootCoefficientKernel | None:
        """Root kernel for search."""
        if not self.config.lightweight_root_kernel_enabled:
            return None
        with self._cache_lock:
            if self._root_kernel is None:
                self._root_kernel = RootCoefficientKernel.from_aero(self.aero)
            return self._root_kernel

    def _query_cache_get(self, key: tuple[Any, ...]) -> PhysicsQuery | None:
        """Query cache get."""
        with self._cache_lock:
            cached = self._query_cache.get(key)
            if cached is not None:
                self._query_cache.move_to_end(key)
                self._query_stats["cache_hits"] += 1
            return cached

    def _query_cache_put(self, key: tuple[Any, ...], query: PhysicsQuery) -> None:
        """Query cache put."""
        limit_entries = int(self.config.inverse_query_cache_max_entries)
        limit_bytes = int(self.config.inverse_query_cache_max_bytes)
        if not self.config.inverse_query_cache_enabled or limit_entries <= 0 or limit_bytes <= 0:
            return
        item_size = _bounded_cache_item_size(key, query)
        if item_size > limit_bytes:
            return
        with self._cache_lock:
            prior_size = self._query_cache_sizes.pop(key, 0)
            if key in self._query_cache:
                del self._query_cache[key]
                self._query_stats["cache_estimated_bytes"] -= prior_size
            self._query_cache[key] = query
            self._query_cache_sizes[key] = item_size
            self._query_stats["cache_estimated_bytes"] += item_size
            while (
                len(self._query_cache) > limit_entries
                or self._query_stats["cache_estimated_bytes"] > limit_bytes
            ):
                evicted_key, _ = self._query_cache.popitem(last=False)
                evicted_size = self._query_cache_sizes.pop(evicted_key, 0)
                self._query_stats["cache_estimated_bytes"] -= evicted_size
                self._query_stats["cache_evictions"] += 1

    def _add_optional_constraints(self, result: InverseResult) -> None:
        """Add optional constraints."""
        if self.config.q_limit_radps is not None:
            result.constraints["q_abs_limit_radps"] = abs(float(result.q_radps)) - float(self.config.q_limit_radps)
        values = [float(value) for value in result.constraints.values()]
        result.feasible = bool(
            result.model_valid
            and np.all(np.isfinite(values))
            and max(values, default=math.inf) <= self.inverse_constraints.tolerance
        )
        if result.feasible:
            result.reason = "ok"
        elif result.model_valid and result.constraints:
            result.reason = max(result.constraints, key=lambda name: float(result.constraints[name]))

    def _query(
        self,
        V: float,
        gamma: float,
        a: np.ndarray,
        j: np.ndarray,
        k: np.ndarray,
        ell: np.ndarray,
        *,
        context: Mapping[str, Any] | None = None,
        branch_anchor: Any | None = None,
    ) -> PhysicsQuery:
        """执行完整逆动力学查询，并将求解异常、物理违反和未知域外状态分开标记。"""
        self._query_stats["requests"] += 1
        values = self._query_values(V, gamma, a, j, k, ell)
        if not np.all(np.isfinite(values)):
            self._query_stats["inverse_errors"] += 1
            return PhysicsQuery("numerical_failure", error_type="nonfinite_query", error_message="query contains non-finite values", context=context or {})
        # A branch anchor is stateful continuation data and must never be
        # hidden behind a cache entry created by another branch.
        anchor_key = None if branch_anchor is None else (float(branch_anchor.alpha_rad),
            tuple(branch_anchor.y), tuple(branch_anchor.a), str(branch_anchor.branch_id))
        cache_key = (self._model_signature, *(float(value) for value in values), anchor_key)
        cache_enabled = bool(self.config.inverse_query_cache_enabled)
        use_cache = branch_anchor is None or bool(self.config.implicit_kernel_enabled)
        if use_cache and cache_enabled:
            cached = self._query_cache_get(cache_key)
            if cached is not None:
                return replace(cached, context=context or cached.context)
            self._query_stats["cache_misses"] += 1
        try:
            root_candidates = None if branch_anchor is not None else self._root_candidates(
                float(V), float(gamma), np.asarray(a, dtype=float).reshape(2)
            )
            self._query_stats["inverse_solves"] += 1
            result = self._implicit_reconstruct(values, branch_anchor, root_candidates) if self.config.implicit_kernel_enabled else reconstruct(
                np.asarray([V, gamma], dtype=float),
                np.asarray(a, dtype=float),
                np.asarray(j, dtype=float),
                np.asarray(k, dtype=float),
                np.asarray(ell, dtype=float),
                branch_anchor,
                self.params,
                self.aero,
                constraints=self.inverse_constraints,
                scan_points=int(self.config.inverse_scan_points),
                root_candidates=root_candidates,
                root_kernel=self._root_kernel_for_search() if branch_anchor is not None else None,
            )
            self._add_optional_constraints(result)
        except ValueError as error:
            self._query_stats["inverse_errors"] += 1
            message = str(error)
            category = "model_out_of_domain" if any(token in message.lower() for token in ("outside", "domain", "speed")) else "numerical_failure"
            return PhysicsQuery(category, error_type=type(error).__name__, error_message=message, context=context or {})
        except Exception as error:  # keep optimizer callbacks fail-closed
            self._query_stats["inverse_errors"] += 1
            return PhysicsQuery("numerical_failure", error_type=type(error).__name__, error_message=str(error), context=context or {})
        if not result.model_valid:
            reason = str(result.reason or result.diagnostics.get("reason", "model_invalid"))
            status = "model_out_of_domain" if any(token in reason.lower() for token in ("domain", "root", "speed")) else "numerical_failure"
            query = PhysicsQuery(status, result=result, context=context or {})
        else:
            query = PhysicsQuery("ok" if result.feasible else "constraint_violation", result=result, context=context or {})
        if use_cache:
            self._query_cache_put(cache_key, query)
        return query

    def implicit_kernel(self):
        """缓存固定物理参数的局部 AD 图；首次构造费用计入冷任务。"""
        if self._implicit_kernel is None:
            from dr_tailsitter.aircraft.implicit import ImplicitKernel
            self._implicit_kernel = ImplicitKernel(self.params, self.aero)
        return self._implicit_kernel

    def _implicit_reconstruct(self, values, anchor, candidates):
        """复用原根发现/延拓及选择规则，仅加速完整逆量和局部导数。"""
        from dr_tailsitter.aircraft.inverse import continue_branch, BranchContinuationError, _failed
        kernel = self.implicit_kernel()
        if anchor is not None:
            try:
                selected = continue_branch(anchor, values[:2], values[2:4], self.params, self.aero,
                    scan_points=self.config.inverse_scan_points, root_kernel=self._root_kernel_for_search(),max_refinements=self.config.inverse_branch_max_refinements)
            except BranchContinuationError as error:
                return _failed(values[:2], values[2:4], f"branch-continuation-failure:{error.reason}", branch_id=anchor.branch_id)
            result = kernel.reconstruct(values, selected.alpha_rad, selected.branch_id, self.inverse_constraints)
            result.diagnostics["branch_anchor"] = {"alpha_rad": anchor.alpha_rad,
                "y": list(anchor.y), "a": list(anchor.a), "branch_id": anchor.branch_id}
            return result
        results = [kernel.reconstruct(values, r.alpha_rad, f"root-{i}", self.inverse_constraints)
                   for i, r in enumerate(candidates or ())]
        if not results:
            return _failed(values[:2], values[2:4], "no-root")
        selected = min([r for r in results if r.feasible] or [r for r in results if r.model_valid] or results,
                       key=lambda r: (abs(r.alpha_rad), r.branch_id))
        selected.diagnostics["all_branch_count"] = len(results)
        return selected

    def reference_batch(self, inputs, *, branch_anchor=None):
        """按时间/邻接次序批量计算(N,10)完整 jets；锚点不跨批隐藏继承。"""
        values = np.asarray(inputs, dtype=float)
        if values.ndim != 2 or values.shape[1] != 10:
            raise ValueError("reference_batch expects (N,10) V/gamma/a/j/k/ell")
        queries = []
        anchor = branch_anchor
        for row in values:
            query = self.reference(row[0], row[1], row[2:4], row[4:6], row[6:8], row[8:10], branch_anchor=anchor)
            if query.model_valid and query.result is not None and query.result.regular_alpha:
                anchor = query.result.anchor()
            queries.append(query)
        return queries

    def constant(self, y: np.ndarray | tuple[float, float], a: np.ndarray | tuple[float, float], *, branch_anchor: Any | None = None) -> PhysicsQuery:
        """查询给定 (V, gamma, nx, nz) 的常机动逆动力学可行性与活动约束。"""
        state = np.asarray(y, dtype=float).reshape(2)
        maneuver = np.asarray(a, dtype=float).reshape(2)
        return self._query(
            float(state[0]), float(state[1]), maneuver,
            np.zeros(2), np.zeros(2), np.zeros(2),
            context={"kind": "constant_maneuver"}, branch_anchor=branch_anchor,
        )

    def reference(
        self,
        V: float,
        gamma: float,
        a: np.ndarray | tuple[float, float],
        j: np.ndarray | tuple[float, float],
        k: np.ndarray | tuple[float, float],
        ell: np.ndarray | tuple[float, float] | None = None,
        *,
        branch_anchor: Any | None = None,
    ) -> PhysicsQuery:
        """按 (V, gamma, a, j, k, ell) 查询完整轨迹参考所需的逆动力学量。"""
        acceleration = np.asarray(a, dtype=float).reshape(2)
        jerk = np.asarray(j, dtype=float).reshape(2)
        snap = np.asarray(k, dtype=float).reshape(2)
        third = np.zeros(2, dtype=float) if ell is None else np.asarray(ell, dtype=float).reshape(2)
        context = {
            "kind": "reference",
            "a": acceleration.tolist(),
            "j": jerk.tolist(),
            "k": snap.tolist(),
            "ell": third.tolist(),
        }
        return self._query(
            float(V), float(gamma), acceleration, jerk, snap, third,
            context=context, branch_anchor=branch_anchor,
        )

    def nominal_rhs(self, state: np.ndarray, control: np.ndarray) -> np.ndarray:
        """计算无执行器扩展状态的名义规划动力学右端项。"""
        return planning_rhs(np.asarray(state, dtype=float), np.asarray(control, dtype=float), self.params, self.aero)

    def execution_rhs(self, state: np.ndarray, command: np.ndarray) -> np.ndarray:
        """计算执行状态动力学右端项，并在核心弧度接口与论文一角度标签间转换。"""

        value = np.asarray(state, dtype=float).reshape(6)
        request = np.asarray(command, dtype=float).reshape(2)
        core_state = value.copy()
        core_state[5] = math.radians(float(core_state[5]))
        core_command = request.copy()
        core_command[1] = math.radians(float(core_command[1]))
        derivative = np.asarray(core_execution_rhs(core_state, core_command, None, self.params, self.aero), dtype=float)
        result = derivative.copy()
        result[5] = math.degrees(float(result[5]))
        return result

    def execution_constraint_values(
        self,
        state: np.ndarray,
        command: np.ndarray,
        derivative: np.ndarray | None = None,
    ) -> dict[str, float]:
        """返回实际飞行器与执行器状态约束，统一采用 g(x)≤0 的符号。"""

        value = np.asarray(state, dtype=float).reshape(6)
        request = np.asarray(command, dtype=float).reshape(2)
        if not np.all(np.isfinite(value)) or not np.all(np.isfinite(request)):
            return {"nonfinite_execution_state": math.inf}
        airspeed = float(value[0])
        if airspeed < float(self.params.minimum_speed_mps):
            return {"speed_out_of_domain": float(self.params.minimum_speed_mps - airspeed)}
        core_state = value.copy()
        core_state[5] = math.radians(float(core_state[5]))
        core_command = request.copy()
        core_command[1] = math.radians(float(core_command[1]))
        try:
            derivative_value = (np.asarray(core_execution_rhs(core_state, core_command, None, self.params, self.aero), dtype=float)
                                if derivative is None else np.asarray(derivative, dtype=float).reshape(6).copy())
            if derivative is not None:
                derivative_value[5] = math.radians(float(derivative_value[5]))
            alpha = float(core_state[2] - core_state[1])
            if not bool(self.aero.domain.contains(alpha)):
                return {"alpha_out_of_domain": math.inf}
            # These are the same signed margins as the portable execution
            # contract, written locally so the degree-labelled adapter can
            # expose the complete state/command/rate set without importing a
            # second plant implementation.
            margins = {
                "V_lower_mps": float(value[0] - self.params.minimum_speed_mps),
                "gamma_lower_rad": float(value[1] - math.radians(self.config.gamma_min_deg)),
                "gamma_upper_rad": float(math.radians(self.config.gamma_max_deg) - value[1]),
                "thrust_command_lower_N": float(request[0] - self.params.thrust_min_N),
                "thrust_command_upper_N": float(self.params.thrust_max_N - request[0]),
                "elevator_command_lower_deg": float(request[1] - math.degrees(self.params.elevator_min_rad)),
                "elevator_command_upper_deg": float(math.degrees(self.params.elevator_max_rad) - request[1]),
                "thrust_state_lower_N": float(value[4] - self.params.thrust_min_N),
                "thrust_state_upper_N": float(self.params.thrust_max_N - value[4]),
                "elevator_state_lower_deg": float(value[5] - math.degrees(self.params.elevator_min_rad)),
                "elevator_state_upper_deg": float(math.degrees(self.params.elevator_max_rad) - value[5]),
            }
            if self.config.q_limit_radps is not None:
                margins["q_lower_radps"] = float(self.config.q_limit_radps - abs(value[3]))
            if self.config.thrust_rate_limit_Nps is not None:
                margins["thrust_rate_lower_Nps"] = float(self.config.thrust_rate_limit_Nps + derivative_value[4])
                margins["thrust_rate_upper_Nps"] = float(self.config.thrust_rate_limit_Nps - derivative_value[4])
            if self.config.elevator_rate_limit_degps is not None:
                rate = math.degrees(float(derivative_value[5]))
                margins["elevator_rate_lower_degps"] = float(self.config.elevator_rate_limit_degps + rate)
                margins["elevator_rate_upper_degps"] = float(self.config.elevator_rate_limit_degps - rate)
        except (ValueError, FloatingPointError):
            return {"execution_model_out_of_domain": math.inf}
        values = {str(name): -float(margin) for name, margin in margins.items()}
        if self.config.q_limit_radps is not None:
            values["q_abs_limit_radps"] = abs(float(value[3])) - float(self.config.q_limit_radps)
        return values

    def constraint_values(self, query: PhysicsQuery) -> dict[str, float]:
        """Evaluate signed constraint values (g<=0) for a reconstructed state."""
        if query.result is None or not query.model_valid:
            return {"model_valid": math.inf}
        return {str(key): float(value) for key, value in query.result.constraints.items()}

    def constraint_names(self) -> tuple[str, ...]:
        """Constraint names."""
        names = [
            "thrust_lower", "thrust_upper", "elevator_lower", "elevator_upper",
            "thrust_command_lower", "thrust_command_upper",
            "elevator_command_lower", "elevator_command_upper",
            "allocation_residual",
        ]
        if self.config.thrust_rate_limit_Nps is not None:
            names.append("thrust_rate")
        if self.config.elevator_rate_limit_degps is not None:
            names.append("elevator_rate")
        if self.config.q_limit_radps is not None:
            names.append("q_abs_limit_radps")
        return tuple(names)

    def constraint_inequalities(self, query: PhysicsQuery) -> np.ndarray:
        """Return a fixed-width SLSQP vector ``-g_j>=0``."""

        if query.result is None or not query.model_valid:
            return np.full(len(self.constraint_names()), -1.0, dtype=float)
        values = query.result.constraints
        result = np.asarray([-float(values.get(name, math.inf)) for name in self.constraint_names()], dtype=float)
        result[~np.isfinite(result)] = -1.0e6
        return result
