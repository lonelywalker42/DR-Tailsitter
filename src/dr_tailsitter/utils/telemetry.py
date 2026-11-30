# ============================================================================
# 中文注释： OCP attempt 的有界遥测与检查点（预算/恢复）。
# ============================================================================

"""Bounded telemetry and checkpointing for one OCP attempt."""

from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Callable, Iterator, Mapping

import numpy as np

from dr_tailsitter.utils.utils import json_safe
from dr_tailsitter.utils.atomic_output import replace_with_retry


class OCPAttemptInterrupted(RuntimeError):
    """Base class for cooperative per-attempt termination."""


class OCPTimeBudgetExceeded(OCPAttemptInterrupted):
    """Raised when an OCP attempt reaches its soft wall-clock budget."""


class OCPCancelled(OCPAttemptInterrupted):
    """Raised when this attempt receives an explicit cancellation signal."""


def _utc_now() -> str:
    """Utc now (see module docstring for the mathematical definition)."""
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:

    """Atomic json (see module docstring for the mathematical definition)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        temporary.write_text(
            json.dumps(json_safe(value), ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        replace_with_retry(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _private_memory_bytes() -> int | None:
    """Return this process's private bytes where the OS API is available."""

    try:
        import psutil  # type: ignore[import-not-found]

        info = psutil.Process(os.getpid()).memory_full_info()
        private = getattr(info, "private", getattr(info, "uss", None))
        if private is not None:
            return int(private)
    except Exception:
        pass
    if os.name != "nt":
        return None
    try:  # pragma: no cover - Windows-specific fallback
        import ctypes
        from ctypes import wintypes

        class _Counters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
                ("PrivateUsage", ctypes.c_size_t),
            ]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32.GetCurrentProcess.argtypes = []
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(_Counters), wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        handle = kernel32.GetCurrentProcess()
        counters = _Counters()
        counters.cb = ctypes.sizeof(_Counters)
        if not psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return None
        return int(counters.PrivateUsage)
    except Exception:
        return None


class OCPTelemetry:
    """Collect bounded callback timings, progress, and accepted iterates.

    Callback totals are inclusive measurements at the named callback boundary.
    Nested component measurements must not be added to those totals.
    """

    def __init__(
        self,
        *,
        case_id: str,
        attempt_id: str,
        budget_seconds: float | None = None,
        progress_path: str | Path | None = None,
        checkpoint_path: str | Path | None = None,
        cancel_path: str | Path | None = None,
        progress_interval_seconds: float = 10.0,
        max_samples_per_kind: int = 64,
        input_fingerprint: str | None = None,
    ) -> None:
        """Init."""
        if budget_seconds is not None and (not math.isfinite(float(budget_seconds)) or float(budget_seconds) <= 0.0):
            raise ValueError("budget_seconds must be positive and finite")
        self.case_id = str(case_id)
        self.attempt_id = str(attempt_id)
        self.budget_seconds = None if budget_seconds is None else float(budget_seconds)
        self.progress_path = None if progress_path is None else Path(progress_path)
        self.checkpoint_path = None if checkpoint_path is None else Path(checkpoint_path)
        self.cancel_path = None if cancel_path is None else Path(cancel_path)
        self.progress_interval_seconds = max(0.1, float(progress_interval_seconds))
        self.max_samples_per_kind = max(1, int(max_samples_per_kind))
        self.input_fingerprint = input_fingerprint
        self.started_at_utc = _utc_now()
        self._started = time.monotonic()
        self._cpu_started = time.process_time()
        self._last_progress = self._started
        self._iteration = 0
        self._stage = "setup"
        self._mesh_points: int | None = None
        self._exchange_round: int | None = None
        self._last_eval_kind: str | None = None
        self._last_improvement_at_s: float | None = None
        self._best_primary: float | None = None
        self._last_metrics: dict[str, Any] = {}
        self._last_decision: np.ndarray | None = None
        self._callbacks: dict[str, dict[str, Any]] = {}
        self._samples: dict[str, deque[float]] = {}
        self._events: deque[dict[str, Any]] = deque(maxlen=128)
        self._active_evaluations: list[dict[str, Any]] = []
        self._last_eval_started_at_utc: str | None = None
        self._last_eval_finished_at_utc: str | None = None
        self._latest_cache_stats: dict[str, Any] = {}
        self._finished_at_utc: str | None = None
        self._status = "running"

    @property
    def elapsed_seconds(self) -> float:
        """Elapsed time since start in seconds."""
        return float(time.monotonic() - self._started)

    @property
    def iteration(self) -> int:
        """Current solver iteration index."""
        return int(self._iteration)

    @property
    def last_decision(self) -> np.ndarray | None:
        """Last accepted decision vector."""
        return None if self._last_decision is None else self._last_decision.copy()

    @property
    def solver_callback_wall_total_s(self) -> float:
        """Inclusive wall time spent in SLSQP objective/equality/inequality callbacks."""

        return float(sum(
            float(self._callbacks.get(name, {}).get("wall_total_s", 0.0))
            for name in ("objective", "equality", "inequality")
        ))

    def set_context(self, *, stage: str, mesh_points: int | None = None, exchange_round: int | None = None) -> None:
        """Set context."""
        self._stage = str(stage)
        self._status = "running"
        self._mesh_points = None if mesh_points is None else int(mesh_points)
        self._exchange_round = None if exchange_round is None else int(exchange_round)
        self._event("context_changed", force=True)

    def check_budget(self) -> None:
        """Check budget."""
        if self.cancel_path is not None and self.cancel_path.exists():
            self._status = "cancelled"
            raise OCPCancelled(f"cancellation marker found: {self.cancel_path}")
        if self.budget_seconds is not None and self.elapsed_seconds >= self.budget_seconds:
            self._status = "time_budget_exceeded"
            raise OCPTimeBudgetExceeded(
                f"attempt exceeded its {self.budget_seconds:.3f} s soft wall-clock budget"
            )

    @contextmanager
    def measure(
        self,
        name: str,
        *,
        cache_stats_provider: Callable[[], Mapping[str, Any]] | None = None,
        persist_start: bool = False,
    ) -> Iterator[None]:
        """Measured value of the associated quantity."""
        self.check_budget()
        wall_start = time.perf_counter()
        cpu_start = time.process_time()
        self._last_eval_kind = str(name)
        started_at_utc = _utc_now()
        started_elapsed_s = self.elapsed_seconds
        frame = {
            "kind": str(name), "started_at_utc": started_at_utc,
            "started_elapsed_s": started_elapsed_s, "child_wall_s": 0.0,
        }
        self._active_evaluations.append(frame)
        self._last_eval_started_at_utc = started_at_utc
        self._capture_cache_stats(cache_stats_provider)
        self._event("evaluation_started", force=bool(persist_start))
        failed = False
        try:
            yield
        except BaseException:
            failed = True
            raise
        finally:
            wall_s = max(0.0, time.perf_counter() - wall_start)
            cpu_s = max(0.0, time.process_time() - cpu_start)
            exclusive_wall_s = max(0.0, wall_s - float(frame["child_wall_s"]))
            metric = self._callbacks.setdefault(str(name), {
                "count": 0, "wall_total_s": 0.0, "wall_max_s": 0.0,
                "exclusive_wall_total_s": 0.0, "cpu_total_s": 0.0,
                "errors": 0, "wall_scope": "inclusive",
            })
            metric["count"] += 1
            metric["wall_total_s"] += wall_s
            metric["wall_max_s"] = max(float(metric["wall_max_s"]), wall_s)
            metric["exclusive_wall_total_s"] += exclusive_wall_s
            metric["cpu_total_s"] += cpu_s
            metric["errors"] += int(failed)
            samples = self._samples.setdefault(str(name), deque(maxlen=self.max_samples_per_kind))
            samples.append(wall_s)
            self._capture_cache_stats(cache_stats_provider)
            self._last_eval_finished_at_utc = _utc_now()
            if self._active_evaluations and self._active_evaluations[-1] is frame:
                self._active_evaluations.pop()
            elif frame in self._active_evaluations:
                self._active_evaluations.remove(frame)
            if self._active_evaluations:
                self._active_evaluations[-1]["child_wall_s"] += wall_s
            self._event("callback_evaluated")
        self.check_budget()

    def _capture_cache_stats(
        self,
        provider: Callable[[], Mapping[str, Any]] | None,
    ) -> None:
        """Capture cache stats."""
        if provider is None:
            return
        try:
            self._latest_cache_stats = dict(provider())
        except Exception as error:
            self._latest_cache_stats = {"snapshot_error": f"{type(error).__name__}: {error}"}

    def record_metrics(self, **metrics: Any) -> None:
        """Record metrics."""
        self._last_metrics = dict(metrics)
        self._event("evaluation_metrics")

    def accepted_iteration(
        self,
        iteration: int,
        decision: np.ndarray,
        *,
        primary_objective: float | None = None,
        metrics: Mapping[str, Any] | None = None,
        cache_stats: Mapping[str, Any] | None = None,
    ) -> None:
        """Accepted iteration."""
        self.check_budget()
        vector = np.asarray(decision, dtype=float).reshape(-1)
        if not np.all(np.isfinite(vector)):
            self._event("nonfinite_iteration_rejected", force=True)
            return
        self._iteration = max(self._iteration, int(iteration))
        self._last_decision = vector.copy()
        if metrics is not None:
            self._last_metrics = dict(metrics)
        if primary_objective is not None and math.isfinite(float(primary_objective)):
            value = float(primary_objective)
            if self._best_primary is None or value < self._best_primary:
                self._best_primary = value
                self._last_improvement_at_s = self.elapsed_seconds
        self._events.append({
            "event": "accepted_iteration",
            "iteration": self._iteration,
            "elapsed_s": self.elapsed_seconds,
            "primary_objective": primary_objective,
            "metrics": dict(self._last_metrics),
        })
        if self.checkpoint_path is not None:
            vector_hash = hashlib.sha256(np.asarray(vector, dtype="<f8").tobytes()).hexdigest()
            checkpoint = {
                "schema_version": "dr-tailsitter-ocp-checkpoint-v1",
                "case_id": self.case_id,
                "attempt_id": self.attempt_id,
                "input_fingerprint": self.input_fingerprint,
                "written_at": _utc_now(),
                "iteration": self._iteration,
                "stage": self._stage,
                "mesh_points": self._mesh_points,
                "exchange_round": self._exchange_round,
                "decision_sha256": vector_hash,
                "decision_vector": vector.tolist(),
                "primary_objective": primary_objective,
                "metrics": dict(self._last_metrics),
                "scope": "accepted solver step; feasibility and optimality are not certified",
            }
            _atomic_json(self.checkpoint_path, checkpoint)
            # Preserve earlier candidates if the final budget checkpoint is worse.
            with self.checkpoint_path.with_name("iteration_decisions.jsonl").open("a", encoding="utf-8") as trace:
                trace.write(json.dumps(json_safe(checkpoint), ensure_ascii=False, allow_nan=False) + "\n")
        self.write_progress(force=True, cache_stats=cache_stats)

    def _event(self, name: str, *, force: bool = False) -> None:
        """Event."""
        active = self._active_evaluations[-1] if self._active_evaluations else None
        self._events.append({
            "event": str(name), "at_utc": _utc_now(), "elapsed_s": self.elapsed_seconds,
            "stage": self._stage,
            "eval_kind": None if active is None else active["kind"],
            "eval_started_at": None if active is None else active["started_at_utc"],
        })
        self.write_progress(force=force)

    def write_progress(self, *, force: bool = False, cache_stats: Mapping[str, Any] | None = None) -> None:
        """Write progress."""
        now = time.monotonic()
        if self.progress_path is None or (not force and now - self._last_progress < self.progress_interval_seconds):
            return
        self._last_progress = now
        remaining = None if self.budget_seconds is None else max(0.0, self.budget_seconds - self.elapsed_seconds)
        payload = {
            "schema_version": "dr-tailsitter-ocp-progress-v1",
            "progress_role": "numerical_progress",
            "supervisor_heartbeat_role": "process_liveness_and_resource_monitoring",
            "case_id": self.case_id,
            "attempt_id": self.attempt_id,
            "status": self._status,
            "started_at": self.started_at_utc,
            "updated_at": _utc_now(),
            "elapsed_s": self.elapsed_seconds,
            "cpu_s": max(0.0, time.process_time() - self._cpu_started),
            "budget_s": self.budget_seconds,
            "budget_remaining_s": remaining,
            "stage": self._stage,
            "mesh_points": self._mesh_points,
            "exchange_round": self._exchange_round,
            "iteration": self._iteration,
            "last_eval_kind": self._last_eval_kind,
            "eval_started_at": self._active_evaluations[-1]["started_at_utc"] if self._active_evaluations else self._last_eval_started_at_utc,
            "eval_started_elapsed_s": self._active_evaluations[-1]["started_elapsed_s"] if self._active_evaluations else None,
            "eval_in_progress": bool(self._active_evaluations),
            "active_evaluation": None if not self._active_evaluations else {
                "kind": self._active_evaluations[-1]["kind"],
                "started_at": self._active_evaluations[-1]["started_at_utc"],
                "started_elapsed_s": self._active_evaluations[-1]["started_elapsed_s"],
            },
            "last_eval_finished_at": self._last_eval_finished_at_utc,
            "last_improvement_at_s": self._last_improvement_at_s,
            "best_primary_objective": self._best_primary,
            "last_metrics": self._last_metrics,
            "callbacks": self._callback_summary(),
            "cache": dict(self._latest_cache_stats if cache_stats is None else cache_stats),
            "process_private_bytes": _private_memory_bytes(),
            "checkpoint_path": None if self.checkpoint_path is None else str(self.checkpoint_path),
            "input_fingerprint": self.input_fingerprint,
            "recent_events": list(self._events),
        }
        _atomic_json(self.progress_path, payload)

    def _callback_summary(self) -> dict[str, Any]:
        """Callback summary."""
        result: dict[str, Any] = {}
        for name, metric in self._callbacks.items():
            samples = list(self._samples.get(name, ()))
            result[name] = {
                **metric,
                "recent_sample_count": len(samples),
                "recent_min_s": min(samples) if samples else None,
                "recent_max_s": max(samples) if samples else None,
            }
        return result

    def finish(self, status: str, *, details: Mapping[str, Any] | None = None, cache_stats: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Finish."""
        self._status = str(status)
        self._finished_at_utc = _utc_now()
        if cache_stats is not None:
            self._latest_cache_stats.update(dict(cache_stats))
        self._event("attempt_finished", force=True)
        return {
            "schema_version": "dr-tailsitter-ocp-telemetry-v1",
            "progress_role": "numerical_progress",
            "supervisor_heartbeat_role": "process_liveness_and_resource_monitoring",
            "case_id": self.case_id,
            "attempt_id": self.attempt_id,
            "status": self._status,
            "started_at": self.started_at_utc,
            "finished_at": self._finished_at_utc,
            "elapsed_s": self.elapsed_seconds,
            "cpu_s": max(0.0, time.process_time() - self._cpu_started),
            "budget_s": self.budget_seconds,
            "iteration": self._iteration,
            "last_eval_kind": self._last_eval_kind,
            "eval_started_at": self._last_eval_started_at_utc,
            "eval_finished_at": self._last_eval_finished_at_utc,
            "eval_in_progress": bool(self._active_evaluations),
            "last_improvement_at_s": self._last_improvement_at_s,
            "best_primary_objective": self._best_primary,
            "callbacks": self._callback_summary(),
            "cache": dict(self._latest_cache_stats),
            "process_private_bytes": _private_memory_bytes(),
            "checkpoint_path": None if self.checkpoint_path is None else str(self.checkpoint_path),
            "details": dict(details or {}),
        }
