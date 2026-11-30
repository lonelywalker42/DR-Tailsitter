# ============================================================================
# 中文注释： 储备半径剖面 r(s)：主 OCP、exchange、审计与图共用。
# ============================================================================

"""One physical r(s) interface for the master, exchange, audit and figures."""
from __future__ import annotations
from dataclasses import dataclass
import math
from typing import Any, Mapping
import numpy as np


def stage_window(phase: Any, center: float, half_width: float = 0.10) -> Any:
    """Stage window (see module docstring for the mathematical definition)."""
    s = np.asarray(phase, dtype=float)
    if not 0 < half_width <= min(center, 1-center):
        raise ValueError("window must be supported within phase [0,1]")
    x = (s - center) / half_width
    return np.where(np.abs(x) < 1, 0.5 * (1 + np.cos(np.pi * x)), 0.0)


@dataclass(frozen=True)
class ReserveRadiusProfile:
    base_radius: float
    windows: tuple[tuple[float, float, float], ...] = ()

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ReserveRadiusProfile":
        """Rebuild the object from a saved dictionary."""
        if payload.get("units", "g_normalized_maneuver_radius") != "g_normalized_maneuver_radius":
            raise ValueError("r(s) must use physical g-normalized maneuver radius")
        windows = tuple((float(w["center"]), float(w.get("half_width", 0.10)), float(w["amplitude"])) for w in payload.get("windows", ()))
        result = cls(float(payload["base_radius"]), windows)
        if not math.isfinite(result.base_radius) or result.base_radius < 0:
            raise ValueError("base radius must be finite and nonnegative")
        for c, w, a in windows:
            if not all(math.isfinite(v) for v in (c, w, a)):
                raise ValueError("window parameters must be finite")
            stage_window(0.5, c, w)
        # Conservative sufficient check also covers overlapping negative windows.
        if result.base_radius + sum(min(a, 0) for _, _, a in windows) < 0:
            raise ValueError("profile can request a negative radius")
        return result

    def __call__(self, phase: Any) -> Any:
        """Call."""
        s = np.asarray(phase, dtype=float)
        if not np.all(np.isfinite(s)) or np.any((s < -1e-12) | (s > 1+1e-12)):
            raise ValueError("reserve phase must lie in [0,1]")
        values = np.full_like(s, self.base_radius)
        for center, width, amplitude in self.windows:
            values += amplitude * stage_window(s, center, width)
        return float(values) if values.ndim == 0 else values

    def to_dict(self) -> dict[str, Any]:
        """Serialize this object to a plain dict for JSON output."""
        return {"base_radius": self.base_radius, "units": "g_normalized_maneuver_radius", "template": "unit_ball", "windows": [{"center": c, "half_width": w, "amplitude": a, "window_area": w} for c, w, a in self.windows]}


def physical_demand_scale(demand: Any, mu: float, profile: Mapping[str, Any] | None, phase: float) -> float:

    """Physical demand scale (see module docstring for the mathematical definition)."""
    if profile is None:
        return float(mu)  # legacy template radius * mu, exactly once
    from dr_tailsitter.capability.demand import BallDemand
    if not isinstance(demand, BallDemand) or not math.isclose(float(demand.radius), 1.0, rel_tol=0, abs_tol=1e-12):
        raise ValueError("physical r(s) interface requires a unit-ball template")
    if not math.isclose(float(mu), 1.0, rel_tol=0, abs_tol=1e-12):
        raise ValueError("r(s) is already the physical radius; demand_mu must equal one")
    return ReserveRadiusProfile.from_dict(profile)(phase)
