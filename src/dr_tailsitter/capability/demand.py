# ============================================================================
# 中文注释： 需求模板：球/盒/椭圆支撑与径向接口。
# ============================================================================

"""Fixed acceleration-demand templates and support/radial interfaces."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np


def _unit_directions(count: int) -> np.ndarray:
    """Unit directions (see module docstring for the mathematical definition)."""
    angles = np.linspace(0.0, 2.0 * math.pi, int(count), endpoint=False)
    return np.column_stack((np.cos(angles), np.sin(angles)))


class DemandTemplate:
    """Interface for compact, fixed, origin-containing demand sets."""

    name = "base"

    def contains(self, point: np.ndarray) -> bool:
        """Contains."""
        raise NotImplementedError

    def support(self, normal: np.ndarray) -> float:
        """Support."""
        raise NotImplementedError

    def radial_length_scaled(self, direction: np.ndarray, W: np.ndarray) -> float:
        """Return ``sup r`` such that ``W^-1 (r direction)`` is in the set."""

        raise NotImplementedError

    def boundary_points(self, W: np.ndarray, count: int = 32) -> np.ndarray:
        """Boundary points."""
        directions = _unit_directions(count)
        points = []
        for direction in directions:
            radius = self.radial_length_scaled(direction, W)
            points.append(np.linalg.solve(W, radius * direction))
        return np.asarray(points, dtype=float)

    def metadata(self) -> dict[str, Any]:
        """Metadata."""
        return {"name": self.name}


@dataclass(frozen=True)
class BallDemand(DemandTemplate):
    radius: float = 0.05
    name: str = "ball"

    def __post_init__(self) -> None:
        """Post init."""
        if not math.isfinite(float(self.radius)) or float(self.radius) <= 0.0:
            raise ValueError("ball radius must be positive")

    def contains(self, point: np.ndarray) -> bool:
        """Contains."""
        return bool(np.linalg.norm(np.asarray(point, dtype=float).reshape(2)) <= float(self.radius) + 1e-12)

    def support(self, normal: np.ndarray) -> float:
        """Support."""
        return float(self.radius * np.linalg.norm(np.asarray(normal, dtype=float).reshape(2)))

    def radial_length_scaled(self, direction: np.ndarray, W: np.ndarray) -> float:
        """Radial length scaled."""
        d = np.linalg.solve(W, np.asarray(direction, dtype=float).reshape(2))
        norm = float(np.linalg.norm(d))
        return float(self.radius / norm) if norm > 0.0 else math.inf

    def metadata(self) -> dict[str, Any]:
        """Metadata."""
        return {"name": self.name, "radius": float(self.radius), "units": "dimensionless acceleration coordinates"}


@dataclass(frozen=True)
class BoxDemand(DemandTemplate):
    lower: tuple[float, float] = (-0.05, -0.02)
    upper: tuple[float, float] = (0.05, 0.02)
    name: str = "box"

    def __post_init__(self) -> None:
        """Post init."""
        if len(self.lower) != 2 or len(self.upper) != 2 or any(float(lo) >= float(hi) for lo, hi in zip(self.lower, self.upper)):
            raise ValueError("box bounds must be ordered two-vectors")
        if not (self.lower[0] <= 0.0 <= self.upper[0] and self.lower[1] <= 0.0 <= self.upper[1]):
            raise ValueError("demand box must contain the origin")

    def contains(self, point: np.ndarray) -> bool:
        """Contains."""
        value = np.asarray(point, dtype=float).reshape(2)
        return bool(np.all(value >= np.asarray(self.lower) - 1e-12) and np.all(value <= np.asarray(self.upper) + 1e-12))

    def support(self, normal: np.ndarray) -> float:
        """Support."""
        c = np.asarray(normal, dtype=float).reshape(2)
        lo = np.asarray(self.lower, dtype=float)
        hi = np.asarray(self.upper, dtype=float)
        return float(np.sum(np.where(c >= 0.0, c * hi, c * lo)))

    def radial_length_scaled(self, direction: np.ndarray, W: np.ndarray) -> float:
        """Radial length scaled."""
        d = np.linalg.solve(W, np.asarray(direction, dtype=float).reshape(2))
        candidates = []
        lo = np.asarray(self.lower, dtype=float)
        hi = np.asarray(self.upper, dtype=float)
        for component, value in enumerate(d):
            if value > 0.0:
                candidates.append(float(hi[component] / value))
            elif value < 0.0:
                candidates.append(float(lo[component] / value))
        return float(min(candidates)) if candidates else math.inf

    def boundary_points(self, W: np.ndarray, count: int = 32) -> np.ndarray:
        """Boundary points."""
        lo = np.asarray(self.lower, dtype=float)
        hi = np.asarray(self.upper, dtype=float)
        points = [np.asarray([x, z], dtype=float) for x in (lo[0], hi[0]) for z in (lo[1], hi[1])]
        points.extend(super().boundary_points(W, count=count))
        return np.unique(np.asarray(points), axis=0)

    def metadata(self) -> dict[str, Any]:
        """Metadata."""
        return {"name": self.name, "lower": list(self.lower), "upper": list(self.upper), "units": "dimensionless acceleration coordinates"}


@dataclass(frozen=True)
class EllipseDemand(DemandTemplate):
    shape: tuple[tuple[float, float], tuple[float, float]] = ((0.05, 0.0), (0.0, 0.02))
    name: str = "ellipse"

    def _matrix(self) -> np.ndarray:
        """Matrix."""
        matrix = np.asarray(self.shape, dtype=float)
        if matrix.shape != (2, 2) or abs(float(np.linalg.det(matrix))) <= 1e-12:
            raise ValueError("ellipse shape must be nonsingular 2x2")
        return matrix

    def contains(self, point: np.ndarray) -> bool:
        """Contains."""
        value = np.asarray(point, dtype=float).reshape(2)
        mapped = np.linalg.solve(self._matrix(), value)
        return bool(np.linalg.norm(mapped) <= 1.0 + 1e-12)

    def support(self, normal: np.ndarray) -> float:
        """Support."""
        return float(np.linalg.norm(self._matrix().T @ np.asarray(normal, dtype=float).reshape(2)))

    def radial_length_scaled(self, direction: np.ndarray, W: np.ndarray) -> float:
        """Radial length scaled."""
        mapped = np.linalg.solve(self._matrix(), np.linalg.solve(W, np.asarray(direction, dtype=float).reshape(2)))
        norm = float(np.linalg.norm(mapped))
        return float(1.0 / norm) if norm > 0.0 else math.inf

    def metadata(self) -> dict[str, Any]:
        """Metadata."""
        return {"name": self.name, "shape": np.asarray(self.shape, dtype=float).tolist(), "units": "dimensionless acceleration coordinates"}


def demand_from_config(config: dict[str, Any]) -> DemandTemplate:

    """Build a demand template (ball/box/ellipse) from configuration."""
    kind = str(config.get("kind", "ball")).lower()
    if kind == "ball":
        return BallDemand(float(config.get("radius", 0.05)))
    if kind == "box":
        return BoxDemand(tuple(float(v) for v in config["lower"]), tuple(float(v) for v in config["upper"]))
    if kind == "ellipse":
        return EllipseDemand(tuple(tuple(float(v) for v in row) for row in config["shape"]))
    raise ValueError(f"unknown demand template {kind!r}")


