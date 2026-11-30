# ============================================================================
# 中文注释： 参数与 cfg2 只读数据源：ModelParameters/AeroData/load_model_bundle 与正弦拟合。
# ============================================================================

"""Parameters and read-only cfg2 snapshot loading for the research package.

The physical defaults are copied from the V1 cfg2 source contract.  This file
does not merge the historical 80/135 N or rate-limit variants.  The V1
high-fidelity plant values are the selected source for this implementation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np


AERO_JSON_ENV = "DR_TAILSITTER_AERO_JSON"
AERO_SCHEMA = "dr-tailsitter-aero-v1"


def default_aero_path() -> Path:
    """Default location of the public aerodynamic data file."""
    from dr_tailsitter.paths import ROOT

    return ROOT / "data" / "model" / "aero_cfg2.json"


def resolve_aero_path() -> Path:
    """Resolve the aerodynamic JSON file, honouring the environment override."""
    override = os.environ.get(AERO_JSON_ENV)
    path = Path(override).expanduser().resolve() if override else default_aero_path()
    if path.is_dir():
        path = path / "aero_cfg2.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"aerodynamic data file not found: {path}; set {AERO_JSON_ENV} to override"
        )
    return path


@dataclass(frozen=True)
class AeroDomain:
    """Declared aerodynamic fit domain using the half-open cut [-pi, pi)."""

    alpha_min_rad: float = -math.pi
    alpha_max_rad: float = math.pi
    interval: str = "[-pi,pi)"

    def __post_init__(self) -> None:
        """Post init."""
        if self.interval != "[-pi,pi)":
            raise ValueError("only the half-open [-pi,pi) alpha convention is supported")
        if not (math.isfinite(self.alpha_min_rad) and math.isfinite(self.alpha_max_rad)):
            raise ValueError("alpha domain must be finite")
        if self.alpha_max_rad <= self.alpha_min_rad:
            raise ValueError("alpha domain must have positive width")

    @property
    def period_rad(self) -> float:
        """Period of the aerodynamic fit in radians."""
        return float(self.alpha_max_rad - self.alpha_min_rad)

    def contains(self, alpha: float | np.ndarray) -> np.ndarray:
        """Contains."""
        values = np.asarray(alpha, dtype=float)
        return (values >= self.alpha_min_rad) & (values < self.alpha_max_rad)

    def normalize_periodic(self, alpha: float | np.ndarray) -> np.ndarray:
        """Normalize a periodic value into its principal interval."""
        values = np.asarray(alpha, dtype=float)
        if not np.all(np.isfinite(values)):
            raise ValueError("alpha must be finite")
        return (values - self.alpha_min_rad) % self.period_rad + self.alpha_min_rad

    def metadata(self) -> dict[str, Any]:
        """Return lightweight metadata about this object."""
        return {
            "alpha_min_rad": float(self.alpha_min_rad),
            "alpha_max_rad": float(self.alpha_max_rad),
            "alpha_min_deg": float(np.rad2deg(self.alpha_min_rad)),
            "alpha_max_deg": float(np.rad2deg(self.alpha_max_rad)),
            "interval": self.interval,
        }


@dataclass(frozen=True)
class AeroData:
    """Sine-fit coefficients and a monotone source elevator moment table."""

    cDfit: np.ndarray
    cLfit: np.ndarray
    cmfit: np.ndarray
    czfit: np.ndarray
    elevator_rad: np.ndarray
    dcm: np.ndarray
    domain: AeroDomain = field(default_factory=AeroDomain)
    source_endpoint_mismatch: tuple[float, ...] = ()
    fit_endpoint_mismatch: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        """Post init."""
        for name in ("cDfit", "cLfit", "cmfit", "czfit"):
            values = np.asarray(getattr(self, name), dtype=float).reshape(-1)
            if values.size == 0 or values.size % 3 or not np.all(np.isfinite(values)):
                raise ValueError(f"{name} must be finite sine-fit triples")
            values.setflags(write=False)
            object.__setattr__(self, name, values)
        elevator = np.asarray(self.elevator_rad, dtype=float).reshape(-1)
        dcm = np.asarray(self.dcm, dtype=float).reshape(-1)
        if elevator.size < 2 or elevator.size != dcm.size:
            raise ValueError("elevator_rad and dcm must be paired arrays")
        if not (np.all(np.isfinite(elevator)) and np.all(np.isfinite(dcm))):
            raise ValueError("elevator table must be finite")
        order = np.argsort(elevator)
        elevator = elevator[order]
        dcm = dcm[order]
        if np.any(np.diff(elevator) <= 0.0):
            raise ValueError("elevator table abscissae must be strictly increasing")
        if not (np.all(np.diff(dcm) > 0.0) or np.all(np.diff(dcm) < 0.0)):
            raise ValueError("dcm(elevator) must be strictly monotone")
        if np.all(np.diff(dcm) < 0.0):
            elevator = elevator[::-1]
            dcm = dcm[::-1]
        elevator.setflags(write=False)
        dcm.setflags(write=False)
        object.__setattr__(self, "elevator_rad", elevator)
        object.__setattr__(self, "dcm", dcm)
        object.__setattr__(
            self,
            "source_endpoint_mismatch",
            tuple(float(v) for v in self.source_endpoint_mismatch),
        )
        object.__setattr__(
            self,
            "fit_endpoint_mismatch",
            tuple(float(v) for v in self.fit_endpoint_mismatch),
        )

    @property
    def elevator_min_rad(self) -> float:
        """Elevator minimum deflection in radians."""
        return float(self.elevator_rad[0])

    @property
    def elevator_max_rad(self) -> float:
        """Elevator maximum deflection in radians."""
        return float(self.elevator_rad[-1])


@dataclass(frozen=True)
class ActuatorConfig:
    tau_thrust_s: float = 0.10
    tau_elevator_s: float = 0.10
    thrust_rate_limit_Nps: float = math.inf
    elevator_rate_limit_radps: float = float(np.deg2rad(300.0))

    def __post_init__(self) -> None:
        """Post init."""
        # tau = 0 is the declared no-lag actuator model (actual thrust/elevator equal the commands); the
        # six-state execution plant is then undefined and callers use the four-state body dynamics.
        for name in ("tau_thrust_s", "tau_elevator_s"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be nonnegative and finite")
        for name in ("thrust_rate_limit_Nps", "elevator_rate_limit_radps"):
            value = float(getattr(self, name))
            if value <= 0.0 or not (math.isfinite(value) or math.isinf(value)):
                raise ValueError(f"{name} must be positive or infinity")


@dataclass(frozen=True)
class ModelParameters:
    """V1 cfg2 physical constants selected as the V2 source model."""

    S: float = 0.62
    c: float = 0.31
    m: float = 6.5
    propR: float = 0.2032
    rho: float = 1.225
    g: float = 9.8
    Jy: float = 0.183
    thrust_min_N: float = 0.0
    thrust_max_N: float = 80.0
    elevator_min_rad: float = float(np.deg2rad(-20.0))
    elevator_max_rad: float = float(np.deg2rad(30.0))
    actuator: ActuatorConfig = ActuatorConfig()
    minimum_speed_mps: float = 0.5
    source_version: str = "V1 cfg2 high-fidelity source-compatible model"

    def __post_init__(self) -> None:
        """Post init."""
        for name in ("S", "c", "m", "propR", "rho", "g", "Jy"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be positive and finite")
        if self.thrust_min_N >= self.thrust_max_N:
            raise ValueError("thrust limits must be ordered")
        if self.elevator_min_rad >= self.elevator_max_rad:
            raise ValueError("elevator limits must be ordered")
        if not math.isfinite(self.minimum_speed_mps) or self.minimum_speed_mps <= 0.0:
            raise ValueError("minimum_speed_mps must be positive and finite")

    @property
    def prop_area_m2(self) -> float:
        """Propeller disc area in square metres."""
        return float(math.pi * self.propR**2)

    def metadata(self) -> dict[str, Any]:
        """Return lightweight metadata about this object."""
        return {
            "source_version": self.source_version,
            "S_m2": self.S,
            "c_m": self.c,
            "m_kg": self.m,
            "propR_m": self.propR,
            "rho_kgpm3": self.rho,
            "g_mps2": self.g,
            "Jy_kgm2": self.Jy,
            "thrust_range_N": [self.thrust_min_N, self.thrust_max_N],
            "elevator_range_rad": [self.elevator_min_rad, self.elevator_max_rad],
            "elevator_range_deg": [
                float(np.rad2deg(self.elevator_min_rad)),
                float(np.rad2deg(self.elevator_max_rad)),
            ],
            "actuator": {
                "tau_thrust_s": self.actuator.tau_thrust_s,
                "tau_elevator_s": self.actuator.tau_elevator_s,
                "thrust_rate_limit_Nps": self.actuator.thrust_rate_limit_Nps,
                "elevator_rate_limit_radps": self.actuator.elevator_rate_limit_radps,
            },
        }


@dataclass(frozen=True)
class InverseConstraints:
    """Physical inverse constraints, including the lifted command bounds.

    The command limits use the V1 actuator input range by default.  They are
    separate from the actual actuator-state limits because eq:commandlift
    may ask for a command outside that range even when the current actuator
    state is still inside it.
    """

    thrust_min_N: float = 0.0
    thrust_max_N: float = 80.0
    elevator_min_rad: float = float(np.deg2rad(-20.0))
    elevator_max_rad: float = float(np.deg2rad(30.0))
    command_thrust_min_N: float = 0.0
    command_thrust_max_N: float = 80.0
    command_elevator_min_rad: float = float(np.deg2rad(-20.0))
    command_elevator_max_rad: float = float(np.deg2rad(30.0))
    thrust_rate_limit_Nps: float | None = None
    elevator_rate_limit_radps: float | None = float(np.deg2rad(300.0))
    tolerance: float = 1e-8

    @classmethod
    def from_model(
        cls,
        params: ModelParameters,
        *,
        thrust_rate_limit_Nps: float | None = None,
        elevator_rate_limit_radps: float | None = None,
    ) -> "InverseConstraints":
        """Build matching actual/command bounds from the selected model."""

        return cls(
            thrust_min_N=params.thrust_min_N,
            thrust_max_N=params.thrust_max_N,
            elevator_min_rad=params.elevator_min_rad,
            elevator_max_rad=params.elevator_max_rad,
            command_thrust_min_N=params.thrust_min_N,
            command_thrust_max_N=params.thrust_max_N,
            command_elevator_min_rad=params.elevator_min_rad,
            command_elevator_max_rad=params.elevator_max_rad,
            thrust_rate_limit_Nps=thrust_rate_limit_Nps,
            elevator_rate_limit_radps=(
                params.actuator.elevator_rate_limit_radps
                if elevator_rate_limit_radps is None
                else elevator_rate_limit_radps
            ),
        )

    def __post_init__(self) -> None:
        """Post init."""
        if self.thrust_min_N >= self.thrust_max_N:
            raise ValueError("thrust limits must be ordered")
        if self.elevator_min_rad >= self.elevator_max_rad:
            raise ValueError("elevator limits must be ordered")
        if self.command_thrust_min_N >= self.command_thrust_max_N:
            raise ValueError("command thrust limits must be ordered")
        if self.command_elevator_min_rad >= self.command_elevator_max_rad:
            raise ValueError("command elevator limits must be ordered")
        finite_bounds = (
            self.thrust_min_N,
            self.thrust_max_N,
            self.elevator_min_rad,
            self.elevator_max_rad,
            self.command_thrust_min_N,
            self.command_thrust_max_N,
            self.command_elevator_min_rad,
            self.command_elevator_max_rad,
        )
        if not np.all(np.isfinite(finite_bounds)):
            raise ValueError("inverse and command limits must be finite")
        for name in ("thrust_rate_limit_Nps", "elevator_rate_limit_radps"):
            value = getattr(self, name)
            if value is not None and (
                not math.isfinite(float(value)) or float(value) <= 0.0
            ):
                raise ValueError(f"{name} must be positive when supplied")
        if self.tolerance <= 0.0 or not math.isfinite(self.tolerance):
            raise ValueError("tolerance must be finite and positive")


def sine_fit(alpha_rad: float | np.ndarray, coeff: np.ndarray) -> tuple[np.ndarray, ...]:
    """Evaluate the MATLAB sine fit and its first three alpha derivatives."""

    alpha = np.asarray(alpha_rad, dtype=float)
    terms = np.asarray(coeff, dtype=float).reshape(-1, 3)
    phase_arg = terms[:, 1, None] * (alpha.reshape(1, -1) * 180.0 / math.pi)
    phase_arg = phase_arg + terms[:, 2, None]
    amplitude = terms[:, 0, None]
    frequency = terms[:, 1, None] * (180.0 / math.pi)
    value = np.sum(amplitude * np.sin(phase_arg), axis=0)
    first = np.sum(amplitude * frequency * np.cos(phase_arg), axis=0)
    second = np.sum(-amplitude * frequency**2 * np.sin(phase_arg), axis=0)
    third = np.sum(-amplitude * frequency**3 * np.cos(phase_arg), axis=0)
    shape = alpha.shape
    return tuple(np.asarray(item).reshape(shape) for item in (value, first, second, third))


def coefficient_values(alpha_rad: float, aero: AeroData) -> dict[str, float]:
    """Coefficient values."""
    if not bool(aero.domain.contains(alpha_rad)):
        raise ValueError("alpha is outside the declared aerodynamic data domain")
    result: dict[str, float] = {}
    for short, field_name in (("D", "cDfit"), ("L", "cLfit"), ("m", "cmfit")):
        values = sine_fit(alpha_rad, getattr(aero, field_name))
        for order, value in enumerate(values):
            result[f"c{short}_{order}"] = float(np.asarray(value).reshape(()))
    return result


def _sha256(path: Path) -> str:
    """Sha256."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_model_bundle(
    source_root: str | Path | None = None,
) -> tuple[ModelParameters, AeroData, dict[str, Any]]:
    """Load the public aerodynamic JSON and return parameters, aero data and a provenance manifest.

    The JSON holds the unchanged numeric arrays of the original cfg2 model (12-term sine
    fits, elevator effectiveness table, alpha table); see ``data/model/aero_cfg2.json``.
    """
    path = resolve_aero_path() if source_root is None else Path(source_root).expanduser().resolve()
    if path.is_dir():
        path = path / "aero_cfg2.json"
    if not path.is_file():
        raise FileNotFoundError(f"aerodynamic data file is missing: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema") != AERO_SCHEMA:
        raise ValueError(f"unsupported aerodynamic schema in {path}: {data.get('schema')!r}")
    fits = {name: np.asarray(data["sine_fit"][name], dtype=float).reshape(-1)
            for name in ("cDfit", "cLfit", "cmfit", "czfit")}
    surface = data["surface"]
    table = data["table"]
    alpha_grid_deg = np.asarray(table.get("alpha_cfg2", table["alpha"]), dtype=float).reshape(-1)
    source_mismatch: list[float] = []
    for name in ("cD_cfg2", "cL_cfg2", "cm_cfg2"):
        if name in table:
            values = np.asarray(table[name], dtype=float).reshape(-1)
            source_mismatch.append(float(values[0] - values[-1]))
    fit_mismatch: list[float] = []
    for name in ("cDfit", "cLfit", "cmfit", "czfit"):
        endpoints = sine_fit(np.deg2rad(np.array([-180.0, 180.0])), fits[name])[0]
        fit_mismatch.append(float(endpoints[0] - endpoints[-1]))
    aero = AeroData(
        cDfit=fits["cDfit"],
        cLfit=fits["cLfit"],
        cmfit=fits["cmfit"],
        czfit=fits["czfit"],
        elevator_rad=np.deg2rad(np.asarray(surface["ele_deg"], dtype=float)),
        dcm=np.asarray(surface["dcm"], dtype=float),
        domain=AeroDomain(
            alpha_min_rad=float(np.deg2rad(alpha_grid_deg[0])),
            alpha_max_rad=float(np.deg2rad(alpha_grid_deg[-1])),
        ),
        source_endpoint_mismatch=tuple(source_mismatch),
        fit_endpoint_mismatch=tuple(fit_mismatch),
    )
    params = ModelParameters()
    manifest = {
        "model": params.metadata(),
        "aero_domain": aero.domain.metadata(),
        "source_kind": "aero_json",
        "source": str(path),
        "schema": data["schema"],
        "read_only": True,
        "sha256": _sha256(path),
        "provenance": data.get("provenance", {}),
    }
    return params, aero, manifest
