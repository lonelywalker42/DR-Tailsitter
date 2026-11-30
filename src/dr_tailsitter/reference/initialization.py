"""中文说明：连续参考到初值；非嵌套基底只投影，不继承原解资格。"""
from __future__ import annotations
import numpy as np


def warm_start_from_reference(
    reference: Any,
    mesh_points: int,
    *,
    parameterization: str = "hermite_nodes",
    spline_intervals: int | None = None,
) -> np.ndarray:
    """OCP decision vector that reproduces a saved reference (flat spline or Hermite nodes)."""
    target_parameterization = str(parameterization)
    if int(mesh_points) < 2:
        raise ValueError("mesh_points must be at least two")
    if target_parameterization == "flat_spline":
        from dr_tailsitter.reference.flat_spline import decision_count, refine_decision

        path = getattr(reference, "continuous_flat_path", None)
        if path is None:
            raise ValueError(
                "flat_spline warm start requires a serialized continuous flat-spline reference"
            )
        decision = np.asarray(path.decision, dtype=float).reshape(-1)
        if decision.size != decision_count(path.interval_count) or not np.all(np.isfinite(decision)):
            raise ValueError("continuous flat-spline reference has an incompatible decision vector")
        target_intervals = path.interval_count if spline_intervals is None else int(spline_intervals)
        return refine_decision(
            decision, str(path.direction), target_intervals,
            gravity_mps2=float(path.gravity_mps2),
            initial_position_m=tuple(path.initial_position_m),
        )
    if target_parameterization != "hermite_nodes":
        raise ValueError(f"unsupported target parameterization: {target_parameterization}")

    from dr_tailsitter.ocp.transcription import pack_decision

    times = np.linspace(float(reference.times_s[0]), float(reference.times_s[-1]), int(mesh_points))
    samples = [reference.at_time(float(time_s), include_inverse=False) for time_s in times]
    z_names = ("px_m", "h_m", "V_mps", "gamma_rad", "nx", "nz", "jx", "jz", "kx", "kz")
    z = np.asarray([[sample[name] for name in z_names] for sample in samples], dtype=float)
    ell = np.asarray([[sample["ellx"], sample["ellz"]] for sample in samples], dtype=float)
    height_drop = max(0.0, float(reference.z[0, 1]) - float(np.min(reference.h_m)))
    return pack_decision(z, ell, float(times[-1] - times[0]), height_drop_m=height_drop)


