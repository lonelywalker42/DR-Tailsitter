"""Saved-reference loading and warm starts shared by the OCP and recovery entries.

Moved unchanged from experiments/dispatch.py (_reconstruct_reference_payload)
and experiments/study.py (plain, save, restore_reference) when those modules
were removed. warm_start_from_reference now lives in reference.initialization
(src must not import experiments) and is re-exported here. See
the public release keeps only the reference formats used by the shipped tools.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from reference.initialization import warm_start_from_reference  # noqa: F401  (re-exported)


def plain(value):
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, np.generic):
        return plain(value.item())
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plain(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def restore_reference(payload, physics):
    """允许保存的 OCP 候选作为参考输入，求解终态另外保留。"""
    from reference.flat_spline import FlatSplineTrajectory
    from reference.path import build_reference_path
    source = payload.get("result", payload)
    data = source.get("reference", source)
    if not data or "times_s" not in data:
        raise ValueError("input has no saved reference")
    flat = data.get("continuous_flat_path")
    return build_reference_path(np.asarray(data["times_s"]), np.asarray(data["z"]), np.asarray(data["ell"]),
                                physics, direction=str(data.get("direction", source.get("direction", "forward"))),
                                planner_status=str(source.get("status", "saved_reference")),
                                metadata={"source_status": source.get("status", "saved_reference")},
                                continuous_flat_path=None if flat is None else FlatSplineTrajectory.from_dict(flat))


def reconstruct_reference_payload(
    data: Mapping[str, Any],
    physics: Any,
    *,
    direction: str,
    planner_status: str,
    metadata: Mapping[str, Any],
    evaluate_inverse: bool = True,
) -> Any:
    """Rebuild a reference path from a saved reference payload."""
    from reference.flat_spline import FlatSplineTrajectory
    from reference.path import build_reference_path

    flat_data = data.get("continuous_flat_path")
    flat_path = None if flat_data is None else FlatSplineTrajectory.from_dict(dict(flat_data))
    return build_reference_path(
        np.asarray(data["times_s"], dtype=float),
        np.asarray(data["z"], dtype=float),
        np.asarray(data["ell"], dtype=float),
        physics, direction=direction, planner_status=planner_status,
        metadata=metadata, evaluate_inverse=evaluate_inverse,
        continuous_flat_path=flat_path,
    )


def reference_context(config, name, root=None):
    """Physics and the saved reference ``name`` for a case config with ``model`` and ``reference_directory``.

    Moved from the retired experiments/join.py (context), unchanged.
    """
    from experiments.config import make_physics
    from experiments.config import load_config
    root = Path(__file__).resolve().parents[1] if root is None else Path(root)
    physics = make_physics(root, config['model'])
    return physics, restore_reference(load_config(root/config['reference_directory']/(name+'.json')), physics)


def tail_reference_context(model_source, name, root=None):
    """reference_context for a model-source JSON file, with the reference extended by its audited trim tail."""
    from experiments.config import load_config
    from recovery.tubes import with_trim_tail
    root = Path(__file__).resolve().parents[1] if root is None else Path(root)
    physics, reference = reference_context(load_config(root/model_source), name, root)
    return physics, with_trim_tail(physics, reference)
