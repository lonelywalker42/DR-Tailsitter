"""Shared floor-landing optimization contract for comparison and tracking."""
from __future__ import annotations

from dataclasses import replace
import numpy as np
from dr_tailsitter.paths import ROOT

CASE = ROOT / "docs/data/reference_ocp/20261102-sampled-bounds-80N/backward_Jt_T0_6.json"

def solve_plan(physics, *, floor, target_h, q0, duration=60.0):
    """Solve one landing plan; ``floor=None`` disables the height lower bound."""
    import casadi as ca

    from experiments.common import read_json
    from experiments.config import load_config, make_ocp_config
    from dr_tailsitter.ocp.lifted import LiftedFlatOCP
    from experiments.studies.objectives_thrust_transition_20261126.snap import objective_expression

    case = read_json(CASE)
    stage = case["stages"][-1]
    data = load_config(ROOT / "configs/tasks/transition_shortest_time.json")
    data["physics"] = {**data.get("physics", {}), **case["physics_overrides"]}
    over = {k: v for k, v in (case.get("overrides") or {}).items() if k == "state_bound_mode"}
    cfg = replace(make_ocp_config(data), direction=case["case"]["direction"],
                  objective_kind="shortest_time", spline_intervals=int(stage["intervals"]),
                  fixed_transition_time_s=float(duration), initial_time_s=float(duration),
                  tf_min_s=0.1, tf_max_s=240.0, initial_height_m=50.0,
                  terminal_height_target_m=float(target_h),
                  enforce_height_bounds=floor is not None,
                  minimum_height_m=(20.0 if floor is None else float(floor)),
                  maximum_climb_m=None, enforce_terminal_height=True,
                  dense_physical_grid_count=8 * int(stage["intervals"]) + 1, **over)
    opt = LiftedFlatOCP(physics, cfg, thrust_floor_N=1e-6, elevator_kink_width=2.5e-4)
    js, _jh = objective_expression(opt)
    alpha0 = opt.alpha_guess(q0)
    raw = ca.Function("js", [opt._nlp["x"]], [js])
    f0 = float(raw(np.r_[q0[:2 * opt.nf], q0[2 * opt.nf], alpha0]))
    opt._nlp = dict(opt._nlp, f=js / max(abs(f0), 5.0))
    opt.lbx[2 * opt.nf] = opt.ubx[2 * opt.nf] = float(duration) / 10.0
    out = opt.solve(q0, alpha0=alpha0, hessian="exact", max_iter=2000, max_wall_time=1800, tol=2e-8)
    return out, cfg, data
