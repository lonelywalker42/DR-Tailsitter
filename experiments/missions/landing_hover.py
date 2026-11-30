"""Cruise-to-hover landing with a 90 degree pitch terminal constraint, TVLQR tracking and figures.

The reference is solved with the lifted OCP in the backward (cruise -> hover) contract with an
explicit terminal-height target, so the terminal state is V -> 0.5 m/s, gamma -> 90 deg,
theta -> 90 deg at the requested touchdown station. TVLQR tracks it on the six-state execution plant
until a touchdown gate (the last sample still above ``gate_h``); the final hover capture is outside
the tracking envelope and is reported as such.

Outputs: pose figure with the STL side silhouette overlaid on the (x, H) trajectory, an animated GIF
of the same panel, the tracked trace and a report.

    python -m dr_tailsitter landing-hover --target-x 620 --duration 60
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from dr_tailsitter.paths import ROOT

from dr_tailsitter.execution.landing import track
from dr_tailsitter.visualization.landing_hover import INK, MUTED, COL, read_binary_stl, side_outline, draw, animate


def solve_reference(physics, *, case_path, duration, target_h, seed_stage, target_x=None):
    """Solve the backward landing OCP and return the continuous reference."""
    import casadi as ca

    from experiments.common import read_json
    from experiments.config import load_config, make_demand, make_ocp_config
    from dr_tailsitter.ocp.lifted import LiftedFlatOCP
    from dr_tailsitter.ocp.transcription import DirectTranscription
    from experiments.studies.objectives_thrust_transition_20261126.snap import objective_expression

    case = read_json(case_path)
    stage = case["stages"][-1] if seed_stage is None else case["stages"][seed_stage]
    q0 = np.asarray(stage["q"], float)
    data = load_config(ROOT / "configs/tasks/transition_shortest_time.json")
    data["physics"] = {**data.get("physics", {}), **case["physics_overrides"]}
    over = {k: v for k, v in (case.get("overrides") or {}).items() if k in {"maximum_climb_m", "state_bound_mode"}}
    cfg = replace(make_ocp_config(data), direction=case["case"]["direction"], objective_kind="shortest_time",
                  spline_intervals=int(stage["intervals"]), fixed_transition_time_s=float(duration),
                  initial_time_s=float(duration), tf_min_s=0.1, tf_max_s=240.0, initial_height_m=50.0,
                  terminal_height_target_m=float(target_h), enforce_height_bounds=False,
                  enforce_terminal_height=True, dense_physical_grid_count=8 * int(stage["intervals"]) + 1, **over)
    opt = LiftedFlatOCP(physics, cfg, thrust_floor_N=1e-6, elevator_kink_width=2.5e-4)
    js, _jh = objective_expression(opt)
    alpha0 = opt.alpha_guess(q0)
    raw = ca.Function("js", [opt._nlp["x"]], [js])
    f0 = float(raw(np.r_[q0[:2 * opt.nf], q0[2 * opt.nf], alpha0]))
    opt._nlp = dict(opt._nlp, f=js / max(abs(f0), 5.0))
    opt.lbx[2 * opt.nf] = opt.ubx[2 * opt.nf] = float(duration) / 10.0
    out = opt.solve(q0, alpha0=alpha0, hessian="exact", max_iter=1200, max_wall_time=1800, tol=2e-8)
    reference = DirectTranscription(physics, make_demand(data), cfg).reference_from_q(
        out.q, planner_status="landing_hover", evaluate_inverse=True, metadata={})
    times = np.linspace(0.0, reference.Tf_s, 1201)
    samples = reference.samples_at_times(times, include_inverse=True)
    keys = ("px_m", "h_m", "V_mps", "gamma_rad", "theta_rad", "q_radps", "thrust_N",
            "thrust_command_N", "elevator_deg", "elevator_command_deg")
    table = {k: np.array([s.get(k, np.nan) for s in samples], float) for k in keys}
    bad = np.zeros(times.size, bool)
    for key in keys:
        bad |= ~np.isfinite(table[key])
    bad |= table["thrust_N"] <= 0.0
    for key in keys:
        table[key][bad] = np.interp(times[bad], times[~bad], table[key][~bad])
    if target_x is not None:
        shift = float(target_x) - float(table["px_m"][-1])
        table["px_m"] = table["px_m"] + shift
    meta = dict(status=out.status, success=bool(out.success), iterations=int(out.iterations),
                wall_s=float(out.wall_s), max_constraint_violation=float(out.max_constraint_violation),
                repaired_nodes=int(bad.sum()), duration=float(times[-1]),
                terminal=dict(V=float(table["V_mps"][-1]), gamma_deg=float(np.rad2deg(table["gamma_rad"][-1])),
                              theta_deg=float(np.rad2deg(table["theta_rad"][-1])),
                              h=float(table["h_m"][-1]), x=float(table["px_m"][-1])))
    return physics, times, table, meta


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--target-x", type=float, default=620.0)
    parser.add_argument("--target-h", type=float, default=1.0)
    parser.add_argument("--duration", type=float, default=60.0)
    parser.add_argument("--gate-h", type=float, default=0.0)
    parser.add_argument("--aircraft-scale", type=float, default=6.0)
    parser.add_argument("--q-scale", type=float, default=3.0)
    parser.add_argument("--r-scale", type=float, default=0.05)
    parser.add_argument("--gain-scale", type=float, default=1.0)
    parser.add_argument("--ctrl-dt", type=float, default=0.005)
    parser.add_argument("--case", type=Path,
                        default=ROOT / "docs/data/reference_ocp/20261102-sampled-bounds-80N/backward_Jt_T0_6.json")
    parser.add_argument("--outdir", type=Path, default=ROOT / "results/landing_hover")
    args = parser.parse_args(argv)

    from experiments.config import make_physics

    model = json.loads((ROOT / "configs/tasks/transition_shortest_time.json").read_text(encoding="utf-8"))
    physics = make_physics(ROOT, model)
    physics, times, table, meta = solve_reference(physics, case_path=args.case, duration=args.duration,
                                                  target_h=args.target_h, seed_stage=None,
                                                  target_x=args.target_x)
    outline = side_outline(ROOT / "assets/model/DR-Tailsitter.stl")
    trace, states, gains, gate = track(physics, times, table, gate_h=args.gate_h,
                                        ctrl_dt=args.ctrl_dt, q_scale=args.q_scale,
                                        r_scale=args.r_scale, gain_scale=args.gain_scale)
    outdir = Path(args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(outdir / "landing_hover_trace.npz",
                        plan_x=table["px_m"], plan_h=table["h_m"], plan_theta=table["theta_rad"],
                        plan_V=table["V_mps"], plan_gamma=table["gamma_rad"], times=times,
                        trace_x=trace["x"], trace_h=trace["h"], trace_t=trace["t"],
                        x=table["px_m"], h=table["h_m"], theta=table["theta_rad"], t=times)
    meta_text = f"{meta['status']} T={meta['duration']:.0f}s, θ_end={meta['terminal']['theta_deg']:.0f}°"
    draw(times, table, trace, outline, (args.target_x, args.target_h), outdir / "landing_hover_poses",
         scale=args.aircraft_scale, meta_text=meta_text)
    animate(times, table, trace, outline, (args.target_x, args.target_h), outdir / "landing_hover.gif",
            scale=args.aircraft_scale)
    report = dict(meta=meta, gate_index=int(gate), gate_t=float(times[gate]), gate_h=float(table["h_m"][gate]),
                  tracking=dict(max_V=float(np.max(np.abs(trace["V"] - trace["V_ref"]))),
                                max_theta_deg=float(np.rad2deg(np.max(np.abs(trace["theta"] - trace["theta_ref"])))),
                                gate_xy=[float(trace["x"][-1]), float(trace["h"][-1])]))
    (outdir / "landing_hover_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1)[:1200])


if __name__ == "__main__":
    main()
