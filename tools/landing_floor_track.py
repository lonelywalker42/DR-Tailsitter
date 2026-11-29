"""TVLQR tracking of the floor-constrained vertical landing plan.

The floor plan (``H >= 0``) from ``tools/landing_floor_compare.py`` had no closed-loop record, so
this tool rebuilds the baseline and floor plans with the same backward contract, keeps the full
continuous reference (states, commands, derivatives) and tracks each plan on the six-state
execution plant with the same discrete TVLQR gains used by ``tools/landing_hover.py``.

    python tools/landing_floor_track.py --target-x 620 --target-h 2.0 --floor-h 0.0

Outputs ``results/landing_floor_track``: plans and traces as NPZ, a report, and a two-panel figure.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "src", ROOT / "tools", ROOT / "experiments/studies/objectives_thrust_transition_20261126"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

CASE = ROOT / "docs/data/reference_ocp/20261102-sampled-bounds-80N/backward_Jt_T0_6.json"
TABLE_KEYS = ("px_m", "h_m", "V_mps", "gamma_rad", "theta_rad", "q_radps", "thrust_N",
              "thrust_command_N", "elevator_deg", "elevator_command_deg")


def solve_plan(physics, *, floor, target_h, q0, duration=60.0):
    """Solve one landing plan; ``floor=None`` disables the height lower bound."""
    import casadi as ca

    from experiments.common import read_json
    from experiments.config import load_config, make_ocp_config
    from ocp.lifted import LiftedFlatOCP
    from snap import objective_expression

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


def reference_table(physics, cfg, data, q, *, samples=1201):
    """Continuous reference with states, commands and their derivatives."""
    from experiments.config import make_demand
    from ocp.transcription import DirectTranscription

    reference = DirectTranscription(physics, make_demand(data), cfg).reference_from_q(
        q, planner_status="landing_floor_track", evaluate_inverse=True, metadata={})
    times = np.linspace(0.0, reference.Tf_s, samples)
    rows = reference.samples_at_times(times, include_inverse=True)
    table = {k: np.array([s.get(k, np.nan) for s in rows], float) for k in TABLE_KEYS}
    bad = np.zeros(times.size, bool)
    for key in TABLE_KEYS:
        bad |= ~np.isfinite(table[key])
    bad |= table["thrust_N"] <= 0.0
    for key in TABLE_KEYS:
        table[key][bad] = np.interp(times[bad], times[~bad], table[key][~bad])
    return times, table, int(bad.sum())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--target-x", type=float, default=620.0)
    parser.add_argument("--target-h", type=float, default=2.0)
    parser.add_argument("--floor-h", type=float, default=0.0)
    parser.add_argument("--duration", type=float, default=60.0)
    parser.add_argument("--ctrl-dt", type=float, default=0.005)
    parser.add_argument("--q-scale", type=float, default=3.0)
    parser.add_argument("--r-scale", type=float, default=0.05)
    parser.add_argument("--gain-scale", type=float, default=1.0)
    parser.add_argument("--floor-gate-h", type=float, default=None,
                        help="stop the floor rollout at this reference altitude (the archived floor "
                             "plan leaves the executable envelope in the final flare)")
    parser.add_argument("--outdir", type=Path, default=ROOT / "results/landing_floor_track")
    args = parser.parse_args(argv)

    from experiments.common import read_json
    from experiments.config import load_config, make_physics
    from landing_hover import track

    case = read_json(CASE)
    stage = case["stages"][-1]
    seed = np.asarray(stage["q"], float)
    model = load_config(ROOT / "configs/tasks/transition_shortest_time.json")
    model["physics"] = {**model.get("physics", {}), **case["physics_overrides"]}
    physics = make_physics(ROOT, model)

    base_out, base_cfg, base_data = solve_plan(physics, floor=None, target_h=args.target_h,
                                               q0=seed, duration=args.duration)
    print("baseline:", base_out.status, base_out.success)
    if not base_out.success:
        raise SystemExit("baseline solve failed")

    q = np.asarray(base_out.q, float)
    floor_out, floor_cfg, floor_data = solve_plan(physics, floor=args.floor_h, target_h=args.target_h,
                                                  q0=q, duration=args.duration)
    if not floor_out.success:
        for step in (-10.0, -5.0, -2.0, -1.0, -0.5, args.floor_h):
            if step > args.floor_h:
                continue
            candidate, cfg_step, data_step = solve_plan(physics, floor=step, target_h=args.target_h,
                                                        q0=q, duration=args.duration)
            print(f"continuation floor {step}:", candidate.status, candidate.success)
            if candidate.success:
                q = np.asarray(candidate.q, float)
                floor_out, floor_cfg, floor_data = candidate, cfg_step, data_step
    print(f"floor {args.floor_h}:", floor_out.status, floor_out.success)
    if not floor_out.success:
        raise SystemExit("floor solve failed")

    outdir = Path(args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    report = {
        "target": {"x": args.target_x, "h": args.target_h, "floor_h": args.floor_h},
        "solves": {},
        "tracking": {},
    }
    for name, out, cfg, data in (("baseline", base_out, base_cfg, base_data),
                                 ("floor", floor_out, floor_cfg, floor_data)):
        times, table, repaired = reference_table(physics, cfg, data, np.asarray(out.q, float))
        shift = float(args.target_x) - float(table["px_m"][-1])
        table["px_m"] = table["px_m"] + shift
        np.savez_compressed(outdir / f"{name}_plan.npz", t=times, x=table["px_m"],
                            h=table["h_m"], theta=table["theta_rad"], V=table["V_mps"],
                            gamma=table["gamma_rad"])
        try:
            trace, _states, _gains, gate = track(
                physics, times, table, ctrl_dt=args.ctrl_dt, q_scale=args.q_scale,
                r_scale=args.r_scale, gain_scale=args.gain_scale,
                gate_h=(args.floor_gate_h if (name == "floor" and args.floor_gate_h is not None)
                        else float(table["h_m"][-1])))
        except ValueError as error:
            print(f"{name}: tracking failed ({error}); plan kept")
            report["tracking"][name] = {"status": "tracking_failed", "reason": str(error)}
            continue
        entry = {
            "status": out.status, "iterations": int(out.iterations), "wall_s": float(out.wall_s),
            "min_h": float(np.min(table["h_m"])), "end_h": float(table["h_m"][-1]),
            "end_theta_deg": float(np.rad2deg(table["theta_rad"][-1])),
            "repaired_nodes": repaired, "track_samples": int(len(trace["t"])),
            "track_last_t": float(trace["t"][-1]),
            "touchdown": {"reference": [float(table["px_m"][-1]), float(table["h_m"][-1])],
                          "actual": [float(trace["x"][-1]), float(trace["h"][-1])]},
        }
        miss = float(np.hypot(trace["x"][-1] - table["px_m"][-1],
                              trace["h"][-1] - table["h_m"][-1]))
        entry["touchdown"]["miss_m"] = miss
        entry["max_abs_state_error"] = {
            "V": float(np.max(np.abs(trace["V"] - trace["V_ref"]))),
            "gamma_deg": float(np.rad2deg(np.max(np.abs(trace["gamma"] - trace["gamma_ref"])))),
            "theta_deg": float(np.rad2deg(np.max(np.abs(trace["theta"] - trace["theta_ref"])))),
        }
        report["solves"][name] = {k: entry[k] for k in ("status", "iterations", "wall_s", "min_h",
                                                         "end_h", "end_theta_deg", "repaired_nodes")}
        report["tracking"][name] = entry

        np.savez_compressed(
            outdir / f"{name}_track.npz",
            **{f"plan_{k}": v for k, v in table.items()},
            **{k: v for k, v in trace.items()})
        print(f"{name}: miss {miss:.2f} m, samples {len(trace['t'])}")

    (outdir / "floor_track_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(report["tracking"], ensure_ascii=False, indent=1)[:900])


if __name__ == "__main__":
    main()


