"""Compare the hover-landing plan with and without an H > 0 floor.

Both plans use the backward (cruise -> hover) contract with a 90 deg pitch terminal constraint and a
terminal height target. The unconstrained plan dips well below ground on its descent; the floor plan
enforces ``height >= --floor-h`` at every height node (continuation is used from the unconstrained
seed because the direct solve is locally infeasible).

    python -m dr_tailsitter landing-floor-compare
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from dr_tailsitter.paths import ROOT

from experiments.missions.landing_floor_plan import CASE, solve_plan as solve
from dr_tailsitter.visualization.landing_floor import COL, draw


def reference_table(physics, cfg, data, q):
    """Continuous reference arrays for one solved plan."""
    from experiments.config import make_demand
    from dr_tailsitter.ocp.transcription import DirectTranscription

    reference = DirectTranscription(physics, make_demand(data), cfg).reference_from_q(
        q, planner_status="landing_floor_compare", evaluate_inverse=True, metadata={})
    times = np.linspace(0.0, reference.Tf_s, 601)
    samples = reference.samples_at_times(times, include_inverse=True)
    keys = ("px_m", "h_m", "V_mps", "gamma_rad", "theta_rad")
    table = {k: np.array([s.get(k, np.nan) for s in samples], float) for k in keys}
    bad = np.zeros(times.size, bool)
    for key in keys:
        bad |= ~np.isfinite(table[key])
    for key in keys:
        table[key][bad] = np.interp(times[bad], times[~bad], table[key][~bad])
    return times, table


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--target-x", type=float, default=620.0)
    parser.add_argument("--target-h", type=float, default=2.0)
    parser.add_argument("--floor-h", type=float, default=0.0)
    parser.add_argument("--duration", type=float, default=60.0)
    parser.add_argument("--outdir", type=Path, default=ROOT / "results/landing_floor_compare")
    args = parser.parse_args(argv)

    from experiments.common import read_json
    from experiments.config import load_config, make_physics

    case = read_json(CASE)
    stage = case["stages"][-1]
    seed = np.asarray(stage["q"], float)
    model = load_config(ROOT / "configs/tasks/transition_shortest_time.json")
    model["physics"] = {**model.get("physics", {}), **case["physics_overrides"]}
    physics = make_physics(ROOT, model)

    base_out, base_cfg, base_data = solve(physics, floor=None, target_h=args.target_h, q0=seed, duration=args.duration)
    print("baseline:", base_out.status, base_out.success)
    if not base_out.success:
        raise SystemExit("baseline solve failed")
    floor_out, floor_cfg, floor_data = solve(physics, floor=args.floor_h, target_h=args.target_h,
                                             q0=base_out.q, duration=args.duration)
    if not floor_out.success:
        q = base_out.q
        for step in (-10.0, -5.0, -2.0, -1.0, -0.5, args.floor_h):
            if step > args.floor_h:
                continue
            candidate, cfg_step, data_step = solve(physics, floor=step, target_h=args.target_h, q0=q,
                                                   duration=args.duration)
            print(f"continuation floor {step}:", candidate.status, candidate.success)
            if candidate.success:
                q = candidate.q
                floor_out, floor_cfg, floor_data = candidate, cfg_step, data_step
    print(f"floor {args.floor_h}:", floor_out.status, floor_out.success)
    if not floor_out.success:
        raise SystemExit("floor solve failed")

    times_b, base = reference_table(physics, base_cfg, base_data, np.asarray(base_out.q, float))
    times_f, capped = reference_table(physics, floor_cfg, floor_data, np.asarray(floor_out.q, float))
    shift = args.target_x - float(capped["px_m"][-1])
    for table in (base, capped):
        table["px_m"] = table["px_m"] + (args.target_x - float(table["px_m"][-1]))
    outdir = Path(args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    report = dict(
        baseline=dict(min_h=float(np.min(base["h_m"])), end_h=float(base["h_m"][-1]),
                      end_theta_deg=float(np.rad2deg(base["theta_rad"][-1])),
                      min_x=float(base["px_m"][int(np.argmin(base["h_m"]))])),
        floor=dict(floor_h=args.floor_h, min_h=float(np.min(capped["h_m"])), end_h=float(capped["h_m"][-1]),
                   end_theta_deg=float(np.rad2deg(capped["theta_rad"][-1])),
                   min_x=float(capped["px_m"][int(np.argmin(capped["h_m"]))])),
        target=dict(x=args.target_x, h=args.target_h),
        solves=dict(baseline=dict(status=base_out.status, iterations=int(base_out.iterations), wall_s=float(base_out.wall_s)),
                    floor=dict(status=floor_out.status, iterations=int(floor_out.iterations), wall_s=float(floor_out.wall_s))),
    )
    (outdir / "compare_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    for name, times, table in (("baseline", times_b, base), ("floor", times_f, capped)):
        np.savez_compressed(outdir / f"{name}_plan.npz",
                            x=table["px_m"], h=table["h_m"], theta=table["theta_rad"], t=times)
    draw(times_b, base, capped, dict(xy=(args.target_x, args.target_h), floor=args.floor_h),
         outdir / "landing_floor_compare")
    print(json.dumps(report, ensure_ascii=False, indent=1)[:1200])


if __name__ == "__main__":
    main()
