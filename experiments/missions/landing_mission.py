"""Cruise-to-touchdown precision landing in the longitudinal plane, tracked with TVLQR.

The reference is a smooth cruise -> shallow-descent approach that brings the vehicle to a designated
ground point: speed 20 -> 16 m/s, flight-path angle 0 -> -4 deg, altitude H0 -> H_td. The reference is
built with the same flat mapping as the transition tools (complete inverse), so the state/command
history is derivative-consistent. A discrete TVLQR about that reference tracks it on the six-state
execution plant; positions are integrated from the actual speed and flight-path angle.

The model has no lateral aerodynamics and no vertical-hover capability inside its alpha domain
(H = 90 deg would need alpha near 180 deg), so the touchdown is a shallow forward landing, not a
vertical hover capture. See docs/limitations.md.

    python -m dr_tailsitter landing-mission --target-x 700
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

from dr_tailsitter.paths import ROOT

from dr_tailsitter.missions.landing import smoothstep, derivatives, build_profile, solve_duration, build_reference, landing_table
from dr_tailsitter.execution.landing import tvlqr_gains, rollout
from dr_tailsitter.visualization.landing import INK, MUTED, COL, draw, draw_attitudes

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--target-x", type=float, default=700.0, help="touchdown station along the cruise line (m)")
    parser.add_argument("--h0", type=float, default=50.0)
    parser.add_argument("--h-target", type=float, default=1.0)
    parser.add_argument("--v0", type=float, default=20.0)
    parser.add_argument("--v1", type=float, default=16.0)
    parser.add_argument("--gamma-deg", type=float, default=-4.0)
    parser.add_argument("--thrust-max", type=float, default=80.0)
    parser.add_argument("--q-scale", type=float, default=3.0)
    parser.add_argument("--r-scale", type=float, default=0.003)
    parser.add_argument("--output", type=Path, default=ROOT / "results/landing/landing_mission")
    args = parser.parse_args(argv)

    from experiments.config import make_physics

    model = json.loads((ROOT / "configs/tasks/transition_shortest_time.json").read_text(encoding="utf-8"))
    model["physics"] = {**model.get("physics", {}), "thrust_max_N": float(args.thrust_max)}
    physics = make_physics(ROOT, model)

    duration = solve_duration(physics, h_target=args.h_target, h0=args.h0, v0=args.v0,
                              v1=args.v1, gamma1_deg=args.gamma_deg)
    reference, times = build_reference(physics, duration, v0=args.v0, v1=args.v1,
                                       gamma1_deg=args.gamma_deg, h0=args.h0,
                                       target_x=args.target_x, h_target=args.h_target)
    table, states, commands, repaired = landing_table(reference, times)
    gains = tvlqr_gains(physics, states, commands, q_scale=args.q_scale, r_scale=args.r_scale)
    perturbation = np.array([0.5, math.radians(-0.5), math.radians(1.0), 0.01, 0.0, 0.0])
    trace = rollout(physics, times, states, commands, gains, perturbation=perturbation,
                    start_xy=(float(table['px_m'][0]), float(table['h_m'][0])))
    touchdown = int(np.argmax(trace["h"] <= float(args.h_target)))
    if trace["h"][touchdown] > float(args.h_target):
        touchdown = trace["t"].size - 1
    trace = {k: v[: touchdown + 1] for k, v in trace.items()}
    landing_xy = (float(trace["x"][-1]), float(trace["h"][-1]))

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output.with_suffix(".npz"), **{k: trace[k] for k in trace},
                        ref_t=times, ref_x=table["px_m"], ref_h=table["h_m"],
                        ref_V=table["V_mps"], ref_gamma=table["gamma_rad"],
                        ref_theta=table["theta_rad"], ref_thrust=table["thrust_N"])
    report = dict(
        scenario="cruise-to-touchdown, longitudinal plane",
        reference="TVLQR tracks a flat-mapped shallow-descent reference (complete inverse)",
        duration_s=float(times[-1]),
        target_xy=[float(args.target_x), float(args.h_target)],
        touchdown_xy=[float(landing_xy[0]), float(landing_xy[1])],
        touchdown_miss_m=float(math.hypot(landing_xy[0] - args.target_x, landing_xy[1] - args.h_target)),
        reference_repaired_nodes=int(repaired),
        perturbation=[float(v) for v in perturbation],
        final_error=dict(V=float(trace["V"][-1] - trace["V_ref"][-1]),
                         gamma_deg=float(np.rad2deg(trace["gamma"][-1] - trace["gamma_ref"][-1])),
                         theta_deg=float(np.rad2deg(trace["theta"][-1] - trace["theta_ref"][-1]))),
        max_abs_error=dict(V=float(np.max(np.abs(trace["V"] - trace["V_ref"]))),
                           gamma_deg=float(np.rad2deg(np.max(np.abs(trace["gamma"] - trace["gamma_ref"])))),
                           theta_deg=float(np.rad2deg(np.max(np.abs(trace["theta"] - trace["theta_ref"]))))),
        note="The plant has no lateral aerodynamics and the alpha domain excludes a vertical hover capture.",
    )
    (output.parent / "landing_mission_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1),
                                                              encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("duration_s", "target_xy", "touchdown_xy",
                                             "touchdown_miss_m", "max_abs_error")}, ensure_ascii=False, indent=1))
    print(draw(table, trace, (args.target_x, args.h_target), output).resolve())
    print(draw_attitudes(table, trace, (args.target_x, args.h_target),
                         output.with_name("landing_mission_attitudes")).resolve())


if __name__ == "__main__":
    main()
