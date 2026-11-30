"""Reduced-order five-leg cruise closed loop for the tailsitter (guidance + coordinated-turn kinematics).

Why reduced order: the repository plant state is (V, gamma, theta, q, T, delta_e) with a single pitch
surface and longitudinal aerodynamics only (cL/cD/cm/cz). A five-leg course needs heading and bank, so
lateral motion is modelled here as a bank-limited coordinated turn and the longitudinal quantities
(speed, altitude) follow first-order loops. Thrust, pitch and elevator limits are read from the
repository trim tables at the commanded speed, so the envelope is the aircraft's, the dynamics are not.

    python -m dr_tailsitter pentagon-cruise --output results/cruise/pentagon_20261128
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

from dr_tailsitter.paths import ROOT

from dr_tailsitter.missions.cruise import G, WAYPOINTS_ENU, wrap_pi, trim_point, unit2, build_path, follow_segment, simulate, rhs
from dr_tailsitter.visualization.cruise import INK, MUTED, COL, _aircraft_icon, figures


def physics_adapter(thrust_max_n=80.0):
    from experiments.config import make_physics

    model = json.loads((ROOT / "configs/tasks/transition_shortest_time.json").read_text(encoding="utf-8"))
    model.setdefault("physics", {})
    model["physics"] = {**model["physics"], "thrust_max_N": float(thrust_max_n)}
    return make_physics(ROOT, model)



def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--speed", type=float, default=18.0)
    parser.add_argument("--bank-max-deg", type=float, default=25.0)
    parser.add_argument("--duration", type=float, default=320.0)
    parser.add_argument("--radius-factor", type=float, default=1.15)
    parser.add_argument("--thrust-max", type=float, default=80.0)
    parser.add_argument("--output", type=Path, default=ROOT / "results/cruise/pentagon_20261128/pentagon_cruise")
    args = parser.parse_args(argv)
    physics = physics_adapter(args.thrust_max)
    trim = trim_point(physics, args.speed)
    run = simulate(speed_cmd=args.speed, bank_max_deg=args.bank_max_deg, duration=args.duration,
                   radius_factor=args.radius_factor)
    trace = run["trace"]
    report = dict(
        model="reduced-order: coordinated-turn kinematics + repository trim envelope",
        speed_cmd=run["speed_cmd"], bank_max_deg=run["bank_max_deg"], turn_radius_m=run["turn_radius"],
        waypoints_enu=run["waypoints"].tolist(), legs=len(run["waypoints"]) - 1,
        turn_times_s=[round(t["time"], 3) for t in run["turns"]],
        fillet_arcs=len(run["turns"]), legs_completed=run["legs_completed"],
        segments=run["segments"], lap_time_s=run["lap_time_s"],
        speed_min=float(trace["speed"].min()), speed_max=float(trace["speed"].max()),
        altitude_min=float(trace["z"].min()), altitude_max=float(trace["z"].max()),
        bank_max_deg_actual=float(np.rad2deg(np.abs(trace["bank"]).max())),
        cross_track_max_m=float(np.abs(trace["cross_track"]).max()),
        course_error_max_deg=float(np.rad2deg(np.abs(trace["course_error"]).max())),
        duration_s=float(trace["time"][-1]),
        trim=trim,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output.with_suffix(".npz"), **trace,
                        waypoints=run["waypoints"])
    (output.parent / "pentagon_cruise_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1),
                                                               encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1)[:1600])
    print(figures(run, output, trim).resolve())


if __name__ == "__main__":
    main()
