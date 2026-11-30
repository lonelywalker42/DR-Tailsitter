"""Compare transition objectives: minimum time, minimum height change and fixed-time minimum snap.

Minimum-time and minimum-height references come from the saved reference-OCP cases. The minimum-snap
trajectory is solved here as a fixed-duration lifted OCP whose objective is the physical position snap
``Js = int ||r''''||^2 dt`` (the same quadrature as experiments/studies/objectives_thrust_transition_20261126).
The result is a local candidate: solver success and NLP violation are reported, not a full acceptance audit.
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

from experiments.common import read_json  # noqa: E402
from dr_tailsitter.reference.objectives import reference_height_integral  # noqa: E402

from dr_tailsitter.visualization.transition import (INK, MUTED, OBJ_COLOR, TIME_COLOR, AIRFRAME_GEOMS, AIRFRAME_SPAN_M, pitch_matrix, _aircraft_icon, draw_poses, draw_poses_3d, draw)


def saved_reference(spec, name):
    """Continuous reference built from the saved reference-OCP case named in ``spec``."""
    from experiments.studies.capability import load_reference as load, physics

    return load(spec, name, physics(spec))


def snap_magnitude(reference, times):
    """|r''''| (m/s^4) along the reference from the speed / flight-path-angle spline."""
    from experiments.studies.objectives_thrust_transition_20261126.snap import physical_snap

    curve = reference.continuous_flat_path._curve
    duration = float(reference.Tf_s)
    return np.linalg.norm(physical_snap(curve, np.asarray(times, float) / duration, duration), axis=-1)


def row_from_reference(reference, key, label, count=801):
    """Samples, scalar objectives and endpoints for one continuous reference."""
    from experiments.studies.objectives_thrust_transition_20261126.snap import integral as snap_integral

    duration = float(reference.Tf_s)
    times = np.linspace(0.0, duration, int(count))
    samples = reference.samples_at_times(times, include_inverse=True)
    height = reference_height_integral(reference)
    curve = reference.continuous_flat_path._curve
    return dict(
        key=key, label=label, times=times,
        x=np.array([s["px_m"] for s in samples]),
        h=np.array([s["h_m"] for s in samples]),
        speed=np.array([s["V_mps"] for s in samples]),
        gamma=np.rad2deg([s["gamma_rad"] for s in samples]),
        theta=np.array([s["theta_rad"] for s in samples], float),
        thrust=np.array([s.get("thrust_N", math.nan) for s in samples]),
        snap=snap_magnitude(reference, times),
        tf_s=duration, jt_s=duration, jh_m2s=float(height["J_h_m2s"]),
        js_m2_s7=float(snap_integral(curve, duration)),
        x_end=float(samples[-1]["px_m"]), h_end=float(samples[-1]["h_m"]),
        speed_end=float(samples[-1]["V_mps"]),
    )


def solve_min_snap(spec, seed_name, duration_s, *, max_iter=800, max_wall_s=900.0):
    """Fixed-duration minimum-snap candidate seeded by a saved reference case.

    Returns ``(row, meta)`` where ``meta`` records the solver verdict and NLP violation only.
    """
    import casadi as ca

    from experiments.config import load_config, make_ocp_config, make_physics
    from experiments.common import study_run
    from dr_tailsitter.ocp.lifted import LiftedFlatOCP
    from experiments.studies.objectives_thrust_transition_20261126.snap import objective_expression

    source = spec["profiles"]["references"][seed_name]
    run = read_json(ROOT / source["reference_ocp"])
    _, run_id, _ = study_run("reference_ocp", ROOT / source["reference_ocp"])
    case = read_json(ROOT / "docs/data/reference_ocp" / run_id / (source["case"] + ".json"))
    stage = case["stages"][-1]
    data = load_config(ROOT / spec["model_config"])
    if spec.get("physics_overrides"):
        data["physics"] = {**data.get("physics", {}), **spec["physics_overrides"]}
    physics = make_physics(ROOT, data)
    cfg = replace(make_ocp_config(data), direction=case["case"]["direction"], objective_kind="shortest_time",
                  spline_intervals=int(stage["intervals"]), fixed_transition_time_s=float(duration_s),
                  initial_time_s=float(duration_s), dense_physical_grid_count=8 * int(stage["intervals"]) + 1,
                  **(case.get("overrides") or {}))
    opt = LiftedFlatOCP(physics, cfg, thrust_floor_N=1e-6, elevator_kink_width=2.5e-4)
    j_s, _j_h = objective_expression(opt)
    q0 = np.asarray(stage["q"], float)
    alpha0 = opt.alpha_guess(q0)
    raw = ca.Function("js_raw", [opt._nlp["x"]], [j_s])
    f0 = float(raw(np.r_[q0[:2 * opt.nf], q0[2 * opt.nf], alpha0]))
    scale = max(abs(f0), 5.0)
    opt._nlp = dict(opt._nlp, f=j_s / scale)
    opt.lbx[2 * opt.nf] = opt.ubx[2 * opt.nf] = float(duration_s) / 10.0
    out = opt.solve(q0, alpha0=alpha0, hessian="exact", max_iter=int(max_iter),
                    max_wall_time=float(max_wall_s), tol=2e-8)
    families = opt.evaluate(out.q, out.alpha_rad)["families"]
    js_final = float(raw(np.r_[out.q[:2 * opt.nf], out.q[2 * opt.nf], out.alpha_rad]))
    from dr_tailsitter.ocp.transcription import DirectTranscription
    from experiments.config import make_demand

    reference = DirectTranscription(physics, make_demand(data), cfg).reference_from_q(
        out.q, planner_status="min_snap_fixed_duration", evaluate_inverse=True, metadata={})
    row = row_from_reference(reference, "snap", f"最小 snap（Tf 固定 {duration_s:.3f} s）")
    probe = reference.samples_at_times(np.linspace(0.0, float(reference.Tf_s), 201), include_inverse=True)
    inverse_invalid = int(sum(1 for sample in probe if not sample.get("inverse_valid", True)))
    meta = dict(seed=seed_name, duration_s=float(duration_s), status=out.status, success=bool(out.success),
                iterations=int(out.iterations), wall_s=float(out.wall_s),
                max_constraint_violation=float(out.max_constraint_violation),
                js_start=f0, js_final=js_final, js_scale=scale,
                families={k: float(v) for k, v in families.items()}, inverse_invalid=inverse_invalid,
                q=[float(v) for v in out.q], alpha=[float(v) for v in out.alpha_rad],
                phases=[float(v) for v in out.phases])
    return row, meta


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=ROOT / "configs/studies/capability/20261127-lf-dtc-80N.json")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "results/reference_ocp/20261127-transition-objectives/objectives_three_way")
    parser.add_argument("--count", type=int, default=801)
    parser.add_argument("--solve-snap", action="store_true", help="solve the fixed-duration minimum-snap candidate")
    parser.add_argument("--poses", action="store_true", help="also draw trajectory + attitude glyphs")
    parser.add_argument("--poses-3d", action="store_true", help="draw the 3D airframe-glyph figure")
    parser.add_argument("--icon-pt", type=float, default=5.5, help="airframe icon half-span in points")
    parser.add_argument("--snap-duration", type=float, default=None,
                        help="fixed Tf for the snap solve; default is the minimum-time Tf")
    parser.add_argument("--max-iter", type=int, default=800)
    parser.add_argument("--max-wall-s", type=float, default=900.0)
    args = parser.parse_args(argv)
    spec = json.loads(Path(args.config).read_text(encoding="utf-8"))
    rows = [row_from_reference(saved_reference(spec, "shortest_time__forward"), "time", "最小时间 Jt = Tf", args.count),
            row_from_reference(saved_reference(spec, "height_integral__forward"), "height", "最小高度变化 Jh", args.count)]
    meta = None
    if args.solve_snap:
        duration = args.snap_duration or rows[0]["tf_s"]
        row, meta = solve_min_snap(spec, "shortest_time__forward", duration,
                                   max_iter=args.max_iter, max_wall_s=args.max_wall_s)
        rows.append(row)
        out_json = Path(args.output).parent / f"{Path(args.output).stem}_min_snap.json"
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"snap solve: status={meta['status']} success={meta['success']} iters={meta['iterations']} "
              f"wall={meta['wall_s']:.1f}s viol={meta['max_constraint_violation']:.2e}")
        print(f"Js start={meta['js_start']:.1f} final={meta['js_final']:.1f} m2/s7 -> {out_json}")
    for row in rows:
        print(f"{row['key']:6s} Tf={row['tf_s']:.6f}s  Jh={row['jh_m2s']:.3f}  Js={row['js_m2_s7']:.1f}  "
              f"end x={row['x_end']:.3f} m  end H={row['h_end']:.3f} m")
    print(draw(rows, args.output, meta).resolve())
    if args.poses:
        print(draw_poses(rows, Path(args.output).with_name(Path(args.output).stem + "_poses")).resolve())
    if args.poses_3d:
        print(draw_poses_3d(rows, Path(args.output).with_name(Path(args.output).stem + "_poses3d"), icon_half_span_pt=args.icon_pt).resolve())


if __name__ == "__main__":
    main()
