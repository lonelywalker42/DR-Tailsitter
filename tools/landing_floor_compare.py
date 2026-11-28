"""Compare the hover-landing plan with and without an H > 0 floor.

Both plans use the backward (cruise -> hover) contract with a 90 deg pitch terminal constraint and a
terminal height target. The unconstrained plan dips well below ground on its descent; the floor plan
enforces ``height >= --floor-h`` at every height node (continuation is used from the unconstrained
seed because the direct solve is locally infeasible).

    python tools/landing_floor_compare.py
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "src", ROOT / "experiments/studies/objectives_thrust_transition_20261126"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

COL = {"base": "#d1495b", "floor": "#1f7a8c", "ground": "#52514e"}
CASE = ROOT / "docs/data/reference_ocp/20261102-sampled-bounds-80N/backward_Jt_T0_6.json"


def solve(physics, *, floor, target_h, q0, duration=60.0):
    """Solve one landing plan; ``floor=None`` leaves the height bounds off."""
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
    cfg = replace(make_ocp_config(data), direction=case["case"]["direction"], objective_kind="shortest_time",
                  spline_intervals=int(stage["intervals"]), fixed_transition_time_s=duration,
                  initial_time_s=duration, tf_min_s=0.1, tf_max_s=240.0, initial_height_m=50.0,
                  terminal_height_target_m=target_h, enforce_height_bounds=floor is not None,
                  minimum_height_m=(20.0 if floor is None else floor), maximum_climb_m=None,
                  enforce_terminal_height=True, dense_physical_grid_count=8 * int(stage["intervals"]) + 1, **over)
    opt = LiftedFlatOCP(physics, cfg, thrust_floor_N=1e-6, elevator_kink_width=2.5e-4)
    js, _jh = objective_expression(opt)
    alpha0 = opt.alpha_guess(q0)
    raw = ca.Function("js", [opt._nlp["x"]], [js])
    f0 = float(raw(np.r_[q0[:2 * opt.nf], q0[2 * opt.nf], alpha0]))
    opt._nlp = dict(opt._nlp, f=js / max(abs(f0), 5.0))
    opt.lbx[2 * opt.nf] = opt.ubx[2 * opt.nf] = duration / 10.0
    out = opt.solve(q0, alpha0=alpha0, hessian="exact", max_iter=2000, max_wall_time=1800, tol=2e-8)
    return out, cfg, data


def reference_table(physics, cfg, data, q):
    """Continuous reference arrays for one solved plan."""
    from experiments.config import make_demand
    from ocp.transcription import DirectTranscription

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


def draw(times, base, floor_tab, target, output):
    """Two-panel comparison: trajectories and altitude/pitch histories."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    plt.rcParams.update({"font.family": ["Arial", "Microsoft YaHei", "DejaVu Sans"],
                         "font.size": 7.4, "axes.linewidth": 0.6, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False,
                         "svg.fonttype": "none", "pdf.fonttype": 42})
    fig, (ax_path, ax_hist) = plt.subplots(1, 2, figsize=(9.2, 3.9), gridspec_kw={"width_ratios": [1.25, 1.0]})
    fig.subplots_adjust(left=0.065, right=0.98, top=0.82, bottom=0.14, wspace=0.26)
    for table, name, colour in ((base, "无高度约束", COL["base"]), (floor_tab, f"高度约束 H≥{target['floor']:g} m", COL["floor"])):
        ax_path.plot(table["px_m"], table["h_m"], color=colour, lw=1.5, label=name)
        index = int(np.argmin(table["h_m"]))
        ax_path.plot(table["px_m"][index], table["h_m"][index], "v", ms=5.5, color=colour,
                     mec="white", mew=0.6, zorder=8)
        ax_hist.plot(times, table["h_m"], color=colour, lw=1.4, label=name)
    ax_path.plot(*target["xy"], "X", ms=8, color="#6a4c93", mec="white", mew=0.7, label="目标落点", zorder=9)
    ax_path.axhline(0.0, color=COL["ground"], lw=0.7, ls=(0, (4, 3)))
    ax_path.set_xlabel("水平位置 x (m)")
    ax_path.set_ylabel("高度 H (m)")
    ax_path.set_title("轨迹与最低点", fontsize=8.4, loc="left")
    ax_path.legend(fontsize=6.2, loc="lower left")
    ax_hist.axhline(0.0, color=COL["ground"], lw=0.7, ls=(0, (4, 3)))
    ax_hist.set_xlabel("时间 t (s)")
    ax_hist.set_ylabel("高度 H (m)")
    ax_hist.set_title("高度历程", fontsize=8.4, loc="left")
    ax_hist.legend(fontsize=6.2, loc="upper right")
    ax_hist2 = ax_hist.twinx()
    for table, colour in ((base, COL["base"]), (floor_tab, COL["floor"])):
        ax_hist2.plot(times, np.rad2deg(table["theta_rad"]), color=colour, lw=0.9, ls="--", alpha=0.7)
    ax_hist2.set_ylabel("俯仰 θ (°，虚线)")
    fig.suptitle("着陆轨迹对比：无高度约束 vs H>0 约束", fontsize=10.5, weight="bold", y=0.96)
    fig.text(0.5, 0.905, "两种方案共用 backward 契约与 θ_end=90° 终端约束；三角标记为各自最低点",
             ha="center", fontsize=6.4, color="#52514e")
    output = Path(output)
    for suffix, kwargs in (("png", dict(dpi=300)), ("pdf", {})):
        fig.savefig(output.with_suffix("." + suffix), **kwargs)
    plt.close(fig)
    return output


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
