"""Cruise-to-touchdown precision landing in the longitudinal plane, tracked with TVLQR.

The reference is a smooth cruise -> shallow-descent approach that brings the vehicle to a designated
ground point: speed 20 -> 16 m/s, flight-path angle 0 -> -4 deg, altitude H0 -> H_td. The reference is
built with the same flat mapping as the transition tools (complete inverse), so the state/command
history is derivative-consistent. A discrete TVLQR about that reference tracks it on the six-state
execution plant; positions are integrated from the actual speed and flight-path angle.

The model has no lateral aerodynamics and no vertical-hover capability inside its alpha domain
(H = 90 deg would need alpha near 180 deg), so the touchdown is a shallow forward landing, not a
vertical hover capture. See docs/limitations.md.

    python tools/landing_mission.py --target-x 700
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "src", ROOT / "tools"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

INK = "#0b0b0b"
MUTED = "#52514e"
COL = {"ref": "#1f7a8c", "act": "#d1495b", "mark": "#6a4c93"}


def smoothstep(x):
    x = np.clip(np.asarray(x, float), 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def derivatives(x, tau):
    """First three time derivatives of ``s(t/tau)`` for s = 3x^2 - 2x^3."""
    xr = np.clip(np.asarray(x, float) / tau, 0.0, 1.0)
    d1 = (6.0 * xr - 6.0 * xr ** 2) / tau
    d2 = (6.0 - 12.0 * xr) / tau ** 2
    d3 = np.full_like(xr, -12.0) / tau ** 3
    outside = np.asarray(x, float) >= tau
    for arr in (d1, d2, d3):
        arr[outside] = 0.0
    return d1, d2, d3


def build_profile(duration, *, v0=20.0, v1=16.0, gamma1_deg=-4.0, h0=50.0, count=1201):
    """Flat outputs (V, gamma) and their derivatives plus integrated position along the ramp."""
    g = 9.81
    times = np.linspace(0.0, duration, count)
    tau_v, tau_g = 0.30 * duration, 0.45 * duration
    v = v0 + (v1 - v0) * smoothstep(times / tau_v)
    gamma = math.radians(gamma1_deg) * smoothstep(times / tau_g)
    vd1, vd2, vd3 = derivatives(times, tau_v)
    gd1, gd2, gd3 = derivatives(times, tau_g)
    vd1, vd2, vd3 = (v1 - v0) * vd1, (v1 - v0) * vd2, (v1 - v0) * vd3
    gd1, gd2, gd3 = math.radians(gamma1_deg) * gd1, math.radians(gamma1_deg) * gd2, math.radians(gamma1_deg) * gd3
    nx, jx, kx = vd1 / g, vd2 / g, vd3 / g
    nz = v * gd1 / g
    jz = (vd1 * gd1 + v * gd2) / g
    kz = (vd2 * gd1 + 2.0 * vd1 * gd2 + v * gd3) / g
    dt = times[1] - times[0]
    px = np.concatenate(([0.0], np.cumsum((v * np.cos(gamma))[:-1] * dt)))
    h = h0 + np.concatenate(([0.0], np.cumsum((v * np.sin(gamma))[:-1] * dt)))
    z = np.column_stack((px, h, v, gamma, nx, nz, jx, jz, kx, kz))
    ell = np.zeros((times.size, 2))
    return times, z, ell


def solve_duration(physics, *, h_target, h0, v0, v1, gamma1_deg, count=401):
    """Bisection on the reference duration so that the integrated altitude reaches ``h_target``."""
    lo, hi = 8.0, 150.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        _, z, _ = build_profile(mid, v0=v0, v1=v1, gamma1_deg=gamma1_deg, h0=h0, count=count)
        if z[-1, 1] > h_target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def build_reference(physics, duration, *, v0, v1, gamma1_deg, h0, target_x, h_target, count=1201):
    """Continuous reference with complete inverse, shifted so the touchdown hits ``target_x``."""
    from reference.path import build_reference_path

    times, z, ell = build_profile(duration, v0=v0, v1=v1, gamma1_deg=gamma1_deg, h0=h0, count=count)
    shift_x = float(target_x) - float(z[-1, 0])
    z = z.copy()
    z[:, 0] = z[:, 0] + shift_x
    h0_shift = float(h_target) - float(z[-1, 1])
    z[:, 1] = z[:, 1] + h0_shift
    reference = build_reference_path(times, z, ell, physics, direction="forward",
                                     planner_status="landing_reference", evaluate_inverse=True)
    return reference, times


def landing_table(reference, times):
    """Nominal execution states/commands from the continuous reference."""
    samples = reference.samples_at_times(times, include_inverse=True)
    keys = ("V_mps", "gamma_rad", "theta_rad", "q_radps", "thrust_N", "elevator_deg",
            "thrust_command_N", "elevator_command_deg", "px_m", "h_m")
    table = {k: np.array([s.get(k, np.nan) for s in samples], float) for k in keys}
    bad = np.zeros(times.size, bool)
    for key in keys:
        bad |= ~np.isfinite(table[key])
    bad |= table["thrust_N"] <= 0.0
    if not times.size:
        raise ValueError("landing reference has no samples")
    if bad.all():
        statuses = sorted({str(sample.get("inverse_status", "unknown")) for sample in samples})
        raise ValueError(
            f"landing reference has no valid inverse samples ({times.size} samples; "
            f"inverse statuses: {', '.join(statuses)}). Check the model configuration "
            "and install the opt extra if the implicit kernel is enabled."
        )
    if bad.any():
        good = ~bad
        for key in keys:
            table[key][bad] = np.interp(times[bad], times[good], table[key][good])
    states = np.column_stack((table["V_mps"], table["gamma_rad"], table["theta_rad"], table["q_radps"],
                              table["thrust_N"], np.deg2rad(table["elevator_deg"])))
    commands = np.column_stack((table["thrust_command_N"], np.deg2rad(table["elevator_command_deg"])))
    return table, states, commands, int(bad.sum())


def tvlqr_gains(physics, states, commands, *, ctrl_dt=0.02, q_scale=1.0, r_scale=0.01):
    """Discrete Riccati gains about the nominal trajectory (unit-normalised weights)."""
    from scipy.linalg import solve_discrete_are
    from execution.tvlqr import SX, SU, rhs_jacobians

    q = np.diag(1.0 / SX ** 2) * q_scale
    r = np.diag(1.0 / SU ** 2) * r_scale
    gains = []
    for state, command in zip(states, commands):
        jac_a, jac_b = rhs_jacobians(state, command, physics)
        ad = np.eye(6) + jac_a * ctrl_dt
        bd = jac_b * ctrl_dt
        p_mat = solve_discrete_are(ad, bd, q, r)
        gains.append(np.linalg.solve(r + bd.T @ p_mat @ bd, bd.T @ p_mat @ ad))
    return np.array(gains)


def rollout(physics, times, states, commands, gains, *, perturbation, start_xy, sim_dt=0.005):
    """Feedforward + TVLQR feedback on the execution plant, with kinematic position integration."""
    from aircraft.dynamics import execution_rhs

    n = times.size
    dt = float(times[1] - times[0])
    x = states[0] + np.asarray(perturbation, float)
    position = np.array([list(start_xy)], float)
    rows = []
    for k in range(int(times[-1] / sim_dt)):
        t = k * sim_dt
        i = min(max(int(t / dt), 0), n - 2)
        frac = t / dt - i
        xr = (1 - frac) * states[i] + frac * states[i + 1]
        ur = (1 - frac) * commands[i] + frac * commands[i + 1]
        ki = (1 - frac) * gains[i] + frac * gains[i + 1]
        u = ur + ki @ (xr - x)
        u = np.clip(u, [physics.params.thrust_min_N, physics.params.elevator_min_rad],
                    [physics.params.thrust_max_N, physics.params.elevator_max_rad])
        x = x + execution_rhs(x, u, None, physics.params, physics.aero) * sim_dt
        x[4] = max(float(x[4]), 1e-6)
        x[5] = min(max(float(x[5]), physics.aero.elevator_rad[0]), physics.aero.elevator_rad[-1])
        position = np.vstack((position, position[-1] + sim_dt * np.array(
            [x[0] * math.cos(x[1]), x[0] * math.sin(x[1])])))
        rows.append((t, *x, *u, *xr, *ur, position[-1, 0], position[-1, 1]))
    keys = ("t", "V", "gamma", "theta", "q", "thrust", "delta", "thrust_cmd", "delta_cmd",
            "V_ref", "gamma_ref", "theta_ref", "q_ref", "thrust_ref", "delta_ref",
            "ur_thrust", "ur_delta", "x", "h")
    data = np.array(rows, float)
    trace = {k: data[:, i] for i, k in enumerate(keys)}
    return trace


def draw(reference_table, trace, landing_xy, output):
    """Three panels: planned trajectory with attitudes, tracking histories, actual trajectory."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.colors import Normalize
    from matplotlib.offsetbox import AnnotationBbox, DrawingArea
    from matplotlib.lines import Line2D

    plt.rcParams.update({
        "font.family": ["Arial", "Microsoft YaHei", "DejaVu Sans"],
        "font.size": 7.0, "axes.linewidth": 0.6, "axes.spines.top": False,
        "axes.spines.right": False, "legend.frameon": False,
        "svg.fonttype": "none", "pdf.fonttype": 42,
    })

    def glyph(ax, x, h, theta, color, half=5.0):
        direction = np.array([math.cos(theta), math.sin(theta)])
        lateral = np.array([-direction[1], direction[0]])
        size = 3.0 * half
        icon = DrawingArea(size, size, clip=False)
        mid = np.array([size / 2, size / 2])

        def seg(p0, p1, colour, width):
            icon.add_artist(Line2D([p0[0], p1[0]], [p0[1], p1[1]], color=colour, lw=width, solid_capstyle="round"))

        seg(mid - 1.05 * half * direction, mid + 1.15 * half * direction, "#f08029", 1.8)
        seg(mid + 0.10 * half * direction - 0.9 * half * lateral, mid + 0.10 * half * direction + 0.9 * half * lateral,
            "#f08029", 1.5)
        ax.add_artist(AnnotationBbox(icon, (x, h), frameon=False, pad=0, annotation_clip=False, zorder=8))

    fig = plt.figure(figsize=(7.4, 6.8))
    grid = fig.add_gridspec(2, 2, left=0.075, right=0.98, top=0.865, bottom=0.08, wspace=0.26, hspace=0.44)

    ax_plan = fig.add_subplot(grid[0, 0])
    ref_x, ref_h, ref_theta = reference_table["px_m"], reference_table["h_m"], reference_table["theta_rad"]
    ax_plan.plot(ref_x, ref_h, color=COL["ref"], lw=1.4, label="规划轨迹")
    for index in np.linspace(0, ref_x.size - 1, 12).astype(int):
        glyph(ax_plan, float(ref_x[index]), float(ref_h[index]), float(ref_theta[index]), COL["ref"])
    ax_plan.axhline(0.0, color=MUTED, lw=0.5, ls=(0, (4, 3)))
    ax_plan.plot(*landing_xy, "X", ms=7, color=COL["mark"], mec="white", mew=0.7, label="目标落点")
    ax_plan.set_xlabel("水平位置 x (m)")
    ax_plan.set_ylabel("高度 H (m)")
    ax_plan.set_title("规划轨迹与机体姿态", fontsize=8, loc="left")
    ax_plan.legend(fontsize=5.8, loc="best")

    ax_act = fig.add_subplot(grid[0, 1])
    speeds = np.concatenate((trace["V"], trace["V_ref"]))
    norm = Normalize(float(speeds.min()), float(speeds.max()))
    points = np.column_stack((trace["x"], trace["h"]))
    line = LineCollection(np.stack((points[:-1], points[1:]), axis=1), cmap="turbo", norm=norm, linewidths=1.8)
    line.set_array(0.5 * (trace["V"][:-1] + trace["V"][1:]))
    ax_act.add_collection(line)
    ax_act.plot(ref_x, ref_h, color=COL["ref"], lw=0.8, ls="--", label="参考")
    ax_act.axhline(0.0, color=MUTED, lw=0.5, ls=(0, (4, 3)))
    ax_act.plot(*landing_xy, "X", ms=7, color=COL["mark"], mec="white", mew=0.7)
    ax_act.set_xlabel("水平位置 x (m)")
    ax_act.set_ylabel("高度 H (m)")
    ax_act.set_title("实际飞行轨迹（按空速着色）与目标落点", fontsize=8, loc="left")
    ax_act.legend(fontsize=5.8, loc="best")

    ax_trk = fig.add_subplot(grid[1, :])
    t = trace["t"]
    panels = (("V", "V_ref", "空速 V (m/s)"), ("gamma", "gamma_ref", "航迹角 γ (deg) top"),
              ("theta", "theta_ref", "俯仰 θ (deg)"), ("thrust", "thrust_ref", "推力 T (N)"),
              ("delta", "delta_ref", "升降舵 δ (deg)"))
    ax_trk.plot(t, trace["V"], color=COL["act"], lw=1.2, label="实际 V")
    ax_trk.plot(t, trace["V_ref"], color=COL["ref"], lw=0.9, ls="--", label="参考 V")
    ax_trk.plot(t, np.rad2deg(trace["gamma"]), color=COL["act"], lw=1.0, ls=":")
    ax_trk.plot(t, np.rad2deg(trace["gamma_ref"]), color=COL["ref"], lw=0.8, ls=":")
    ax_trk.plot(t, np.rad2deg(trace["theta"]), color="#6a4c93", lw=1.0)
    ax_trk.plot(t, np.rad2deg(trace["theta_ref"]), color="#6a4c93", lw=0.8, ls="--")
    ax_trk.set_xlabel("时间 t (s)")
    ax_trk.set_ylabel("V (m/s) · 角度 (deg)")
    ax_trk.set_title("跟踪状态：V、γ、θ（虚线为参考）", fontsize=8, loc="left")
    ax_trk2 = ax_trk.twinx()
    ax_trk2.plot(t, trace["thrust"], color="#d1495b", lw=0.9, alpha=0.75)
    ax_trk2.plot(t, trace["thrust_ref"], color=COL["ref"], lw=0.8, ls="--", alpha=0.75)
    ax_trk2.set_ylabel("推力 T (N)")
    ax_trk.legend(fontsize=5.6, loc="best", ncol=3)

    fig.suptitle("巡航到定点着陆：轨迹规划与 TVLQR 跟踪", fontsize=10.5, weight="bold", y=0.985)
    fig.text(0.5, 0.948, "纵向平面 · 浅下滑着陆（模型无法在 α 域内表示垂直悬停捕获）",
             ha="center", fontsize=6.4, color=MUTED)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    for suffix, kwargs in (("png", dict(dpi=300)), ("pdf", {}), ("svg", {})):
        fig.savefig(output.with_suffix("." + suffix), **kwargs)
    plt.close(fig)
    return output



def draw_attitudes(table, trace, target_xy, output):
    """Actual landing trajectory with airframe attitudes along the tracked run."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.offsetbox import AnnotationBbox, DrawingArea
    from matplotlib.lines import Line2D

    plt.rcParams.update({
        "font.family": ["Arial", "Microsoft YaHei", "DejaVu Sans"],
        "font.size": 7.4, "axes.linewidth": 0.6, "axes.spines.top": False,
        "axes.spines.right": False, "legend.frameon": False,
        "svg.fonttype": "none", "pdf.fonttype": 42,
    })

    def glyph(ax, x, h, theta, half=5.5):
        direction = np.array([math.cos(theta), math.sin(theta)])
        lateral = np.array([-direction[1], direction[0]])
        size = 3.0 * half
        icon = DrawingArea(size, size, clip=False)
        mid = np.array([size / 2, size / 2])

        def seg(p0, p1, colour, width):
            icon.add_artist(Line2D([p0[0], p1[0]], [p0[1], p1[1]], color=colour, lw=width, solid_capstyle="round"))

        seg(mid - 1.05 * half * direction, mid + 1.15 * half * direction, "#f08029", 1.9)
        seg(mid + 0.10 * half * direction - 0.95 * half * lateral,
            mid + 0.10 * half * direction + 0.95 * half * lateral, "#f08029", 1.6)
        ax.add_artist(AnnotationBbox(icon, (x, h), frameon=False, pad=0, annotation_clip=False, zorder=8))

    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    fig.subplots_adjust(left=0.075, right=0.985, top=0.86, bottom=0.13)
    ax.plot(table["px_m"], table["h_m"], color=COL["ref"], lw=1.0, ls="--", label="参考轨迹")
    ax.plot(trace["x"], trace["h"], color=COL["act"], lw=1.4, label="实际飞行轨迹")
    picks = np.linspace(0, trace["x"].size - 1, 14).astype(int)
    for index in picks:
        glyph(ax, float(trace["x"][index]), float(trace["h"][index]), float(trace["theta"][index]))
        if index in picks[[0, 7, 13]]:
            ax.annotate(f"{trace['t'][index]:.1f} s", (float(trace["x"][index]), float(trace["h"][index])),
                        textcoords="offset points", xytext=(0, 11), ha="center", fontsize=5.8, color=MUTED)
    ax.plot(*target_xy, "X", ms=9, color=COL["mark"], mec="white", mew=0.8, label="目标落点", zorder=10)
    ax.axhline(0.0, color=MUTED, lw=0.5, ls=(0, (4, 3)))
    ax.set_xlabel("水平位置 x (m)")
    ax.set_ylabel("高度 H (m)")
    ax.set_title("着陆任务：实际轨迹与飞行姿态（每 ~4 s 一个姿态）", fontsize=8.6, loc="left")
    ax.legend(fontsize=6.0, loc="upper right")
    fig.suptitle("Landing mission tracking and attitude", fontsize=10.5, weight="bold", y=0.97)
    fig.text(0.5, 0.925, "TVLQR tracked shallow descent; markers show the airframe pitch along the flown path",
             ha="center", fontsize=6.4, color=MUTED)
    output = Path(output)
    for suffix, kwargs in (("png", dict(dpi=300)), ("pdf", {}), ("svg", {})):
        fig.savefig(output.with_suffix("." + suffix), **kwargs)
    plt.close(fig)
    return output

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
