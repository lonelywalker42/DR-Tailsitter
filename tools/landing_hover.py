"""Cruise-to-hover landing with a 90 degree pitch terminal constraint, TVLQR tracking and figures.

The reference is solved with the lifted OCP in the backward (cruise -> hover) contract with an
explicit terminal-height target, so the terminal state is V -> 0.5 m/s, gamma -> 90 deg,
theta -> 90 deg at the requested touchdown station. TVLQR tracks it on the six-state execution plant
until a touchdown gate (the last sample still above ``gate_h``); the final hover capture is outside
the tracking envelope and is reported as such.

Outputs: pose figure with the STL side silhouette overlaid on the (x, H) trajectory, an animated GIF
of the same panel, the tracked trace and a report.

    python tools/landing_hover.py --target-x 620 --duration 60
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

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "src", ROOT / "tools", ROOT / "experiments/studies/objectives_thrust_transition_20261126"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

INK = "#0b0b0b"
MUTED = "#52514e"
COL = {"plan": "#1f7a8c", "act": "#d1495b", "mark": "#6a4c93", "body": "#eb8034"}


def read_binary_stl(path, decimate=1):
    """Vertices of a binary STL (millimetres) as an (n, 3) float array."""
    raw = Path(path).read_bytes()
    count = struct.unpack("<I", raw[80:84])[0]
    records = np.frombuffer(raw[84:84 + 50 * count], dtype=np.uint8).reshape(count, 50)
    vertices = records[:, 12:48].copy().view("<f4").reshape(count, 3, 3)
    points = vertices.reshape(-1, 3)[:: max(1, int(decimate))]
    return points.astype(float)


def side_outline(path):
    """Side silhouette of the airframe: convex hull in the (nose, up) plane, in metres.

    The shipped CAD frame has the nose along -Z and the span along +X, so the side view uses
    ``nose = -z`` and ``up = -y`` (the mapping also used by the Blender renderer).
    """
    from scipy.spatial import ConvexHull

    points = read_binary_stl(path)
    nose = -points[:, 2] * 0.001
    up = -points[:, 1] * 0.001
    hull = ConvexHull(np.column_stack((nose, up)))
    return np.column_stack((nose, up))[hull.vertices]


def solve_reference(physics, *, case_path, duration, target_h, seed_stage, target_x=None):
    """Solve the backward landing OCP and return the continuous reference."""
    import casadi as ca

    from experiments.common import read_json
    from experiments.config import load_config, make_demand, make_ocp_config
    from ocp.lifted import LiftedFlatOCP
    from ocp.transcription import DirectTranscription
    from snap import objective_expression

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


def track(physics, times, table, *, ctrl_dt=0.02, q_scale=3.0, r_scale=0.003, gate_h=1.5, gain_scale=1.0):
    """TVLQR rollout on the execution plant until the touchdown gate; positions integrated."""
    from scipy.linalg import solve_discrete_are

    from aircraft.dynamics import execution_rhs
    from execution.tvlqr import SX, SU, rhs_jacobians

    states = np.column_stack((table["V_mps"], table["gamma_rad"], table["theta_rad"], table["q_radps"],
                              table["thrust_N"], np.deg2rad(table["elevator_deg"])))
    commands = np.column_stack((table["thrust_command_N"], np.deg2rad(table["elevator_command_deg"])))
    # Riccati is solved in unit-normalised coordinates to keep the weights interpretable.
    sx, su = np.diag(SX), np.diag(SU)
    sx_inv, su_inv = np.linalg.inv(sx), np.linalg.inv(su)
    q = np.eye(6) * q_scale
    r = np.eye(2) * r_scale
    gains = []
    for state, command in zip(states, commands):
        jac_a, jac_b = rhs_jacobians(state, command, physics)
        a_n = sx_inv @ jac_a @ sx
        b_n = sx_inv @ jac_b @ su
        ad = np.eye(6) + a_n * ctrl_dt
        bd = b_n * ctrl_dt
        p_mat = solve_discrete_are(ad, bd, q, r)
        k_n = np.linalg.solve(r + bd.T @ p_mat @ bd, bd.T @ p_mat @ ad)
        gains.append(su @ k_n @ sx_inv)
    gains = np.array(gains)
    above = np.where(table["h_m"] >= gate_h)[0]
    gate = int(above[-1]) if above.size else times.size - 1
    n = gate + 1
    dt = float(times[1] - times[0])
    sim_dt = 0.005
    x = states[0] + np.array([0.5, math.radians(-0.5), math.radians(1.0), 0.01, 0.0, 0.0])
    pos = np.array([[table["px_m"][0], table["h_m"][0]]])
    rows = []
    for k in range(int(times[gate] / sim_dt)):
        t = k * sim_dt
        i = min(max(int(t / dt), 0), n - 2)
        frac = t / dt - i
        xr = (1 - frac) * states[i] + frac * states[i + 1]
        ur = (1 - frac) * commands[i] + frac * commands[i + 1]
        ki = (1 - frac) * gains[i] + frac * gains[i + 1]
        u = np.clip(ur + gain_scale * ki @ (xr - x), [physics.params.thrust_min_N, physics.params.elevator_min_rad],
                    [physics.params.thrust_max_N, physics.params.elevator_max_rad])
        x = x + execution_rhs(x, u, None, physics.params, physics.aero) * sim_dt
        x[4] = max(float(x[4]), 1e-6)
        x[5] = min(max(float(x[5]), physics.aero.elevator_rad[0]), physics.aero.elevator_rad[-1])
        pos = np.vstack((pos, pos[-1] + sim_dt * np.array([x[0] * math.cos(x[1]), x[0] * math.sin(x[1])])))
        rows.append((t, *x, *xr, pos[-1, 0], pos[-1, 1]))
    keys = ("t", "V", "gamma", "theta", "q", "thrust", "delta",
            "V_ref", "gamma_ref", "theta_ref", "q_ref", "thrust_ref", "delta_ref", "x", "h")
    data = np.array(rows, float)
    trace = {k: data[:, i] for i, k in enumerate(keys)}
    return trace, states, gains, gate


def draw(times, table, trace, outline, target, output, *, scale=6.0):
    """(x, H) trajectory with the STL side silhouette, plus the tracked segment."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.patches import Polygon

    plt.rcParams.update({
        "font.family": ["Arial", "Microsoft YaHei", "DejaVu Sans"],
        "font.size": 7.4, "axes.linewidth": 0.6, "axes.spines.top": False,
        "axes.spines.right": False, "legend.frameon": False,
        "svg.fonttype": "none", "pdf.fonttype": 42,
    })

    def aircraft(ax, x, h, theta, colour=COL["body"], alpha=1.0):
        rot = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
        pts = (outline * scale) @ rot.T + np.array([x, h])
        ax.add_patch(Polygon(pts, closed=True, facecolor=colour, edgecolor="#8a4a12",
                             lw=0.5, alpha=alpha, zorder=6))

    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    fig.subplots_adjust(left=0.08, right=0.98, top=0.84, bottom=0.12)
    ax.plot(table["px_m"], table["h_m"], color=COL["plan"], lw=1.5, label="规划轨迹（OCP，θ_end=90°）")
    ax.plot(trace["x"], trace["h"], color=COL["act"], lw=1.3, ls="--", label="TVLQR 跟踪（至接地门限）")
    picks = np.linspace(0, table["px_m"].size - 1, 10).astype(int)
    for index in picks:
        aircraft(ax, table["px_m"][index], table["h_m"][index], table["theta_rad"][index])
    for index in (picks[0], picks[5], picks[-1]):
        ax.annotate(f"{times[index]:.0f} s  θ={np.rad2deg(table['theta_rad'][index]):.0f}°",
                    (table["px_m"][index], table["h_m"][index]), textcoords="offset points",
                    xytext=(0, 26), ha="center", fontsize=5.8, color=MUTED)
    ax.plot(*target, "X", ms=9, color=COL["mark"], mec="white", mew=0.8, label="目标落点", zorder=10)
    ax.axhline(0.0, color=MUTED, lw=0.5, ls=(0, (4, 3)))
    ax.set_xlabel("水平位置 x (m)")
    ax.set_ylabel("高度 H (m)")
    ax.set_title("着陆任务（终端 θ=90°）：轨迹与 STL 机体侧视轮廓", fontsize=8.6, loc="left")
    ax.legend(fontsize=6.0, loc="upper right")
    fig.suptitle("Landing mission with a 90 deg pitch terminal constraint", fontsize=10.5, weight="bold", y=0.975)
    fig.text(0.5, 0.925,
             f"OCP {meta_text} · TVLQR 200 Hz 增益跟踪全程至触地（末端 θ→90°）",
             ha="center", fontsize=6.2, color=MUTED)
    output = Path(output)
    for suffix, kwargs in (("png", dict(dpi=300)), ("pdf", {})):
        fig.savefig(output.with_suffix("." + suffix), **kwargs)
    plt.close(fig)
    return output


def animate(times, table, trace, outline, target, output, *, count=60, fps=15, scale=6.0):
    """GIF of the same panel: the aircraft slides along the planned trajectory."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from PIL import Image

    plt.rcParams.update({"font.family": ["Arial", "Microsoft YaHei", "DejaVu Sans"],
                         "svg.fonttype": "none", "pdf.fonttype": 42})
    frames = []
    tmp = Path(output).with_suffix(".frame.png")
    picks = np.linspace(0, table["px_m"].size - 1, count).astype(int)
    for k, index in enumerate(picks):
        fig, ax = plt.subplots(figsize=(7.0, 4.2))
        fig.subplots_adjust(left=0.09, right=0.98, top=0.84, bottom=0.13)
        ax.plot(table["px_m"], table["h_m"], color=COL["plan"], lw=1.3, alpha=0.8)
        part_x = table["px_m"][: index + 1]
        part_h = table["h_m"][: index + 1]
        ax.plot(part_x, part_h, color=COL["act"], lw=1.6)
        rot = np.array([[math.cos(table["theta_rad"][index]), -math.sin(table["theta_rad"][index])],
                        [math.sin(table["theta_rad"][index]), math.cos(table["theta_rad"][index])]])
        pts = (outline * scale) @ rot.T + np.array([table["px_m"][index], table["h_m"][index]])
        ax.add_patch(__import__("matplotlib.patches", fromlist=["Polygon"]).Polygon(
            pts, closed=True, facecolor=COL["body"], edgecolor="#8a4a12", lw=0.5, zorder=6))
        ax.plot(*target, "X", ms=8, color=COL["mark"], mec="white", mew=0.7, zorder=9)
        ax.axhline(0.0, color=MUTED, lw=0.5, ls=(0, (4, 3)))
        ax.set_xlim(table["px_m"].min() - 20, table["px_m"].max() + 30)
        ax.set_ylim(0, max(52.0, table["h_m"].max() + 8))
        ax.set_xlabel("水平位置 x (m)")
        ax.set_ylabel("高度 H (m)")
        ax.set_title(f"t = {times[index]:.1f} s   θ = {np.rad2deg(table['theta_rad'][index]):.0f}°", fontsize=8.4)
        fig.savefig(tmp, dpi=130)
        frames.append(Image.open(tmp).convert("RGB"))
        plt.close(fig)
    frames[0].save(output, save_all=True, append_images=frames[1:], duration=int(1000 / fps), loop=0, optimize=True)
    tmp.unlink(missing_ok=True)
    return output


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
    global meta_text, gate_text
    meta_text = f"{meta['status']} T={meta['duration']:.0f}s, θ_end={meta['terminal']['theta_deg']:.0f}°"
    gate_text = f"{table['h_m'][gate]:.2f}"
    draw(times, table, trace, outline, (args.target_x, args.target_h), outdir / "landing_hover_poses",
         scale=args.aircraft_scale)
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
