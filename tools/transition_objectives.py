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

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "src", ROOT / "tools", ROOT / "experiments",
             ROOT / "experiments/studies/objectives_thrust_transition_20261126"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from experiments.common import read_json  # noqa: E402
from reference.objectives import reference_height_integral  # noqa: E402

INK = "#0b0b0b"
MUTED = "#52514e"
OBJ_COLOR = {"time": "#d1495b", "height": "#1f7a8c", "snap": "#6a4c93"}
TIME_COLOR = {"time": "#d1495b", "height": "#1f7a8c", "snap": "#6a4c93"}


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
    from ocp.lifted import LiftedFlatOCP
    from snap import objective_expression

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
    from ocp.transcription import DirectTranscription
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


def draw_poses(rows, output, count=7):
    """Trajectory with aircraft attitude glyphs at evenly spaced phases (pentagon-script analogue)."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.patches import Polygon

    plt.rcParams.update({
        "font.family": ["Arial", "Microsoft YaHei", "DejaVu Sans"],
        "font.size": 7.2,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    })
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.6))
    fig.subplots_adjust(left=0.085, right=0.975, top=0.885, bottom=0.095, wspace=0.24, hspace=0.34)
    flat = [ax for ax in axes.ravel()[:3]]
    for ax, row in zip(flat, rows):
        key = row["key"]
        color = OBJ_COLOR[key]
        ax.plot(row["x"], row["h"], color=color, lw=1.3, alpha=0.55, zorder=2)
        indices = np.linspace(0, len(row["times"]) - 1, count).astype(int)
        span = max(np.ptp(row["x"]), np.ptp(row["h"]))
        length = max(1.2, 0.11 * span)
        for rank, index in enumerate(indices):
            theta = float(row["theta"][index])
            cx, ch = float(row["x"][index]), float(row["h"][index])
            ux, uh = math.cos(theta), math.sin(theta)
            vx, vh = -math.sin(theta), math.cos(theta)
            body = np.array([[-0.95, 0.0], [0.95, 0.0]]) * length
            wing = np.array([[0.10, -0.62], [0.10, 0.62]]) * length
            tail = np.array([[-0.92, -0.34], [-0.92, 0.34]]) * length
            for segment in (body, wing, tail):
                px = cx + segment[:, 0] * ux + segment[:, 1] * vx
                ph = ch + segment[:, 0] * uh + segment[:, 1] * vh
                ax.plot(px, ph, color=color, lw=1.5, solid_capstyle="round", zorder=4)
                ax.plot(px, ph, color="white", lw=3.0, solid_capstyle="round", zorder=3, alpha=0.9)
            ax.plot(cx, ch, marker="o", ms=1.8, color=color, zorder=5)
            if rank in (0, count - 1) or rank % 2 == 0:
                ax.annotate(f"{row['times'][index]:.2f}s", (cx, ch), textcoords="offset points",
                            xytext=(0, 9), ha="center", fontsize=5.4, color=MUTED)
        pad_x = max(1.0, 0.10 * np.ptp(row["x"]))
        pad_h = max(0.5, 0.45 * np.ptp(row["h"]))
        ax.set_xlim(row["x"].min() - pad_x, row["x"].max() + pad_x)
        ax.set_ylim(row["h"].min() - pad_h, row["h"].max() + pad_h)
        ax.set_xlabel("水平位置 x (m)", fontsize=6.8)
        ax.set_ylabel("高度 H (m)", fontsize=6.8)
        ax.set_title(f"{row['label']}   Tf={row['tf_s']:.3f} s", fontsize=7.4, color=color, loc="left")
        ax.plot(row["x"][0], row["h"][0], "o", ms=4.4, mfc="white", mec=color, mew=1.2, zorder=6)
        ax.plot(row["x"][-1], row["h"][-1], "s", ms=4.6, mfc=color, mec="white", mew=0.5, zorder=6)

    ax_t = axes[1, 1]
    for row in rows:
        ax_t.plot(row["times"], np.rad2deg(row["theta"]), color=OBJ_COLOR[row["key"]], lw=1.3,
                  label=row["key"])
    ax_t.set_xlabel("时间 t (s)", fontsize=6.8)
    ax_t.set_ylabel(r"俯仰姿态 $\theta$ (°)", fontsize=6.8)
    ax_t.set_title("姿态角历史", fontsize=7.4, loc="left")
    ax_t.legend(fontsize=5.8, loc="best")
    fig.suptitle("位置轨迹与机体姿态同框", fontsize=10.5, weight="bold", y=0.972)
    fig.text(0.5, 0.936, "80 N 前向 · 每个姿态符号沿轨迹等相位放置；箭头方向为飞行方向",
             ha="center", fontsize=6.6, color=MUTED)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    for suffix, kwargs in (("png", dict(dpi=300)), ("pdf", {}), ("svg", {})):
        fig.savefig(output.with_suffix("." + suffix), **kwargs)
    plt.close(fig)
    return output


# Airframe capsule layout follows the SkywalkerX8_GNC replay helper (see THIRD_PARTY_NOTICES.md)
# (aircraft_body): fuselage, two main wings and the green/red wingtip references, in body FLU metres.
AIRFRAME_GEOMS = (
    ("-11 0 0 13 0 0", 1.8, (0.98, 0.50, 0.16, 1.0)),
    ("5 0 0 -6 25.2 0", 1.8, (0.98, 0.50, 0.16, 1.0)),
    ("5 0 0 -6 -25.2 0", 1.8, (0.98, 0.50, 0.16, 1.0)),
    ("-4 24 0 -6 25.2 0", 1.5, (0.14, 0.60, 0.35, 1.0)),
    ("-4 -24 0 -6 -25.2 0", 1.5, (0.67, 0.15, 0.13, 1.0)),
)
AIRFRAME_SPAN_M = 50.4


def pitch_matrix(theta_rad):
    """Body FLU -> world rotation for a pitch theta: +x nose, +y left, +z up."""
    c, s = math.cos(theta_rad), math.sin(theta_rad)
    return np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])


def _aircraft_icon(ax, centre, rotation, direction, half_span_pt, colours):
    """Constant-size airframe icon in screen space, oriented along the projected body axis."""
    from matplotlib.offsetbox import AnnotationBbox, DrawingArea
    from matplotlib.lines import Line2D
    import numpy as np

    origin, nose_colour, green, red = colours
    d = direction / max(float(np.linalg.norm(direction)), 1e-12)
    lateral = np.array([-d[1], d[0]])
    size = 3.0 * half_span_pt
    icon = DrawingArea(size, size, clip=False)
    mid = np.array([size / 2.0, size / 2.0])
    def stroke(p0, p1, colour, width, zorder=6):
        icon.add_artist(Line2D([p0[0], p1[0]], [p0[1], p1[1]], color=colour, lw=width,
                               solid_capstyle="round", zorder=zorder))
    body = np.array([-1.05, 1.15]) * half_span_pt
    wing_x, wing_y = 0.10 * half_span_pt, 1.0 * half_span_pt
    stroke(mid + body[0] * d, mid + body[1] * d, nose_colour, 2.0)
    stroke(mid + wing_x * d + wing_y * lateral, mid + wing_x * d - wing_y * lateral, nose_colour, 1.7)
    stroke(mid + wing_x * d + wing_y * lateral, mid + (wing_x - 0.35 * half_span_pt) * d + 0.82 * wing_y * lateral,
           green, 1.5)
    stroke(mid + wing_x * d - wing_y * lateral, mid + (wing_x - 0.35 * half_span_pt) * d - 0.82 * wing_y * lateral,
           red, 1.5)
    return AnnotationBbox(icon, (centre[0], centre[1]), frameon=False, pad=0,
                          annotation_clip=False, zorder=10)


def draw_poses_3d(rows, output, count=7, icon_half_span_pt=4.6):
    """3D (x, y=0, altitude) trajectories with the original Skywalker airframe in screen space.

    The airframe follows ``replay_mujoco.aircraft_body`` (fuselage, main wing, green/red wingtip
    references) but is drawn as a constant-size screen icon; y and altitude visual scales are
    exaggerated independently from x so the 20 m transition reads clearly.
    """
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.colors import Normalize
    from mpl_toolkits.mplot3d import proj3d
    from mpl_toolkits.mplot3d.art3d import Line3DCollection

    plt.rcParams.update({
        "font.family": ["Arial", "Microsoft YaHei", "DejaVu Sans"],
        "font.size": 7.0,
        "axes.linewidth": 0.6,
        "legend.frameon": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    })
    colours = ("#f08029", "#f08029", "#239959", "#ab2621")
    fig = plt.figure(figsize=(7.2, 5.8))
    grid = fig.add_gridspec(2, 2, left=0.02, right=0.98, top=0.880, bottom=0.075,
                            wspace=0.06, hspace=0.10)
    axes = [fig.add_subplot(grid[0, 0], projection="3d", computed_zorder=False),
            fig.add_subplot(grid[0, 1], projection="3d", computed_zorder=False),
            fig.add_subplot(grid[1, 0], projection="3d", computed_zorder=False)]
    ax_t = fig.add_subplot(grid[1, 1])
    speeds = np.concatenate([r["speed"] for r in rows])
    norm = Normalize(float(speeds.min()), float(speeds.max()))
    cmap = plt.get_cmap("turbo")
    track = None
    for ax, row in zip(axes, rows):
        position = np.column_stack((row["x"], np.zeros_like(row["x"]), row["h"]))
        span_x = float(np.ptp(position[:, 0])) or 1.0
        span_z = float(np.ptp(position[:, 2])) or 1.0
        depth = 0.12 * span_x
        pad_x = max(0.8, 0.10 * span_x)
        pad_z = max(0.4, 0.30 * span_z)
        ax.set(xlim=(position[:, 0].min() - pad_x, position[:, 0].max() + pad_x),
               ylim=(-depth, depth),
               zlim=(position[:, 2].min() - pad_z, position[:, 2].max() + pad_z),
               xlabel="东向 x (m)", ylabel="北向 y (m)", zlabel="高度 z (m)")
        z_ratio = min(1.0, max(0.40, 3.4 * span_z / span_x))
        ax.set_box_aspect((1.0, 0.62, z_ratio), zoom=1.02)
        ax.set_proj_type("ortho")
        ax.view_init(elev=22, azim=-64)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.pane.set_facecolor((0.97, 0.98, 0.99, 1.0))
            axis.pane.set_edgecolor("#dcdcdc")
        ax.tick_params(labelsize=5.8, pad=0)
        ax.set_title(f"{row['label']}   Tf={row['tf_s']:.3f} s", fontsize=7.2, loc="left",
                     color=OBJ_COLOR[row["key"]])
        segments = np.stack((position[:-1], position[1:]), axis=1)
        track = Line3DCollection(segments, cmap=cmap, norm=norm, linewidths=2.0)
        track.set_array(0.5 * (row["speed"][:-1] + row["speed"][1:]))
        ax.add_collection3d(track)
        ax.plot(*position[0], marker="o", ms=3.2, mfc="white", mec=OBJ_COLOR[row["key"]], mew=1.0, zorder=9)
        indices = np.linspace(0, len(row["times"]) - 1, count).astype(int)
        for index in indices:
            centre = position[index]
            rotation = pitch_matrix(float(row["theta"][index]))
            tail = centre + rotation @ np.array([0.06 * span_x, 0.0, 0.0])
            a = proj3d.proj_transform(*centre, ax.get_proj())
            b = proj3d.proj_transform(*tail, ax.get_proj())
            direction = np.array([b[0] - a[0], b[1] - a[1]])
            if not np.all(np.isfinite(direction)) or np.linalg.norm(direction) <= 0:
                continue
            ax.add_artist(_aircraft_icon(ax, (a[0], a[1]), rotation, direction, icon_half_span_pt, colours))

    cax = fig.add_axes((0.36, 0.897, 0.28, 0.011))
    bar = fig.colorbar(track, cax=cax, orientation="horizontal")
    bar.set_label("空速 V (m/s)", fontsize=6.4, labelpad=2)
    bar.ax.tick_params(labelsize=5.6, length=2.2, pad=1)

    for row in rows:
        ax_t.plot(row["times"], np.rad2deg(row["theta"]), color=OBJ_COLOR[row["key"]], lw=1.2, label=row["key"])
    ax_t.set_xlabel("时间 t (s)", fontsize=6.6)
    ax_t.set_ylabel("俯仰姿态 (\u00b0)", fontsize=6.6)
    ax_t.set_title("姿态角历史", fontsize=7.2, loc="left")
    ax_t.legend(fontsize=5.6, loc="best")
    ax_t.tick_params(labelsize=6.0)

    fig.suptitle("过渡轨迹与机体姿态（三维，y\u22610，纵向放大）", fontsize=10, weight="bold", y=0.970)
    fig.text(0.5, 0.936, "80 N 前向 \u00b7 机体为原脚本 Skywalker X8 简化几何的恒定尺寸图标",
             ha="center", fontsize=6.2, color=MUTED)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    for suffix, kwargs in (("png", dict(dpi=300)), ("pdf", {}), ("svg", {})):
        fig.savefig(output.with_suffix("." + suffix), **kwargs)
    plt.close(fig)
    return output


def draw(rows, output, min_snap=None):
    """Render the comparison figure and write PNG/PDF/SVG next to ``output``."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.colors import Normalize

    plt.rcParams.update({
        "font.family": ["Arial", "Microsoft YaHei", "DejaVu Sans"],
        "font.size": 7.2,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    })
    names = [(row["key"], row["label"], row) for row in rows]
    fig = plt.figure(figsize=(7.4, 5.8))
    grid = fig.add_gridspec(2, 3, height_ratios=(1.0, 0.92), left=0.075, right=0.985,
                            top=0.855, bottom=0.095, wspace=0.30, hspace=0.42)
    speeds = np.concatenate([r["speed"] for _, _, r in names])
    norm = Normalize(float(speeds.min()), float(speeds.max()))
    cmap = plt.get_cmap("Blues")
    track = None
    for column, (key, label, row) in enumerate(names):
        ax = fig.add_subplot(grid[0, column])
        points = np.column_stack((row["x"], row["h"]))
        track = LineCollection(np.stack((points[:-1], points[1:]), axis=1), cmap=cmap, norm=norm, linewidths=2.2)
        track.set_array(0.5 * (row["speed"][:-1] + row["speed"][1:]))
        ax.add_collection(track)
        pad_x = max(1.0, 0.08 * np.ptp(row["x"]))
        pad_h = max(0.6, 0.35 * np.ptp(row["h"]))
        ax.set_xlim(row["x"].min() - pad_x, row["x"].max() + pad_x)
        ax.set_ylim(row["h"].min() - pad_h, row["h"].max() + pad_h)
        ax.plot(row["x"][0], row["h"][0], "o", ms=4.6, mfc="white", mec=OBJ_COLOR[key], mew=1.2, zorder=5)
        ax.plot(row["x"][-1], row["h"][-1], "s", ms=4.8, mfc=OBJ_COLOR[key], mec="white", mew=0.5, zorder=5)
        ax.annotate(f"H={row['h_end']:.1f} m", (row["x"][-1], row["h"][-1]),
                    textcoords="offset points", xytext=(5, 5), fontsize=6.0)
        ax.set_xlabel("水平位置 x (m)", fontsize=6.8)
        if column == 0:
            ax.set_ylabel("高度 H (m)", fontsize=6.8)
        ax.set_title(label, fontsize=7.6, color=OBJ_COLOR[key], loc="left")
        ax.text(0.03, 0.05, f"Tf={row['tf_s']:.3f} s\nJh={row['jh_m2s']:.2f}\nJs={row['js_m2_s7']:.0f}",
                transform=ax.transAxes, fontsize=5.8, va="bottom",
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#d9d9d9", lw=0.4))
    cax = fig.add_axes((0.32, 0.845, 0.36, 0.013))
    bar = fig.colorbar(track, cax=cax, orientation="horizontal")
    bar.set_label("空速 V (m/s)", fontsize=6.6, labelpad=2)
    bar.ax.tick_params(labelsize=5.8, length=2.5, pad=1)

    ax_v = fig.add_subplot(grid[1, 0])
    ax_g = ax_v.twinx()
    for key, _label, row in names:
        ax_v.plot(row["times"], row["speed"], color=OBJ_COLOR[key], lw=1.3)
        ax_g.plot(row["times"], row["gamma"], color=OBJ_COLOR[key], lw=0.9, ls="--", alpha=0.8)
    ax_v.set_xlabel("时间 t (s)", fontsize=6.8)
    ax_v.set_ylabel("空速 V (m/s)", fontsize=6.8)
    ax_g.set_ylabel("γ (°)", fontsize=6.8)
    ax_v.set_title("V(t) 与 γ(t)", fontsize=7.6, loc="left")
    handles = [plt.Line2D([], [], color=OBJ_COLOR[k], lw=1.3, label=k) for k, _, _ in names]
    handles.append(plt.Line2D([], [], color=MUTED, lw=0.9, ls="--", label="γ"))
    ax_v.legend(handles=handles, fontsize=5.8, loc="best", ncol=2, handlelength=1.3)

    ax_s = fig.add_subplot(grid[1, 1])
    for key, _label, row in names:
        ax_s.semilogy(row["times"], np.maximum(row["snap"], 1e-6), color=OBJ_COLOR[key], lw=1.2)
    ax_s.set_xlabel("时间 t (s)", fontsize=6.8)
    ax_s.set_ylabel(r"$|r^{(4)}|$ (m/s$^4$)", fontsize=6.8)
    ax_s.set_title("位置 snap 强度", fontsize=7.6, loc="left")

    ax_c = fig.add_subplot(grid[1, 2])
    labels = [f"{k}" for k, _, _ in names]
    values = [r["js_m2_s7"] for _, _, r in names]
    ax_c.bar(range(len(values)), values, color=[OBJ_COLOR[k] for k, _, _ in names], width=0.62)
    ax_c.set_xticks(range(len(values)), labels, fontsize=6.4)
    ax_c.set_ylabel(r"$J_s$ (m$^2$/s$^7$)", fontsize=6.8)
    ax_c.set_title("Js 代价对比", fontsize=7.6, loc="left")
    for index, value in enumerate(values):
        ax_c.annotate(f"{value:.0f}", (index, value), textcoords="offset points", xytext=(0, 3),
                      ha="center", fontsize=5.8)

    fig.suptitle("Transition objectives: minimum time / minimum height change / fixed-duration minimum snap", fontsize=10, weight="bold", y=0.972)
    note = "80 N 前向 · snap 为固定 Tf 的局部候选（solver 成功 ≠ 完整验收）"
    if min_snap is not None:
        note += f" · Tf={min_snap['duration_s']:.3f} s, viol={min_snap['max_constraint_violation']:.1e}"
    fig.text(0.5, 0.936, note, ha="center", fontsize=6.6, color=MUTED)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    for suffix, kwargs in (("png", dict(dpi=300)), ("pdf", {}), ("svg", {})):
        fig.savefig(output.with_suffix("." + suffix), **kwargs)
    plt.close(fig)
    return output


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
