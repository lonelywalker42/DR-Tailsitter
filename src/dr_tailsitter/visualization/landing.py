"""Shallow-descent landing figures."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

INK = "#0b0b0b"
MUTED = "#52514e"
COL = {"ref": "#1f7a8c", "act": "#d1495b", "mark": "#6a4c93"}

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
