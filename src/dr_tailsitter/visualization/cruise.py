"""Five-leg cruise figures."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

INK = "#0b0b0b"
MUTED = "#52514e"
COL = {"path": "#1f7a8c", "way": "#d1495b", "bank": "#6a4c93", "alt": "#2a78d6"}

def _aircraft_icon(ax, centre, direction, lateral=None, half_span_pt=5.0):
    """Constant-size airframe icon pointing along the projected body axis."""
    from matplotlib.offsetbox import AnnotationBbox, DrawingArea
    from matplotlib.lines import Line2D

    d = direction / max(float(np.linalg.norm(direction)), 1e-12)
    if lateral is None:
        lateral = np.array([-d[1], d[0]])
    else:
        lateral = lateral / max(float(np.linalg.norm(lateral)), 1e-12)
    size = 3.0 * half_span_pt
    icon = DrawingArea(size, size, clip=False)
    mid = np.array([size / 2.0, size / 2.0])

    def stroke(p0, p1, colour, width):
        icon.add_artist(Line2D([p0[0], p1[0]], [p0[1], p1[1]], color=colour, lw=width, solid_capstyle="round"))

    body = np.array([-1.05, 1.15]) * half_span_pt
    wing_x, wing_y = 0.10 * half_span_pt, 1.0 * half_span_pt
    stroke(mid + body[0] * d, mid + body[1] * d, "#f08029", 2.0)
    stroke(mid + wing_x * d + wing_y * lateral, mid + wing_x * d - wing_y * lateral, "#f08029", 1.7)
    stroke(mid + wing_x * d + wing_y * lateral, mid + (wing_x - 0.35 * half_span_pt) * d + 0.82 * wing_y * lateral,
           "#239959", 1.5)
    stroke(mid + wing_x * d - wing_y * lateral, mid + (wing_x - 0.35 * half_span_pt) * d - 0.82 * wing_y * lateral,
           "#ab2621", 1.5)
    return AnnotationBbox(icon, (centre[0], centre[1]), frameon=False, pad=0, annotation_clip=False, zorder=10)


def figures(run, output, trim=None):
    """3D course with airframe glyphs, top view and closed-loop histories."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.colors import Normalize
    from mpl_toolkits.mplot3d import proj3d
    from mpl_toolkits.mplot3d.art3d import Line3DCollection

    plt.rcParams.update({
        "font.family": ["Arial", "Microsoft YaHei", "DejaVu Sans"],
        "font.size": 7.2, "axes.linewidth": 0.6, "axes.spines.top": False,
        "axes.spines.right": False, "legend.frameon": False, "svg.fonttype": "none", "pdf.fonttype": 42,
    })
    trace, waypoints = run["trace"], run["waypoints"]
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(7.4, 5.8))
    grid = fig.add_gridspec(2, 2, left=0.075, right=0.975, top=0.845, bottom=0.085,
                            wspace=0.28, hspace=0.42)
    ax3 = fig.add_subplot(grid[0, :], projection="3d", computed_zorder=False)
    position = np.column_stack((trace["x"], trace["y"], trace["z"]))
    segments = np.stack((position[:-1], position[1:]), axis=1)
    norm = Normalize(float(trace["speed"].min()), float(trace["speed"].max()))
    track = Line3DCollection(segments, cmap="turbo", norm=norm, linewidths=1.6)
    track.set_array(0.5 * (trace["speed"][:-1] + trace["speed"][1:]))
    ax3.add_collection3d(track)
    ax3.plot(waypoints[:, 0], waypoints[:, 1], waypoints[:, 2], "s", ms=4.0, mfc="white",
             mec=COL["way"], mew=1.1, zorder=9)
    for index, point in enumerate(waypoints[:-1]):
        ax3.text(point[0], point[1], point[2] + 3.0, f"W{index + 1}", fontsize=6.2, color=COL["way"])
    span = max(np.ptp(position[:, 0]), np.ptp(position[:, 1]))
    ax3.set_box_aspect((1.0, 0.62, 0.55), zoom=1.0)
    ax3.set_proj_type("ortho")
    ax3.view_init(elev=28, azim=-58)
    for axis in (ax3.xaxis, ax3.yaxis, ax3.zaxis):
        axis.pane.set_facecolor((0.97, 0.98, 0.99, 1.0))
        axis.pane.set_edgecolor("#dcdcdc")
    ax3.tick_params(labelsize=5.8, pad=0)
    ax3.set_xlabel("东向 x (m)", fontsize=6.6)
    ax3.set_ylabel("北向 y (m)", fontsize=6.6)
    ax3.set_zlabel("高度 z (m)", fontsize=6.6)
    ax3.set_title("五边航线闭环巡航（降阶：协调转弯运动学 + 本机配平包线）", fontsize=8.6, loc="left")
    picks = np.linspace(0, len(trace["time"]) - 1, 14).astype(int)
    for index in picks:
        centre = position[index]
        heading = float(trace["course"][index])
        bank = float(trace["bank"][index])
        pitch = float(trace["gamma"][index]) + math.radians(4.0)
        nose = np.array([math.cos(heading) * math.cos(pitch), math.sin(heading) * math.cos(pitch), math.sin(pitch)])
        wing = np.array([-math.sin(heading) * math.cos(bank), math.cos(heading) * math.cos(bank), math.sin(bank)])
        scale = 12.0
        a = proj3d.proj_transform(*centre, ax3.get_proj())
        b = proj3d.proj_transform(*(centre + nose * scale), ax3.get_proj())
        c = proj3d.proj_transform(*(centre + wing * scale), ax3.get_proj())
        direction = np.array([b[0] - a[0], b[1] - a[1]])
        lateral = np.array([c[0] - a[0], c[1] - a[1]])
        if np.linalg.norm(direction) > 0 and np.linalg.norm(lateral) > 0:
            ax3.add_artist(_aircraft_icon(ax3, (a[0], a[1]), direction, lateral, 5.0))
    cax = fig.add_axes((0.34, 0.897, 0.32, 0.011))
    bar = fig.colorbar(track, cax=cax, orientation="horizontal")
    bar.set_label("空速 V (m/s)", fontsize=6.4, labelpad=2)
    bar.ax.tick_params(labelsize=5.6, length=2.2, pad=1)

    ax_top = fig.add_subplot(grid[1, 0])
    colour = np.abs(trace["cross_track"])
    line = LineCollection(np.stack((position[:-1, :2], position[1:, :2]), axis=1), cmap="magma_r",
                          norm=Normalize(0.0, max(float(colour.max()), 1.0)), linewidths=2.0)
    line.set_array(0.5 * (colour[:-1] + colour[1:]))
    ax_top.add_collection(line)
    ax_top.plot(waypoints[:, 0], waypoints[:, 1], "o--", color=COL["way"], lw=0.8, ms=3.0)
    ax_top.set_aspect("equal", adjustable="datalim")
    ax_top.set_xlabel("东向 x (m)", fontsize=6.6)
    ax_top.set_ylabel("北向 y (m)", fontsize=6.6)
    ax_top.set_title("俯视：横向误差着色的实际航迹", fontsize=7.6, loc="left")

    ax_hist = fig.add_subplot(grid[1, 1])
    ax_hist.plot(trace["time"], np.rad2deg(trace["bank"]), color=COL["bank"], lw=1.2, label="横滚 φ (°)")
    ax_hist.plot(trace["time"], np.rad2deg(trace["course_error"]), color=COL["way"], lw=0.9, ls="--",
                 label="航向误差 (°)")
    ax_hist.axhline(0.0, color=MUTED, lw=0.4)
    ax_hist.set_xlabel("时间 t (s)", fontsize=6.6)
    ax_hist.set_ylabel("角度 (°)", fontsize=6.6)
    ax_hist.set_title("横滚与航向跟踪", fontsize=7.6, loc="left")
    ax_hist.legend(fontsize=5.8, loc="best", ncol=2)
    ax_hist2 = ax_hist.twinx()
    ax_hist2.plot(trace["time"], trace["speed"], color=COL["alt"], lw=0.9, alpha=0.75)
    ax_hist2.set_ylabel("空速 V (m/s)", fontsize=6.4)

    fig.suptitle("尾座式五边航线闭环巡航（降阶）", fontsize=10.5, weight="bold", y=0.985)
    subtitle = (f"巡航 {run['speed_cmd']:.1f} m/s · 横滚限 {run['bank_max_deg']:.0f}° · "
                f"转弯半径 {run['turn_radius']:.1f} m · 航段数 {len(run['waypoints']) - 1}")
    if trim is not None:
        subtitle += f" · 配平 T={trim.get('thrust_N', float('nan')):.1f} N, θ={math.degrees(trim.get('theta_rad', 0.0)):.1f}°"
    fig.text(0.5, 0.949, subtitle, ha="center", fontsize=6.4, color=MUTED)
    for suffix, kwargs in (("png", dict(dpi=300)), ("pdf", {}), ("svg", {})):
        fig.savefig(output.with_suffix("." + suffix), **kwargs)
    plt.close(fig)
    return output
