"""Hover-landing silhouette and figures."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import struct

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

def draw(times, table, trace, outline, target, output, *, scale=6.0, meta_text=""):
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
