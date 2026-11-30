"""Landing figures: optimized trajectories, TVLQR tracking and a two-panel GIF.

Renders the airframe from the shipped binary STL with a fixed orthographic pose sprite (the same
camera as the 3-D panel, so body +x projects along the inertial +x axis), places those sprites at
projected 3-D anchors along each trajectory and writes the figure set used in the manuscript.

Inputs are the NPZ bundles under ``docs/data/landing_manuscript_20261129`` (or any archive with the
same keys):

    python -m dr_tailsitter landing-manuscript-figures \
        --bundle docs/data/landing_manuscript_20261129/landing_profiles_v2.npz \
        --outdir results/landing_manuscript --frames 60
"""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from mpl_toolkits.mplot3d import proj3d
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from dr_tailsitter.paths import ROOT
STL = ROOT / "assets/model/DR-Tailsitter.stl"

INK = "#1E2832"
GREY = "#75818A"
COL_PLAN = "#315B7D"
COL_FLOOR = "#2A8C82"
COL_TRACK = "#D17A32"
COL_SEED = "#9AA4AC"
BODY = "#9EADB5"

VIEW_ELEV, VIEW_AZIM = 22.0, -64.0

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "font.size": 7.4,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "savefig.facecolor": "white",
})


def load_binary_stl(path: Path) -> tuple[np.ndarray, np.ndarray, float]:
    """Triangle vertices (metres) and smoothed face normals of a binary STL."""
    raw = Path(path).read_bytes()
    count = struct.unpack("<I", raw[80:84])[0]
    records = np.frombuffer(raw[84:84 + 50 * count], dtype=np.uint8).reshape(count, 50)
    faces = records[:, 12:48].copy().view("<f4").reshape(count, 3, 3).astype(float) * 1e-3
    edge1 = faces[:, 1] - faces[:, 0]
    edge2 = faces[:, 2] - faces[:, 0]
    normals = np.cross(edge1, edge2)
    lengths = np.linalg.norm(normals, axis=1)
    keep = lengths > 1e-12
    faces, normals = faces[keep], normals[keep] / lengths[keep, None]
    radius = float(np.linalg.norm(faces.reshape(-1, 3), axis=1).max())
    return faces, normals, radius


def cad_rotation(theta: float) -> np.ndarray:
    """CAD -> inertial rotation for the shipped model (nose -z, span +x, belly +y)."""
    cad_to_body = np.array([[0.0, 0.0, -1.0],
                            [1.0, 0.0, 0.0],
                            [0.0, -1.0, 0.0]])
    body_to_world = np.diag([1.0, -1.0, -1.0])
    c, s = np.cos(theta), np.sin(theta)
    pitch = np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])
    return pitch @ body_to_world @ cad_to_body


def sprite(theta: float, faces, normals, radius, cache: dict, dpi: int = 300) -> np.ndarray:
    """Pre-render one pose in a fixed orthographic camera with the panel's view angles."""
    key = (round(float(theta), 4), dpi)
    if key in cache:
        return cache[key]
    rotation = cad_rotation(theta)
    world = faces @ rotation.T
    world_n = normals @ rotation.T
    light = np.array([-0.38, -0.56, 0.74])
    light /= np.linalg.norm(light)
    shade = 0.72 + 0.28 * np.clip(world_n @ light, 0.0, 1.0)
    base = np.asarray(mpl.colors.to_rgb(BODY))
    colors = np.column_stack((np.clip(base * shade[:, None], 0, 1), np.ones(len(world))))

    fig = Figure(figsize=(2.0, 2.0), dpi=dpi, facecolor=(1, 1, 1, 0))
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 0, 1, 1], projection="3d")
    ax.set_axis_off()
    ax.set_facecolor((1, 1, 1, 0))
    ax.add_collection3d(Poly3DCollection(world, facecolors=colors, edgecolors="none",
                                         linewidths=0, antialiased=True))
    ax.set_xlim(-radius, radius)
    ax.set_ylim(-radius, radius)
    ax.set_zlim(-radius, radius)
    ax.set_box_aspect((1, 1, 1))
    ax.set_proj_type("ortho")
    ax.view_init(elev=VIEW_ELEV, azim=VIEW_AZIM)
    canvas.draw()
    image = np.asarray(canvas.buffer_rgba()).copy()
    cache[key] = image
    fig.clear()
    return image


def axis3d(fig, position, limits):
    ax = fig.add_subplot(*position, projection="3d")
    ax.set_proj_type("ortho")
    ax.view_init(elev=VIEW_ELEV, azim=VIEW_AZIM)
    ax.set_xlim(*limits[0])
    ax.set_ylim(*limits[1])
    ax.set_zlim(*limits[2])
    ax.set_box_aspect((1.55, 0.24, 0.60))
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = False
        axis.pane.set_edgecolor("#C8D0D5")
        axis._axinfo["grid"]["linewidth"] = 0.35
        axis._axinfo["grid"]["color"] = (0.48, 0.54, 0.58, 0.22)
    ax.tick_params(labelsize=5.8, pad=0.8, length=2.0, width=0.5)
    ax.set_xlabel("Along-track x (m)", labelpad=1)
    ax.set_ylabel("Lateral y (m) (schematic)", labelpad=1)
    ax.set_zlabel("Altitude z (m)", labelpad=1)
    return ax


def draw(ax, x, h, color, *, lw=1.5, ls="-"):
    ax.plot(x, np.zeros_like(x), h, color=color, lw=lw, ls=ls, zorder=4)


def pose(ax, x, h, theta, *, faces, normals, radius, cache, zoom, span, side=1.0, offset=0.035):
    anchor = np.array([x, 0.0, h])
    shown = anchor + np.array([0.0, side * offset * span, 0.0])
    ax.plot([anchor[0], shown[0]], [anchor[1], shown[1]], [anchor[2], shown[2]],
            color="#596873", lw=0.45, alpha=0.75, ls=(0, (2.0, 1.6)), zorder=3)
    ax.scatter(*anchor, s=6, color=COL_TRACK, edgecolors="white", linewidths=0.25, zorder=5)
    image = OffsetImage(sprite(theta, faces, normals, radius, cache), zoom=zoom,
                        interpolation="lanczos", dpi_cor=True)
    px, py, _ = proj3d.proj_transform(shown[0], shown[1], shown[2], ax.get_proj())
    ax.add_artist(AnnotationBbox(image, (px, py), xycoords="data", frameon=False,
                                 box_alignment=(0.5, 0.5), annotation_clip=False, zorder=8))


def poses_along(ax, x, h, theta, *, count, **kwargs):
    idx = np.unique(np.linspace(0, len(x) - 1, count).round().astype(int))
    for n, i in enumerate(idx):
        pose(ax, x[i], h[i], theta[i], side=1.0 if n % 2 == 0 else -1.0, **kwargs)


def render_plans(data, out, mesh, *, zoom, offset):
    faces, normals, radius = mesh
    base, floor, seed = data["base_plan"], data["floor_plan"], data["floor_seed"]
    cache: dict = {}
    fig = plt.figure(figsize=(7.6, 5.4), layout="constrained")
    ax = axis3d(fig, (1, 1, 1), ((-25, 665), (-45, 45), (-22, 58)))
    span = float(max(base[:, 1].max(), floor[:, 1].max()) - min(base[:, 1].min(), floor[:, 1].min()))
    draw(ax, seed[:, 1], seed[:, 2], COL_SEED, lw=1.1, ls=(0, (4, 2)))
    draw(ax, floor[:, 1], floor[:, 2], COL_FLOOR, lw=1.6)
    draw(ax, base[:, 1], base[:, 2], COL_PLAN, lw=1.6)
    poses_along(ax, floor[:, 1], floor[:, 2], floor[:, 3], count=6, faces=faces, normals=normals,
                radius=radius, cache=cache, zoom=zoom, span=span, offset=offset)
    poses_along(ax, base[:, 1], base[:, 2], base[:, 3], count=6, faces=faces, normals=normals,
                radius=radius, cache=cache, zoom=zoom, span=span, offset=offset)
    for h, color in ((1.0, COL_PLAN), (2.0, COL_FLOOR)):
        ax.scatter([620.0], [0.0], [h], marker="*", s=60, color=color,
                   edgecolors="white", linewidths=0.4, zorder=9)
    fig.suptitle("Vertical landing: optimized position trajectories and rigid aircraft poses",
                 x=0.02, ha="left", fontsize=10.0, fontweight="bold")
    ax.set_title("STL poses are screen-sized icons (y schematic, altitude exaggerated)",
                 loc="left", fontsize=6.2, color=GREY, pad=4)
    out.mkdir(parents=True, exist_ok=True)
    for suffix, kwargs in (("png", dict(dpi=400)), ("pdf", {}), ("svg", {})):
        fig.savefig(out / f"landing_plans.{suffix}", bbox_inches="tight", **kwargs)
    plt.close(fig)
    return {"figure": "landing_plans",
            "groups": {
                "hover": {"target": [620.0, 1.0], "min_h": float(base[:, 2].min()),
                          "end_theta_deg": float(np.degrees(base[-1, 3]))},
                "floor": {"target": [620.0, 2.0], "min_h": float(floor[:, 2].min()),
                          "end_theta_deg": float(np.degrees(floor[-1, 3]))},
                "unconstrained_seed": {"target": [620.0, 2.0], "min_h": float(seed[:, 2].min())}}}


def render_tracking(data, out, mesh, *, zoom, offset):
    faces, normals, radius = mesh
    cache: dict = {}
    fig = plt.figure(figsize=(7.6, 7.4), layout="constrained")
    report = {"figure": "landing_tracking", "panels": {}}
    panels = (("hover", data["base_plan"], data["base_track"], COL_PLAN,
               "(a) Hover group (target 620 m / 1.0 m)"),
              ("floor", data["floor_plan"], data["floor_track"], COL_FLOOR,
               "(b) Floor group H >= 0 (target 620 m / 2.0 m)"))
    for i, (name, plan, track, color, title) in enumerate(panels):
        ax = axis3d(fig, (2, 1, i + 1), ((-25, 665), (-35, 35), (-22, 58)))
        draw(ax, plan[:, 1], plan[:, 2], color, lw=1.5)
        draw(ax, track[:, 1], track[:, 2], COL_TRACK, lw=1.2, ls=(0, (5, 2)))
        theta = np.interp(track[:, 0], plan[:, 0], plan[:, 3])
        span = float(plan[:, 1].max() - plan[:, 1].min())
        poses_along(ax, track[:, 1], track[:, 2], theta, count=7, faces=faces, normals=normals,
                    radius=radius, cache=cache, zoom=zoom, span=span, offset=offset)
        rx = float(np.interp(track[-1, 0], plan[:, 0], plan[:, 1]))
        rh = float(np.interp(track[-1, 0], plan[:, 0], plan[:, 2]))
        ax.scatter([rx], [0.0], [rh], marker="^", s=30, color=color,
                   edgecolors="white", linewidths=0.4, zorder=9)
        ax.scatter([track[-1, 1]], [0.0], [track[-1, 2]], marker="o", s=30, color=COL_TRACK,
                   edgecolors="white", linewidths=0.4, zorder=9)
        ax.set_title(title, loc="left", fontsize=7.4, pad=2)
        report["panels"][name] = {
            "covered_s": float(track[-1, 0]),
            "end_reference": [rx, rh],
            "end_actual": [float(track[-1, 1]), float(track[-1, 2])],
            "end_miss_m": float(np.hypot(track[-1, 1] - rx, track[-1, 2] - rh))}
    fig.suptitle("Vertical landing: TVLQR tracking of both landing groups",
                 x=0.02, ha="left", fontsize=10.0, fontweight="bold")
    fig.text(0.5, 0.006, "(b) stops at the 6 m gate: beyond the flare the archived floor reference "
                         "leaves the executable aerodynamic envelope", ha="center",
             fontsize=6.2, color=GREY)
    for suffix, kwargs in (("png", dict(dpi=400)), ("pdf", {}), ("svg", {})):
        fig.savefig(out / f"landing_tracking.{suffix}", bbox_inches="tight", **kwargs)
    plt.close(fig)
    return report


def render_animation(data, out, mesh, *, zoom, frames):
    import PIL.Image as Image

    faces, normals, radius = mesh
    panels = (("hover", data["base_plan"], data["base_track"], COL_PLAN,
               "Hover group (target 620 m / 1.0 m)"),
              ("floor", data["floor_plan"], data["floor_track"], COL_FLOOR,
               "Floor group H >= 0 (target 620 m / 2.0 m)"))
    cache: dict = {}
    span = float(max(p[1][:, 1].max() for p in panels) - min(p[1][:, 1].min() for p in panels))
    frame_dir = out / "_frames"
    frame_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for n in range(frames):
        progress = (n + 1) / frames
        fig = plt.figure(figsize=(10.6, 4.3))
        for i, (name, plan, track, color, label) in enumerate(panels):
            ax = axis3d(fig, (1, 2, i + 1), ((-25, 665), (-35, 35), (-22, 58)))
            ax.set_position([0.03 + 0.49 * i, 0.06, 0.44, 0.80])
            t_end = progress * float(track[-1, 0])
            upto = max(int(np.searchsorted(track[:, 0], t_end)), 2)
            draw(ax, plan[:, 1], plan[:, 2], color, lw=1.0, ls=(0, (4, 2)))
            draw(ax, track[:upto, 1], track[:upto, 2], COL_TRACK, lw=1.5)
            theta = float(np.interp(track[upto - 1, 0], plan[:, 0], plan[:, 3]))
            pose(ax, track[upto - 1, 1], track[upto - 1, 2], theta, faces=faces, normals=normals,
                 radius=radius, cache=cache, zoom=zoom * 1.5, span=span, side=0.0, offset=0.0)
            ax.set_title(f"{label}\nt = {track[upto - 1, 0]:5.1f} s   "
                         f"x = {track[upto - 1, 1]:6.1f} m   H = {track[upto - 1, 2]:5.2f} m   "
                         f"theta = {np.degrees(theta):5.1f} deg", loc="left", fontsize=6.4)
        fig.suptitle("TVLQR landing: hover group (left) and floor-constrained group (right)",
                     x=0.02, ha="left", fontsize=9.0, fontweight="bold")
        path = frame_dir / f"frame_{n:03d}.png"
        fig.savefig(path, dpi=100)
        plt.close(fig)
        paths.append(path)
    gif = out / "landing_groups.gif"
    images = [Image.open(p).convert("P", palette=Image.ADAPTIVE) for p in paths]
    images[0].save(gif, save_all=True, append_images=images[1:], duration=120, loop=0, optimize=True)
    return {"gif": str(gif), "frames": frames, "size_bytes": int(gif.stat().st_size)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bundle", type=Path,
                        default=ROOT / "docs/data/landing_manuscript_20261129/landing_profiles_v2.npz")
    parser.add_argument("--stl", type=Path, default=STL)
    parser.add_argument("--outdir", type=Path, default=ROOT / "results/landing_manuscript")
    parser.add_argument("--icon-zoom", type=float, default=0.085)
    parser.add_argument("--offset-frac", type=float, default=0.035)
    parser.add_argument("--frames", type=int, default=60)
    args = parser.parse_args(argv)

    mesh = load_binary_stl(args.stl)
    data = {k: np.asarray(v, dtype=float) for k, v in np.load(args.bundle).items()}
    out = Path(args.outdir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    meta = {"inputs": {"bundle": str(args.bundle), "stl": str(args.stl)},
            "plans": render_plans(data, out, mesh, zoom=args.icon_zoom, offset=args.offset_frac),
            "tracking": render_tracking(data, out, mesh, zoom=args.icon_zoom, offset=args.offset_frac),
            "animation": render_animation(data, out, mesh, zoom=args.icon_zoom, frames=args.frames)}
    (out / "landing_figures_report.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps(meta["tracking"]["panels"], indent=1))


if __name__ == "__main__":
    main()
