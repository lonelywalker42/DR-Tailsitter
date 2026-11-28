"""Reduced-order five-leg cruise closed loop for the tailsitter (guidance + coordinated-turn kinematics).

Why reduced order: the repository plant state is (V, gamma, theta, q, T, delta_e) with a single pitch
surface and longitudinal aerodynamics only (cL/cD/cm/cz). A five-leg course needs heading and bank, so
lateral motion is modelled here as a bank-limited coordinated turn and the longitudinal quantities
(speed, altitude) follow first-order loops. Thrust, pitch and elevator limits are read from the
repository trim tables at the commanded speed, so the envelope is the aircraft's, the dynamics are not.

    python tools/pentagon_cruise.py --output results/cruise/pentagon_20261128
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

G = 9.81
INK = "#0b0b0b"
MUTED = "#52514e"
COL = {"path": "#1f7a8c", "way": "#d1495b", "bank": "#6a4c93", "alt": "#2a78d6"}

WAYPOINTS_ENU = np.array([
    [0.0, 0.0, 100.0],
    [540.0, 0.0, 100.0],
    [870.0, 450.0, 104.0],
    [480.0, 810.0, 108.0],
    [-90.0, 480.0, 104.0],
    [0.0, 0.0, 100.0],
], dtype=float)   # five legs (X8 pentagon shape scaled to a 18 m/s tailsitter), closed to the start


def wrap_pi(angle):
    """Wrap an angle to (-pi, pi]."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def physics_adapter(thrust_max_n=80.0):
    from experiments.config import make_physics

    model = json.loads((ROOT / "configs/tasks/transition_shortest_time.json").read_text(encoding="utf-8"))
    model.setdefault("physics", {})
    model["physics"] = {**model["physics"], "thrust_max_N": float(thrust_max_n)}
    return make_physics(ROOT, model)


def trim_point(physics, speed, gamma=0.0, nx=0.0, nz=1.0):
    """Level-flight trim at the commanded speed, from the repository inverse tables."""
    query = physics.constant((float(speed), float(gamma)), (float(nx), float(nz)))
    out = dict(speed=speed, feasible=bool(query.feasible), model_valid=bool(query.model_valid))
    result = query.result
    if result is not None:
        for name in ("thrust_N", "elevator_deg", "theta_rad", "alpha_rad", "thrust_command_N"):
            value = getattr(result, name, None)
            if value is not None:
                out[name] = float(value)
    return out


def unit2(vector):
    """Unit vector of a 2-vector."""
    norm = float(np.hypot(*vector))
    return np.asarray(vector, float) / max(norm, 1e-12)


def build_path(waypoints, radius):
    """Straight legs joined by constant-radius fillets (same idea as the X8 waypoint fillets)."""
    points = np.asarray(waypoints, float)
    segments, corners = [], []
    cursor = points[0, :2].copy()
    for index in range(1, len(points) - 1):
        previous, corner, following = points[index - 1, :2], points[index, :2], points[index + 1, :2]
        incoming, outgoing = unit2(corner - previous), unit2(following - corner)
        cross = incoming[0] * outgoing[1] - incoming[1] * outgoing[0]
        turn = math.acos(max(-1.0, min(1.0, float(incoming @ outgoing))))
        if turn < 1e-3:
            continue
        tangent = radius * math.tan(turn / 2.0)
        entry = corner - incoming * tangent
        exit_point = corner + outgoing * tangent
        sign = 1.0 if cross > 0 else -1.0
        centre = entry + sign * radius * np.array([-incoming[1], incoming[0]])
        if float(np.linalg.norm(entry - cursor)) > 1e-6:
            segments.append(dict(kind="line", start=cursor, end=entry, unit=unit2(entry - cursor),
                                 length=float(np.linalg.norm(entry - cursor))))
        start_angle = math.atan2(*(entry - centre)[::-1])
        end_angle = math.atan2(*(exit_point - centre)[::-1])
        segments.append(dict(kind="arc", centre=centre, radius=radius, sign=sign,
                             start_angle=start_angle, end_angle=end_angle, turn=turn,
                             entry=entry, exit=exit_point))
        corners.append(dict(waypoint=index, entry=entry, exit=exit_point, centre=centre, sign=sign))
        cursor = exit_point
    last = points[-1, :2]
    if float(np.linalg.norm(last - cursor)) > 1e-6:
        segments.append(dict(kind="line", start=cursor, end=last, unit=unit2(last - cursor),
                             length=float(np.linalg.norm(last - cursor))))
    return segments, corners


def follow_segment(segment, position, speed):
    """Course command and signed cross-track error for one line or fillet-arc segment."""
    if segment["kind"] == "line":
        offset = np.array(position[:2]) - segment["start"]
        along = float(offset @ segment["unit"])
        cross = float(offset @ np.array([-segment["unit"][1], segment["unit"][0]]))
        base = math.atan2(segment["unit"][1], segment["unit"][0])
        correction = float(np.clip(math.atan2(0.9 * cross, max(speed, 1.0)), -math.radians(40), math.radians(40)))
        return base - correction, cross, along, segment["length"]
    radial = np.array(position[:2]) - segment["centre"]
    distance = float(np.linalg.norm(radial))
    angle = math.atan2(radial[1], radial[0])
    swept = wrap_pi(segment["sign"] * (angle - segment["start_angle"])) * segment["sign"]
    course = angle + segment["sign"] * math.pi / 2.0
    error = distance - segment["radius"]
    course += segment["sign"] * float(np.clip(math.atan2(1.2 * error, max(speed, 1.0)),
                                              -math.radians(30), math.radians(30)))
    return wrap_pi(course), error, swept, segment["turn"]


def simulate(speed_cmd=18.0, bank_max_deg=25.0, dt=0.02, duration=320.0, waypoints=WAYPOINTS_ENU,
             radius_factor=1.15):
    """Closed-loop run over the filleted five-leg course; returns the trace dictionary."""
    bank_max = math.radians(bank_max_deg)
    turn_radius = radius_factor * speed_cmd ** 2 / (G * math.tan(bank_max))
    segments, corners = build_path(waypoints, turn_radius)
    start = waypoints[0]
    course = math.atan2(waypoints[1][1] - start[1], waypoints[1][0] - start[0])
    state = np.array([start[0], start[1], start[2], speed_cmd, course, 0.0, 0.0])
    index = 0
    rows, turns = [], []
    finished = None
    for step in range(int(round(duration / dt))):
        segment = segments[index]
        course_cmd, cross, along, length = follow_segment(segment, state[:3], state[3])
        altitude_cmd = float(waypoints[min(index + 1, len(waypoints) - 1)][2])
        error = wrap_pi(course_cmd - state[4])
        phi_cmd = float(np.clip(math.atan(state[3] * 1.8 * error / G), -bank_max, bank_max))
        gamma_cmd = float(np.clip((altitude_cmd - state[2]) / 8.0 / max(state[3], 1.0),
                                  -math.radians(6.0), math.radians(6.0)))
        x0 = state
        k1 = rhs(x0, speed_cmd=speed_cmd, phi_cmd=phi_cmd, gamma_cmd=gamma_cmd)
        k2 = rhs(x0 + 0.5 * dt * k1, speed_cmd=speed_cmd, phi_cmd=phi_cmd, gamma_cmd=gamma_cmd)
        k3 = rhs(x0 + 0.5 * dt * k2, speed_cmd=speed_cmd, phi_cmd=phi_cmd, gamma_cmd=gamma_cmd)
        k4 = rhs(x0 + dt * k3, speed_cmd=speed_cmd, phi_cmd=phi_cmd, gamma_cmd=gamma_cmd)
        state = x0 + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
        rows.append((step * dt, *state, course_cmd, altitude_cmd, cross, index, phi_cmd, error))
        if along >= length:
            if segment["kind"] == "arc":
                turns.append(dict(time=(step + 1) * dt, segment=index, radius=segment["radius"]))
            index += 1
            if index >= len(segments):
                finished = (step + 1) * dt
                break
    data = np.array(rows, dtype=float)
    keys = ("time", "x", "y", "z", "speed", "course", "gamma", "bank", "course_cmd", "altitude_cmd",
            "cross_track", "segment", "bank_cmd", "course_error")
    return dict(trace={k: data[:, i] for i, k in enumerate(keys)}, turns=turns,
                turn_radius=turn_radius, waypoints=waypoints, speed_cmd=speed_cmd,
                bank_max_deg=bank_max_deg, lap_time_s=finished, legs_completed=len(corners),
                segments=len(segments))


def rhs(state, *, speed_cmd, phi_cmd, gamma_cmd):
    """Kinematic coordinated turn with first-order bank / speed / flight-path-angle lag."""
    x, y, z, speed, course, gamma, bank = state
    return np.array([
        speed * math.cos(gamma) * math.cos(course),
        speed * math.cos(gamma) * math.sin(course),
        speed * math.sin(gamma),
        (speed_cmd - speed) / 2.0,
        G * math.tan(bank) / max(speed, 1.0),
        (gamma_cmd - gamma) / 1.5,
        (phi_cmd - bank) / 0.6,
    ])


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
