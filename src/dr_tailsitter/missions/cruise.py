"""Reduced-order five-leg cruise kinematics and reference trim queries."""
from __future__ import annotations

import math
import numpy as np

G = 9.81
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
