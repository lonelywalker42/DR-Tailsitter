"""Blender scene and animation for the vertical landing mission.

Builds one Blender scene per landing group (hover and floor-constrained), renders the airframe
flying the closed-loop trace over a ground plane with the touchdown pad marked, then composes
per-group GIFs and a side-by-side GIF for the two groups.

    python tools/landing_vertical_scene.py \
        --bundle docs/data/landing_manuscript_20261129/landing_profiles_v2.npz \
        --outdir results/landing_vertical_blender --frames 36

The Blender side is the shared renderer ``tools/blender_render_scene.py``; pass ``--no-render`` to
only write the scene JSON files.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BLENDER_SCRIPT = ROOT / "tools/blender_render_scene.py"
STL = ROOT / "assets/model/DR-Tailsitter.stl"

GROUPS = (
    ("hover", "base_plan", "base_track", 620.0, 1.0, "Hover landing (target 620 m / 1.0 m)"),
    ("floor", "floor_plan", "floor_track", 620.0, 2.0, "Floor landing H>=0 (target 620 m / 2.0 m)"),
)


def find_blender(explicit: str | None) -> Path:
    import os
    import shutil

    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    if os.environ.get("BLENDER_EXE"):
        candidates.append(Path(os.environ["BLENDER_EXE"]))
    for base in (Path(r"C:\Program Files\Blender Foundation"), Path(r"C:\Program Files")):
        if base.exists():
            candidates.extend(sorted(base.glob("Blender*/blender.exe")))
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    found = shutil.which("blender")
    if found:
        return Path(found)
    raise FileNotFoundError("Blender executable not found; pass --blender or set BLENDER_EXE")


def sample_frames(plan: np.ndarray, track: np.ndarray, count: int) -> list[dict]:
    """Even time sampling of the flown trace with the reference pitch interpolated."""
    times = np.linspace(track[0, 0], track[-1, 0], count)
    frames = []
    for t in times:
        x = float(np.interp(t, track[:, 0], track[:, 1]))
        z = float(np.interp(t, track[:, 0], track[:, 2]))
        theta = float(np.interp(t, plan[:, 0], plan[:, 3]))
        frames.append({"x": x, "z": z, "theta": theta})
    return frames


def build_scene(plan: np.ndarray, track: np.ndarray, *, target: float, target_h: float,
                frames: int, width: int, height: int, airframe_scale: float,
                plan_label: str) -> dict:
    step = max(1, len(track) // 400)
    trail = [[float(x), float(z)] for x, z in track[::step, 1:3]]
    step_plan = max(1, len(plan) // 400)
    reference = [[float(x), float(z)] for x, z in plan[::step_plan, 1:3]]
    stills = sample_frames(plan, track, 5)
    stills.append({"x": float(plan[-1, 1]), "z": float(plan[-1, 2]),
                   "theta": float(plan[-1, 3])})
    return {
        "trajectory": trail,
        "trail2": reference,
        "trail_scale": 18.0,
        "trail2_scale": 24.0,
        "ground_size": 1600.0,
        "target": [target, target_h],
        "target_radius": 25.0,
        "airframe": str(STL),
        "airframe_scale": airframe_scale,
        "nose_axis": "cad",
        "camera": "fixed",
        "frames": sample_frames(plan, track, frames),
        "stills": stills,
        "width": width,
        "height": height,
        "label": plan_label,
    }


def render_group(scene: dict, outdir: Path, blender: Path) -> dict:
    outdir.mkdir(parents=True, exist_ok=True)
    scene_path = outdir / "scene.json"
    scene_path.write_text(json.dumps(scene, indent=1), encoding="utf-8")
    log_path = outdir / "blender.log"
    with log_path.open("w", encoding="utf-8") as log:
        completed = subprocess.run(
            [str(blender), "-b", "--factory-startup", "-P", str(BLENDER_SCRIPT),
             "--", str(scene_path), str(outdir)],
            stdout=log, stderr=subprocess.STDOUT, timeout=3600)
    text = log_path.read_text(encoding="utf-8", errors="replace")
    if completed.returncode != 0 or "BLENDER_OK" not in text:
        raise SystemExit(f"Blender render failed (exit {completed.returncode}); log: {log_path}")
    frames = sorted((outdir / "frames").glob("frame_*.png"))
    return {"frames": len(frames), "log": str(log_path), "scene": str(scene_path)}


def compose_gif(frame_dirs: list[list[Path]], out: Path, fps: float, duration_ms: int) -> dict:
    import PIL.Image as Image

    columns = []
    for paths in frame_dirs:
        columns.append([Image.open(p).convert("RGB") for p in paths])
    count = min(len(column) for column in columns)
    merged = []
    for index in range(count):
        tiles = [column[index] for column in columns]
        width = sum(tile.width for tile in tiles)
        height = max(tile.height for tile in tiles)
        canvas = Image.new("RGB", (width, height), (255, 255, 255))
        offset = 0
        for tile in tiles:
            canvas.paste(tile, (offset, 0))
            offset += tile.width
        merged.append(canvas.convert("P", palette=Image.ADAPTIVE))
    out.parent.mkdir(parents=True, exist_ok=True)
    merged[0].save(out, save_all=True, append_images=merged[1:], duration=duration_ms,
                   loop=0, optimize=True)
    return {"gif": str(out), "frames": count, "fps": fps, "size_bytes": int(out.stat().st_size)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bundle", type=Path,
                        default=ROOT / "docs/data/landing_manuscript_20261129/landing_profiles_v2.npz")
    parser.add_argument("--outdir", type=Path, default=ROOT / "results/landing_vertical_blender")
    parser.add_argument("--frames", type=int, default=36)
    parser.add_argument("--fps", type=float, default=12.0)
    parser.add_argument("--width", type=int, default=720)
    parser.add_argument("--height", type=int, default=440)
    parser.add_argument("--airframe-scale", type=float, default=120.0)
    parser.add_argument("--blender", default=None)
    parser.add_argument("--no-render", action="store_true")
    args = parser.parse_args(argv)

    data = {k: np.asarray(v, dtype=float) for k, v in np.load(args.bundle).items()}
    outdir = Path(args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    report = {"bundle": str(args.bundle), "groups": {}}

    frame_dirs: list[list[Path]] = []
    for name, plan_key, track_key, target, target_h, label in GROUPS:
        scene = build_scene(data[plan_key], data[track_key], target=target, target_h=target_h,
                            frames=args.frames, width=args.width, height=args.height,
                            airframe_scale=args.airframe_scale, plan_label=label)
        group_dir = outdir / name
        if args.no_render:
            group_dir.mkdir(parents=True, exist_ok=True)
            (group_dir / "scene.json").write_text(json.dumps(scene, indent=1), encoding="utf-8")
            report["groups"][name] = {"scene": str(group_dir / "scene.json"), "rendered": False}
            continue
        blender = find_blender(args.blender)
        print(f"blender: {blender}")
        result = render_group(scene, group_dir, blender)
        result["rendered"] = True
        report["groups"][name] = result
        frame_dirs.append(sorted((group_dir / "frames").glob("frame_*.png")))

    if not args.no_render:
        duration_ms = int(round(1000.0 / max(args.fps, 1.0)))
        for index, (name, *_rest) in enumerate(GROUPS):
            single = compose_gif([frame_dirs[index]], outdir / f"landing_{name}.gif",
                                 args.fps, duration_ms)
            report["groups"][name]["gif"] = single
        both = compose_gif(frame_dirs, outdir / "landing_groups_blender.gif", args.fps, duration_ms)
        report["groups_gif"] = both
        print(json.dumps({"groups_gif": both["gif"], "frames": both["frames"]}, indent=1))

    (outdir / "scene_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()


