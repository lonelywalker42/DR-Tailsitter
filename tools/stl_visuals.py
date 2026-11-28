"""Render the STL airframe along a transition trajectory with Blender: animation GIF + pose sheet.

The Blender side lives in ``tools/blender_render_scene.py``; this driver prepares the trajectory data
(from the saved minimum-time reference or from a landing trace), invokes Blender headless, and builds
the GIF with Pillow.

    python tools/stl_visuals.py --scenario transition
    python tools/stl_visuals.py --scenario landing --trace results/landing/landing_mission.npz
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

BLENDER_SCRIPT = ROOT / "tools/blender_render_scene.py"
AIRFRAME = ROOT / "assets/model/DR-Tailsitter.stl"


def find_blender(explicit):
    """Locate a Blender executable."""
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


def transition_samples(count=36):
    """Minimum-time transition reference sampled for animation."""
    import json as _json

    spec = _json.loads((ROOT / "configs/studies/capability/20261127-lf-dtc-80N.json").read_text(encoding="utf-8"))
    from experiments.studies.capability import load_reference, physics

    reference = load_reference(spec, "shortest_time__forward", physics(spec))
    times = np.linspace(0.0, reference.Tf_s, count)
    samples = reference.samples_at_times(times, include_inverse=False)
    x = np.array([s["px_m"] for s in samples])
    h = np.array([s["h_m"] for s in samples])
    theta = np.array([s["gamma_rad"] for s in samples])  # replaced below by the true pitch
    full = reference.samples_at_times(times, include_inverse=True)
    theta = np.array([s.get("theta_rad", s["gamma_rad"]) for s in full])
    return x, h, theta, float(reference.Tf_s)


def landing_samples(trace_path, count=48):
    """Landing trace sampled for animation."""
    data = np.load(trace_path)
    x = np.asarray(data["x"], float)
    h = np.asarray(data["h"], float)
    theta = np.asarray(data["theta"], float)
    t = np.asarray(data["t"], float)
    pick = np.linspace(0, x.size - 1, min(count, x.size)).astype(int)
    return x[pick], h[pick], theta[pick], float(t[-1])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scenario", choices=("transition", "landing"), default="transition")
    parser.add_argument("--trace", type=Path, default=ROOT / "results/landing/landing_mission.npz")
    parser.add_argument("--outdir", type=Path, default=ROOT / "results/stl_visuals")
    parser.add_argument("--blender", default=None)
    parser.add_argument("--nose-axis", choices=("cad", "+y", "-y", "+x", "-x"), default="cad")
    parser.add_argument("--frames", type=int, default=36)
    parser.add_argument("--fps", type=float, default=15.0)
    parser.add_argument("--width", type=int, default=720)
    parser.add_argument("--height", type=int, default=460)
    parser.add_argument("--camera", choices=("follow", "fixed"), default="follow")
    parser.add_argument("--airframe-scale", type=float, default=None,
                        help="display exaggeration; defaults to 30 for the fixed camera, 1 for follow")
    parser.add_argument("--no-render", action="store_true", help="only write scene.json")
    args = parser.parse_args(argv)

    if args.scenario == "transition":
        x, h, theta, duration = transition_samples(args.frames)
    else:
        x, h, theta, duration = landing_samples(args.trace, args.frames)
    x = np.asarray(x, float)
    z = np.asarray(h, float) - float(np.min(h))  # ground at the lowest point of the run
    frames = [{"x": float(x[i]), "z": float(z[i]), "theta": float(theta[i])} for i in range(x.size)]
    stills = [frames[i] for i in np.linspace(0, len(frames) - 1, 6).astype(int)]
    scene = dict(airframe=str(AIRFRAME), trajectory=[[float(xi), float(zi)] for xi, zi in zip(x, z)],
                 frames=frames, stills=stills, nose_axis=args.nose_axis, camera=args.camera,
                 airframe_scale=(args.airframe_scale if args.airframe_scale is not None
                                 else (120.0 if args.camera == "fixed" else 1.0)),
                 width=args.width, height=args.height, duration_s=duration)

    outdir = Path(args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    scene_path = outdir / "scene.json"
    scene_path.write_text(json.dumps(scene, indent=1), encoding="utf-8")
    print(f"scene: {len(frames)} frames, duration {duration:.2f} s -> {scene_path}")
    if args.no_render:
        return 0

    blender = find_blender(args.blender)
    print(f"blender: {blender}")
    log_path = outdir / "blender.log"
    with log_path.open("w", encoding="utf-8") as log:
        completed = subprocess.run(
            [str(blender), "-b", "--factory-startup", "-P", str(BLENDER_SCRIPT), "--", str(scene_path), str(outdir)],
            stdout=log, stderr=subprocess.STDOUT, timeout=1800)
    text = log_path.read_text(encoding="utf-8", errors="replace")
    if completed.returncode != 0 or "BLENDER_OK" not in text:
        print(text[-1500:], file=sys.stderr)
        raise SystemExit(f"Blender render failed (exit {completed.returncode}); log: {log_path}")

    from PIL import Image

    frame_files = sorted((outdir / "frames").glob("frame_*.png"))
    if not frame_files:
        raise SystemExit("no frames were rendered")
    images = [Image.open(path).convert("RGB") for path in frame_files]
    gif_path = outdir / f"{args.scenario}_stl.gif"
    images[0].save(gif_path, save_all=True, append_images=images[1:],
                   duration=int(1000.0 / args.fps), loop=0, optimize=True)
    print(f"gif: {gif_path} ({len(images)} frames)")

    pose_files = sorted(outdir.glob("pose_*.png"))
    if pose_files:
        import matplotlib
        matplotlib.use("Agg")
        from matplotlib import pyplot as plt
        plt.rcParams.update({"font.family": ["Arial", "Microsoft YaHei", "DejaVu Sans"],
                             "svg.fonttype": "none", "pdf.fonttype": 42})
        columns = 3
        rows = int(math.ceil(len(pose_files) / columns))
        fig, axes = plt.subplots(rows, columns, figsize=(7.2, 2.35 * rows + 0.5))
        axes = np.atleast_2d(axes)
        tags = np.linspace(0, len(frames) - 1, len(pose_files)).astype(int)
        for axis, path, index in zip(axes.ravel(), pose_files, tags):
            axis.imshow(plt.imread(path))
            axis.set_axis_off()
            axis.set_title(f"t = {index / max(args.fps, 1e-9):.2f} s   θ = {math.degrees(frames[index]['theta']):+.1f}°",
                           fontsize=7.2)
        for axis in axes.ravel()[len(pose_files):]:
            axis.set_visible(False)
        fig.suptitle("Transition trajectory and airframe attitude (STL)", fontsize=10.5, weight="bold", y=0.975)
        fig.text(0.5, 0.935, "Blender render of assets/model/DR-Tailsitter.stl along the minimum-time reference",
                 ha="center", fontsize=6.6, color="#52514e")
        fig.subplots_adjust(left=0.02, right=0.98, top=0.90, bottom=0.03, wspace=0.04, hspace=0.22)
        grid_path = outdir / "pose_grid.png"
        fig.savefig(grid_path, dpi=300)
        plt.close(fig)
        print(f"pose grid: {grid_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
