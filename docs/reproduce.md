# Reproduce

```bash
python -m venv .venv && .venv/Scripts/pip install -e ".[dev,opt]"

# five-leg cruise (reduced order, 18 m/s, 25 deg bank limit)
.venv/Scripts/python -m dr_tailsitter pentagon-cruise --speed 18 --bank-max-deg 25 \
    --output results/cruise/pentagon_cruise

# minimum-time and minimum-height trajectories + 3D pose figure
.venv/Scripts/python -m dr_tailsitter transition-objectives --poses-3d \
    --output results/transition_objectives/objectives_three_way

# fixed-duration minimum snap (needs casadi + ipopt)
.venv/Scripts/python -m dr_tailsitter transition-objectives --solve-snap --poses-3d \
    --snap-duration 2.6476277667442987 \
    --output results/transition_objectives/objectives_three_way_T2648

.venv/Scripts/python -m dr_tailsitter landing-mission --target-x 700 --h-target 1.0 \
    --output results/landing/landing_mission

.venv/Scripts/python -m dr_tailsitter stl-visuals --scenario transition --outdir results/stl_visuals
    # needs Blender 4.2+ (or --blender / BLENDER_EXE)

.venv/Scripts/python -m dr_tailsitter landing-hover --target-x 620 --duration 60
    # OCP solve + 200 Hz TVLQR + STL-silhouette figure and GIF

.venv/Scripts/python -m dr_tailsitter landing-floor-compare --target-x 620 --target-h 2.0 --floor-h 0.0

# tests
.venv/Scripts/python -m unittest discover -s tests -v
```

Expected reference numbers (80 N thrust limit, forward direction):

| case | Tf (s) | Jh (m2 s) | Js (m2/s7) |
|---|---|---|---|
| minimum time | 2.344256 | 13.203 | 253,548 |
| minimum height change | 2.647628 | 0.184 | 115,871 |
| minimum snap at 2.648 s | 2.647628 | 1.498 | 9,289 |

Five-leg cruise: lap 152.58 s, maximum cross-track 8.45 m, final position within 0.4 m of the start.

Landing: 56.36 s reference, touchdown 672.9 m / 1.00 m (27.1 m short of the 700 m station),
maximum tracking errors 1.13 m/s in V, 1.51 deg in gamma, 2.27 deg in theta.

## Unified command line (source checkout)

After activating the virtual environment on Windows or POSIX, use:

```bash
python -m pip install -e ".[dev,opt]"
python -m dr_tailsitter --help
python -m dr_tailsitter pentagon-cruise --output results/cruise/pentagon_cruise
python -m dr_tailsitter transition-objectives --poses-3d
python -m dr_tailsitter landing-mission --target-x 700
python -m dr_tailsitter landing-vertical-scene --no-render
python -m unittest discover -s tests -v
```

Historical reports retain their original commands and source paths for provenance. To run those experiments on the current checkout, replace `python tools/<name>.py` with `python -m dr_tailsitter <name-with-hyphens>`; the old forwarding scripts no longer exist. The exception is `tools/blender_render_scene.py`, which runs inside Blender. Historical `src/<core-package>/` references now map to `src/dr_tailsitter/<core-package>/`. For the capability study, use `python -m dr_tailsitter capability run --config configs/studies/capability/20261127-lf-dtc-80N.json`. Archived inputs and output locations are unchanged; see [architecture](architecture.md).
