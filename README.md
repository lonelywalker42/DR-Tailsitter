# DR-TAILSITTER

Longitudinal dynamics, transition trajectory optimization and a reduced-order five-leg cruise
study for a tailsitter UAV.

The repository collects one auditable baseline: a longitudinal plant (state
`x = [x_e, h, V, gamma, theta, q]`, control `u = [T, delta_e]`), the flat-output transcription used
for transition trajectory optimization, three objectives (minimum time `Jt`, minimum height change
`Jh`, minimum position snap `Js`), a bank-limited five-leg cruise layer, and figure tooling.

## What is inside

| Area | Module | Notes |
|---|---|---|
| plant and inverse model | `src/dr_tailsitter/aircraft` | aerodynamic data in JSON, constant-maneuver inverse, execution plant |
| reference / transcription | `src/dr_tailsitter/reference`, `src/dr_tailsitter/ocp` | degree-7 flat spline, direct transcription, lifted OCP, dense audit |
| solvers | `src/dr_tailsitter/solvers` | SLSQP registry; lifted IPOPT is called directly by the OCP |
| capability | `src/dr_tailsitter/capability` | constant-maneuver classification, demand, correction |
| transition objectives | `python -m dr_tailsitter transition-objectives` | `Jt` / `Jh` references, fixed-duration minimum `Js`, (x, H) figures, 3D poses |
| five-leg cruise | `python -m dr_tailsitter pentagon-cruise` | line vector field + fillet arcs, coordinated-turn kinematics, trim envelope |
| cruise-to-touchdown landing | `python -m dr_tailsitter landing-mission` | flat-mapped shallow-descent reference, discrete TVLQR tracking on the execution plant |
| STL visuals | `python -m dr_tailsitter stl-visuals`, `tools/blender_render_scene.py` | Blender animation GIF and pose grid from `assets/model/DR-Tailsitter.stl` |
| hover landing | `python -m dr_tailsitter landing-hover` | OCP reference with terminal theta = 90 deg, 200 Hz TVLQR tracking, STL-silhouette pose figure and GIF |
| altitude floor comparison | `python -m dr_tailsitter landing-floor-compare` | same landing with and without H >= 0, fixed-camera Blender GIFs |
| data | `data/model/aero_cfg2.json` | sine-fit coefficients, elevator table, alpha table |
| model asset | `assets/model/DR-Tailsitter.stl` | binary STL, millimetres, 91,735 facets |

## Quickstart

```bash
python -m venv .venv
.venv/Scripts/pip install -e ".[dev,opt]"
.venv/Scripts/python -m dr_tailsitter pentagon-cruise --speed 18 --bank-max-deg 25
.venv/Scripts/python -m dr_tailsitter landing-mission --target-x 700
.venv/Scripts/python -m dr_tailsitter stl-visuals --scenario transition
.venv/Scripts/python -m dr_tailsitter landing-hover --target-x 620 --duration 60
.venv/Scripts/python -m dr_tailsitter landing-floor-compare --target-x 620 --target-h 2.0 --floor-h 0.0
.venv/Scripts/python -m dr_tailsitter transition-objectives --poses-3d \
    --output results/transition_objectives/objectives_three_way
.venv/Scripts/python -m unittest discover -s tests -v
```

The supplied task configurations enable the CasADi implicit inverse kernel. Install
`.[dev,opt]` for the full test suite and the documented experiments, as in the
quickstart above. The minimum-snap experiment additionally uses IPOPT:

```bash
.venv/Scripts/python -m dr_tailsitter transition-objectives --solve-snap --poses-3d \
    --snap-duration 2.6476277667442987 \
    --output results/transition_objectives/objectives_three_way_T2648
```

## Architecture and unified CLI

See [docs/architecture.md](docs/architecture.md) for the module boundaries and namespace policy.
From an editable source checkout, run `python -m dr_tailsitter --help` or
`python -m dr_tailsitter pentagon-cruise --help`. Core imports use `dr_tailsitter.aircraft`,
`dr_tailsitter.reference`, `dr_tailsitter.ocp`, `dr_tailsitter.capability`,
`dr_tailsitter.execution`, `dr_tailsitter.solvers` and `dr_tailsitter.utils`.
The old unqualified core packages and forwarding scripts have been removed. Use `python -m dr_tailsitter <command>` and the qualified imports; only the Blender-side renderer remains in `tools/`. Historical reports retain their original commands; see [reproduce.md](docs/reproduce.md) for current equivalents.

## Model data

`data/model/aero_cfg2.json` is the public data form of the aerodynamic model used by the plant:
12-term sine fits (`cDfit`, `cLfit`, `cmfit`, `czfit`), an 11-point monotone elevator moment table,
and the 41-point alpha table. Numeric values are unchanged from the MATLAB source; the schema is
`dr-tailsitter-aero-v1`.

## Figures

- `docs/figures/transition_objectives_20261128/`: (x, H) trajectories coloured by airspeed and
  the 3D airframe-pose figure (PDF/PNG).
- `docs/figures/pentagon_cruise_20261128/`: five-leg cruise mission figure.
- `docs/figures/landing_mission_20261128/`: landing trajectory, attitude and tracking figure.
- `docs/figures/stl_transition_20261128/`: Blender-rendered transition GIF and airframe pose grid.
- `docs/figures/landing_mission_20261128/`: landing STL animation, landing pose grid and the
  actual-track attitude figure.
- `docs/figures/landing_hover_20261129/`: hover-landing pose figure with the STL silhouette,
  the animated GIF of that panel, and the Blender render of the same plan.
- `docs/figures/landing_floor_compare_20261129/`: unconstrained vs H>0 trajectories and the
  two fixed-camera Blender animations.
- `docs/figures/landing_manuscript_20261129/`: optimised landing trajectories and the TVLQR
  tracking of both groups with full-STL pose icons, plus the two-group side-by-side GIF.
- `docs/figures/landing_vertical_blender_20261129/`: Blender landing scene (ground plane, touchdown
  pad, reference curve) rendered per group and side by side, with 3x2 pose contact sheets.
- `docs/reports/objectives_and_cruise_20261128.md`: numbers, limits and reproduction commands.
- `docs/reports/landing_manuscript_20261129.md`: landing groups, tracking metrics and the
  executable-domain limit that stops the floor group at the 6 m gate.
- `docs/reports/landing_vertical_blender_20261129.md`: Blender scene construction and reproduction.

## Limitations

Read `docs/limitations.md` before drawing conclusions: longitudinal only (no lateral aerodynamics,
no ailerons or rudder), kinematic lateral cruise layer, fixed-duration local snap candidate without
the full acceptance audit, and aerodynamic data that must be re-identified for another airframe.

## License

Apache-2.0. See `LICENSE`, `NOTICE` and `THIRD_PARTY_NOTICES.md`.
