# Landing plan comparison: unconstrained vs H > 0 (2026-11-29)

Both plans use the backward (cruise -> hover) contract, a 60 s fixed duration and a terminal
constraint of `theta = 90°` at the requested station. The only difference is whether the height
nodes are bounded below by `H >= 0`.

## 1. Results

| quantity | unconstrained | `H >= 0` floor |
|---|---|---|
| min altitude on the reference | **-13.56 m** | -0.017 m (numerical) |
| terminal altitude | 2.00 m | 2.00 m |
| terminal pitch | 89.996° | 89.996° |
| station (x) | 620.0 m (shifted) | 620.0 m (shifted) |
| solve | 113 iterations, 33 s | 69 iterations, 22 s (continuation) |

The unconstrained plan dives about 13.6 m below ground during the deceleration/flare and then climbs
back to the 2 m terminal point. The floor plan stays above ground and reaches the same terminal state;
its residual -0.017 m is the difference between the solver's height quadrature and the sampled
reference, not a physical violation.

The floor plan needs continuation: solving it directly from the cruise seed with `enforce_height_bounds`
is locally infeasible, so the tool steps the floor down from -10 m to 0 m, warm-starting each solve.

## 2. Figures and animations

- `landing_floor_compare.png` (and PDF): both (x, H) trajectories with their lowest points marked,
  the target, and the altitude/pitch histories.
- `baseline_stl_fixed.gif`, `floor_stl_fixed.gif`: Blender renders with a **fixed** 3/4 camera that
  contains the whole 620 m trajectory; the airframe is display-scaled (120x) so it stays readable.
- `docs/data/landing_floor_compare_20261129/`: both plan traces, the report and the two Blender scenes.

## 3. Reproduce

```bash
python tools/landing_floor_compare.py --target-x 620 --target-h 2.0 --floor-h 0.0
python tools/stl_visuals.py --scenario landing --trace results/landing_floor_compare/floor_plan.npz \
    --camera fixed --outdir results/stl_visuals_floor_cap
```

## 4. Limits

The floor is a plan-level constraint on the OCP height nodes; tracking was not re-run for the floor
plan in this comparison. The airframe is display-scaled in the fixed-camera renders, so its size is
not physical. OCP solutions remain local candidates without the full acceptance chain.
