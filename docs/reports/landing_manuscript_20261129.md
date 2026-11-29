# Landing manuscript figures: trajectories, tracking and animation (2026-11-29)

Figure set for the two recorded vertical-landing groups (terminal pitch 90 deg):

| group | contract | reference terminal | closed loop |
|---|---|---|---|
| hover | backward, no height lower bound | 620.0 m / 1.00 m, theta 89.996 deg | full 60 s, touchdown miss 1.12 m |
| floor | backward, `H >= 0` via continuation | 620.0 m / 2.00 m, theta 89.996 deg | 0-32.6 s to the 6 m gate, miss 2.04 m at that point |

## 1. Figures

- `docs/figures/landing_manuscript_20261129/landing_plans.{png,pdf,svg}` - the hover plan, the floor
  plan and the unconstrained seed of the floor contract, each with six full-STL pose icons.
- `docs/figures/landing_manuscript_20261129/landing_tracking.{png,pdf,svg}` - two panels: (a) the
  hover group tracked over the full 60 s, (b) the floor group tracked through the descent.
- `docs/figures/landing_manuscript_20261129/landing_groups.gif` - the same two groups animated side
  by side (60 frames, 120 ms per frame).

The pose sprites are pre-rendered with the same camera as the panel (`elev 22 deg`, `azim -64 deg`),
so the body +x axis projects along the inertial +x axis; the model frame is nose `-z_CAD`,
span `+x_CAD`, belly `+y_CAD` (propeller centroid +0.174 m, landing gear centroid -0.176 m along the
level body x axis). Lateral y and the altitude scale are display-exaggerated and labelled as such.

## 2. Why the floor group stops at 6 m

The archived floor plan stays above ground and reaches the requested terminal state, but its final
flare is not executable: with `V -> 0.5 m/s` the pitch/gamma solution wraps (`gamma` between -52 and
+69 deg while `theta ~ 90 deg`), so `alpha = theta - gamma` runs to ±180 deg and leaves the
aerodynamic table. TVLQR therefore reaches the 6 m gate and stops; the rollout is not allowed to
continue into a non-physical attitude. Fixing this requires an alpha/gamma executable-domain
constraint in the OCP, not a gain change.

## 3. Reproduce

```bash
python tools/landing_floor_track.py --target-x 620 --target-h 2.0 --floor-h 0.0 --duration 60 \
    --r-scale 0.05 --floor-gate-h 6.0
python tools/landing_manuscript_figures.py \
    --bundle docs/data/landing_manuscript_20261129/landing_profiles_v2.npz \
    --outdir results/landing_manuscript --frames 60
```

`results/` stays untracked; the archived copies live under `docs/figures/` and `docs/data/`.
