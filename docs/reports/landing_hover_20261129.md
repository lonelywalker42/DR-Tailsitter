# Cruise-to-hover landing with a 90° pitch terminal constraint (2026-11-29)

Landing mission whose terminal state constrains both the touchdown station and the body attitude:
the vehicle must finish the transition, i.e. arrive at `theta = 90°` (tailsitter hover attitude), not
just at a ground point with a shallow pitch.

## 1. Plan

The reference is solved with the lifted OCP in the backward (cruise -> hover) contract, with a fixed
60 s duration and an explicit terminal-height target. Terminal state of the solved reference:

| quantity | value |
|---|---|
| V | 0.50 m/s |
| gamma | 90.0° |
| theta | 89.996° |
| altitude | 1.00 m |
| station | 620.0 m |

The horizontal station is shifted to the requested touchdown point; the reference is converted to
execution states through the complete flat inverse (invalid nodes repaired by interpolation, reported
in the JSON).

## 2. Tracking

TVLQR with 200 Hz discrete gains (5 ms rollout) tracks the full 60 s reference on the six-state
execution plant:

| metric | value |
|---|---|
| max |V - V_ref| | 0.50 m/s |
| max |theta - theta_ref| | 1.64 deg |
| touchdown (x, H) | 621.07 m, 0.68 m |
| miss from the 620 m / 1.0 m target | 1.21 m |

At 20 ms gains the same run diverges, so the update rate is part of the recorded configuration.

## 3. Figures

- `landing_hover_poses.png` (and PDF): the planned (x, H) trajectory with the STL side silhouette
  overlaid at ten poses, the tracked segment, the target point and time/pitch labels.
- `landing_hover.gif`: the same panel animated over the 60 s run.
- `landing_stl.gif` and `landing_pose_grid.png`: Blender renders of the same plan with the binary CAD
  airframe (nose +X, span +Y after the CAD-frame mapping).

## 4. Limits

The reference is a solved local candidate; the OCP does not carry the full acceptance chain. The
airframe silhouette is a convex hull of the STL side projection (metres, scaled 6x for legibility),
not a validated structural outline. No wind, gusts or sensor noise are modelled.
