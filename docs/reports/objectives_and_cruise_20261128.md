# Transition objectives and five-leg cruise (2026-11-28)

Public summary of the two tools shipped in this repository. Numbers are from the archived runs;
the limits in `docs/limitations.md` apply.

## 1. Three objectives (80 N thrust limit, forward direction)

| trajectory | Tf (s) | Jh (m2 s) | Js (m2/s7) | final H (m) |
|---|---|---|---|---|
| minimum time | 2.344256 | 13.203 | 253,548 | 45.464 |
| minimum height change | 2.647628 | 0.184 | 115,871 | 49.935 |
| minimum snap, Tf fixed 2.344 s | 2.344256 | 13.590 | 234,019 | 45.402 |
| minimum snap, Tf fixed 2.648 s | 2.647628 | 1.498 | 9,289 | 48.673 |

Snap solves use the lifted transcription with the physical position-snap objective, seeded from the
saved minimum-time reference and constrained at fixed duration. IPOPT reports `Solve_Succeeded`
with NLP violation 1.3e-15 / 1.1e-10 and no invalid inverse samples. They are local candidates: the
dense physical audit, original-table replay and the independent acceptance decision are not run.

## 2. Five-leg cruise (reduced order)

- Waypoints (ENU, m): (0,0,100) -> (540,0,100) -> (870,450,104) -> (480,810,108) -> (-90,480,104)
  -> back to (0,0,100).
- Guidance: line vector field with 40 deg cross-track limit; fillet arcs of 81.5 m
  (1.15 x the 25 deg bank-limited radius) with 30 deg radial correction.
- Results: 9 segments completed, lap 152.58 s, final planar error 0.08 / -0.38 m, maximum
  cross-track 8.45 m, peak course error 31.1 deg, altitude 100.0-107.9 m; 18 m/s trim reads
  T = 26.24 N and theta = 18.5 deg (`feasible = true` at the 80 N limit).
- Limits: lateral motion is kinematic (no side force, roll or yaw moments, no aileron/rudder);
  no wind, noise or navigation error; one lap.

## 3. Figures

- `docs/figures/transition_objectives_20261128/objectives_three_way_T2648.png` and the
  `_poses3d` variant, plus PDFs.
- `docs/figures/pentagon_cruise_20261128/pentagon_cruise.png` and PDF.

## 4. Reproduction

See `docs/reproduce.md`.
