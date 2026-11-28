# Cruise-to-touchdown landing (2026-11-28)

Longitudinal precision-landing mission: a level cruise at 20 m/s and 50 m altitude is planned into a
shallow descent that reaches a designated ground point, and the trajectory is tracked with a discrete
TVLQR about that reference on the six-state execution plant.

## 1. Scenario

| item | value |
|---|---|
| cruise | V = 20 m/s, gamma = 0, H = 50 m |
| target | x = 700 m, H = 1 m (touchdown station) |
| final approach | V -> 16 m/s, gamma -> -4 deg |
| initial perturbation | +0.5 m/s, -0.5 deg gamma, +1 deg theta, +0.01 rad/s q |

## 2. Reference

The reference is a flat-mapped trajectory built from smooth speed and flight-path-angle ramps, with
its position shift chosen so the integrated terminal point is exactly the target. The complete
inverse (`build_reference_path`) provides derivative-consistent theta, q, thrust and elevator
histories; no node was repaired.

## 3. Tracking (TVLQR)

Discrete Riccati gains are computed about the nominal at 20 ms, with unit-normalised state/control
weights; the plant is integrated at 5 ms with command saturation. Tracking is bounded:

| metric | value |
|---|---|
| duration | 56.36 s |
| touchdown (x, H) | 672.9 m, 1.00 m |
| miss from target station | 27.1 m |
| max |V - V_ref| | 1.13 m/s |
| max |gamma - gamma_ref| | 1.51 deg |
| max |theta - theta_ref| | 2.27 deg |

The residual is a systematic shallow-descent bias: the execution plant's implicit-kernel inverse
differs slightly from the flat-mapping inverse, so the touchdown station is short by about 4 % of the
cruise distance.

## 4. Figure

`docs/figures/landing_mission_20261128/landing_mission.png` (and PDF): planned (x, H) with airframe
attitudes, actual flown trajectory coloured by airspeed against the reference and the target point,
and the state-tracking panel (V, gamma, theta, thrust, elevator).

## 5. Limits

The plant is longitudinal only, and its alpha domain does not allow a vertical hover capture
(gamma = 90 deg needs alpha near 180 deg), so the landing is a shallow forward touchdown, not a
tailsitter vertical landing. No wind, gusts, sensor noise or navigation error are modelled.

## 6. Attitude figure and STL animation

- `landing_mission_attitudes.png`: the actual flown trajectory over the full mission with 14 airframe
  attitude markers (about one every 4 s), the reference dashed, the target point and time labels.
- `landing_stl.gif` and `landing_pose_grid.png`: the same trace rendered with the binary CAD airframe
  (`assets/model/DR-Tailsitter.stl`), camera following the vehicle, nose `+X`, span `+Y`.
