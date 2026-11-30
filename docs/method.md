# Method

## Plant

State `x = [x_e, h, V, gamma, theta, q]`; control `u = [T, delta_e]`. Forces and moments use the
aerodynamic model in `data/model/aero_cfg2.json`: lift/drag/pitch/axial coefficients as 12-term
sine fits of angle of attack, an elevator moment table, and the declared alpha domain.

The planning layer is a flat-output transcription: the decision vector holds the free coefficients
of a degree-7 spline for `(V, gamma)` plus the transition time and a height-drop epigraph. The
inverse mapping reconstructs the state and command path; the lifted transcription keeps alpha as an
NLP variable with a regular-branch condition.

## Objectives

- `Jt = Tf`, free final time inside declared bounds.
- `Jh = integral (H(t) - H(0))^2 dt`, free final time, height bounds disabled by default.
- `Js = integral ||r4(t)||^2 dt` at a fixed `Tf`, evaluated from the speed / flight-path-angle
  spline (fourth derivative of the flat position outputs).

## Five-leg cruise (reduced order)

Lateral motion is modelled as a bank-limited coordinated turn (`psi_dot = g tan(phi) / V`) with
first-order bank, speed and flight-path-angle lags. Guidance follows straight legs with a
cross-track vector field and constant-radius fillet arcs at the corners; thrust, pitch and elevator
limits are taken from the plant trim tables at the commanded speed.

## Landing

`python -m dr_tailsitter landing-mission` builds a shallow-descent reference from smooth speed (20 -> 16 m/s) and
flight-path-angle (0 -> -4 deg) ramps and shifts it so the integrated terminal point is the requested
touchdown station. The reference is converted to execution states through the complete flat inverse,
and a discrete TVLQR (20 ms gains, 5 ms plant integration) tracks it on the six-state plant.

The OCP configuration accepts an optional `terminal_height_target_m`, which replaces the historical
"return to the initial height" equality; it is used by the landing experiments and defaults to
`None` (historical behaviour).
