# Known limitations

1. **Longitudinal only.** No lateral/directional state, no side force, no roll or yaw moments, no
   aileron or rudder; heading changes in the cruise layer are kinematic, not aerodynamic.
2. **Aerodynamic data must be identified per airframe.** `data/model/aero_cfg2.json` is the model
   used for the results in this repository; do not reuse it for another vehicle.
3. **Snap solutions are fixed-duration local candidates.** They come from one seed and one
   transcription; the dense physical audit, original-table replay and independent acceptance
   decision of the research pipeline are not included in the public tool.
4. **Finite sampling.** Capability grids and fillet arcs are discrete; borders are candidates,
   not continuous certifications.
5. **No wind, gusts, sensor noise or navigation error** in the cruise demo.
6. **Right-censored radii** mean "still feasible at the query radius", not the true reserve radius.
7. **The STL is a visual asset.** It is not a validated structural or inertial model.
8. **No vertical hover capture.** The alpha domain keeps `theta - gamma` below 90 deg, so a
   tailsitter vertical landing (gamma = 90 deg) cannot be represented; the landing mission
   is a shallow forward touchdown with residual speed.

9. **STL orientation depends on the model axis.** `python -m dr_tailsitter stl-visuals --nose-axis` selects the
   forward axis; the default `cad` matches the shipped asset (nose -Z, span +X) but must be re-checked for another mesh.
