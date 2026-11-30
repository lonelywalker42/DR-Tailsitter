# Animations

`assets/model/DR-Tailsitter.stl` is a binary STL (millimetres, 91,735 facets) used for Blender
renderings of a saved trajectory.

## Pipeline

`python -m dr_tailsitter stl-visuals` prepares the pose data and drives Blender headless; the Blender side lives in
`tools/blender_render_scene.py`.

```bash
python -m dr_tailsitter stl-visuals --scenario transition --outdir results/stl_visuals
python -m dr_tailsitter stl-visuals --scenario landing --trace results/landing/landing_mission.npz --outdir results/stl_visuals_landing
python -m dr_tailsitter stl-visuals --scenario landing --trace results/landing_hover/landing_hover_trace.npz --outdir results/stl_visuals_hover
python -m dr_tailsitter stl-visuals --scenario landing --trace results/landing_floor_compare/floor_plan.npz --camera fixed --outdir results/stl_visuals_floor_cap
```

Outputs:

- `transition_stl.gif` / `landing_stl.gif` - animated frames assembled with Pillow (default 15 fps).
- `pose_grid.png` - six rendered poses along the run with time and pitch labels.
- `frames/frame_XXX.png` - individual Blender renders.
- `scene.json` - the exact poses fed to Blender (reproducible without rerunning the plant).

Requirements: Blender 4.2+ (tested with 5.2 LTS). Pass `--blender` or set `BLENDER_EXE` if it is not
found in `C:\Program Files\Blender Foundation`. Rendering uses the Workbench engine with flat
shading, so no GPU is required and no materials are baked.

## Frame conventions

- STL is imported at `0.001` scale (millimetres to metres).
- The mesh is parented to an empty whose pose is `(x, 0, z)` plus pitch. The shipped CAD frame is
  nose along `-Z` and wingspan along `+X`; `--nose-axis cad` (default) maps it to nose `+X`,
  span `+Y`, up `+Z`. Other meshes can use `+y`, `-y`, `+x`, `-x`.
- `z` is altitude relative to the lowest point of the run, so the aircraft lands on the ground plane
  used by the scene.
- The camera is a 3/4 follow view by default; `--camera fixed` frames the whole trajectory and
  `--airframe-scale` exaggerates the mesh (120x for the fixed view) so it stays readable.

## Notes

The STL has no collision semantics and is not a validated inertial model. The Blender scene is a
visualisation only: it replays the saved trace and never re-integrates the plant.
