# STL transition animation and pose grid (2026-11-28)

Blender renderings of the minimum-time transition reference using the repository airframe asset
`assets/model/DR-Tailsitter.stl` (binary, millimetres, 91,735 facets).

## 1. Animation

- Source: the 80 N forward minimum-time reference (2.344 s), sampled at 36 poses.
- Camera: orthographic 3/4 follow view (9 m), flat Workbench shading, ground plane at the lowest
  point of the run.
- Output: `docs/figures/stl_transition_20261128/transition_stl.gif` (36 frames, 15 fps, 720x460).

## 2. Pose grid

Six poses along the same run are rendered individually and composed with time and pitch labels into
`docs/figures/stl_transition_20261128/pose_grid.png` (2160x2265, 300 dpi).

## 2b. Landing mission

`python tools/stl_visuals.py --scenario landing --trace results/landing/landing_mission.npz \
    --outdir results/stl_visuals_landing` renders the 54 s landing trace: `landing_stl.gif`
(36 frames) and `landing_pose_grid.png` (6 poses), archived next to the landing figures.

## 3. Reproduction

```bash
python tools/stl_visuals.py --scenario transition --outdir results/stl_visuals
```

Blender 4.2+ is required; the driver finds `blender.exe` in the standard install path, or accepts
`--blender` / `BLENDER_EXE`. The pose data used by the render is archived as
`docs/data/stl_visuals_20261128/scene.json`, so the animation can be reproduced without re-running
the trajectory pipeline.

## 4. Limits

The shipped CAD frame is nose `-Z`, span `+X`; `--nose-axis cad` (default) maps it to nose `+X`,
span `+Y`. Other meshes can override the mapping. The render is a visualisation of the saved trace only - it does not
re-integrate the plant, add sensor effects or claim structural validity of the mesh.
