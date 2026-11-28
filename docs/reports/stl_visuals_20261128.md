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

## 3. Reproduction

```bash
python tools/stl_visuals.py --scenario transition --outdir results/stl_visuals
```

Blender 4.2+ is required; the driver finds `blender.exe` in the standard install path, or accepts
`--blender` / `BLENDER_EXE`. The pose data used by the render is archived as
`docs/data/stl_visuals_20261128/scene.json`, so the animation can be reproduced without re-running
the trajectory pipeline.

## 4. Limits

The airframe orientation depends on the model's forward axis; `--nose-axis` selects it (`+y` by
default for this asset). The render is a visualisation of the saved trace only - it does not
re-integrate the plant, add sensor effects or claim structural validity of the mesh.
