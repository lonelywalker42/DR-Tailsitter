# Blender scene for the vertical landing mission (2026-11-29)

Renders the two landing groups in a Blender scene: the airframe (`assets/model/DR-Tailsitter.stl`)
flying the closed-loop trace over a ground plane, the touchdown pad marked at the requested station,
the reference plan drawn as a second curve, and a fixed 3/4 orthographic camera that contains the
whole 620 m run.

| group | path source | target | frames |
|---|---|---|---|
| hover | `base_track` from `landing_profiles_v2.npz` | 620 m / 1.0 m | 36 |
| floor | `floor_track` (0-32.6 s, 6 m gate) | 620 m / 2.0 m | 36 |

Scene contents (see `scene_hover.json` / `scene_floor.json`):

- ground plane 1600 m across, 3/4 fixed orthographic camera, `clip_end` 5000 m;
- touchdown pad: purple disc of radius 8 m with a light ring;
- flown trajectory: teal poly-curve (`trajectory`), reference plan: second curve (`trail2`);
- airframe display scale 120x so the 2 m model stays readable across the 620 m field
  (this is a display factor, not the physical size);
- five stills plus the terminal pose per group.

## Files

- `docs/figures/landing_vertical_blender_20261129/landing_hover.gif`, `landing_floor.gif`:
  per-group animations (36 frames, 12 fps).
- `docs/figures/landing_vertical_blender_20261129/landing_groups_blender.gif`: both groups side by
  side.
- `docs/figures/landing_vertical_blender_20261129/pose_sheet_{hover,floor}.png`: 3x2 contact sheets
  of the stills.
- `docs/data/landing_vertical_blender_20261129/`: scene JSON for both groups and the render report.

## Reproduce

```bash
python tools/landing_vertical_scene.py \
    --bundle docs/data/landing_manuscript_20261129/landing_profiles_v2.npz \
    --outdir results/landing_vertical_blender --frames 36
```

Needs Blender (5.2 LTS tested). The driver writes the scene JSON, calls
`tools/blender_render_scene.py` headless, checks the `BLENDER_OK` marker and composes the GIFs with
Pillow. `--no-render` writes the scene JSON only.

## Limits

Workbench flat shading, no shadows, no materials beyond object colour: this is a schematic animation,
not a photoreal render. The floor group's animation ends at the 6 m gate; beyond the flare the
archived floor reference leaves the executable aerodynamic envelope (alpha -> ±180 deg at
V ≈ 0.5 m/s), so continuing it would animate a non-physical attitude.
