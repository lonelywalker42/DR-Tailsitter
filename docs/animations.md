# Animations

`assets/model/DR-Tailsitter.stl` is a binary STL (millimetres, 91,735 facets) prepared for Blender
and MuJoCo playback of a saved trajectory trace.

## Blender

`bpy` reads binary STL directly:

1. `bpy.ops.wm.stl_import(filepath="assets/model/DR-Tailsitter.stl")`
2. scale the mesh by `0.001` (millimetres to metres) and parent it to an empty.
3. for each trace frame set the empty location from `trace.x/y/z` and its rotation from heading,
   pitch and bank (or a quaternion built from them).
4. keyframe the empty, set the camera to track it, render with EEVEE to MP4 or a PNG sequence.

Trace files are the `.npz` written by `tools/pentagon_cruise.py` and
`tools/transition_objectives.py`; playback never re-integrates the plant.

## MuJoCo

Compile a minimal MJCF whose body carries `<geom type="mesh" file="DR-Tailsitter.stl"/>` plus an
`<inertial>` block, then replay `qpos` per frame (`mujoco.mj_forward` plus `mujoco.Renderer`, or
the interactive viewer). The STL has no collision semantics; treat it as visual-only unless a
collision hull is supplied.

## Status

The animation scripts are not included yet; this document records the intended layout and the model
facts (units, facet count) they depend on.
