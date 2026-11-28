"""Render a Blender scene from a prepared STL trajectory: animation frames and a pose still."""
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Matrix


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def import_airframe(path):
    bpy.ops.wm.stl_import(filepath=str(path))
    obj = bpy.context.selected_objects[0]
    obj.scale = (0.001, 0.001, 0.001)  # STL is in millimetres
    obj.name = "airframe_mesh"
    return obj


def make_material(name, rgba, emission=0.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = rgba
        bsdf.inputs["Roughness"].default_value = 0.45
        if "Emission Color" in bsdf.inputs:
            bsdf.inputs["Emission Color"].default_value = rgba
            bsdf.inputs["Emission Strength"].default_value = emission
    return mat


def orient(theta, nose_axis="cad"):
    """World rotation for a body pitched by ``theta`` with the nose along +X."""
    mapping = {
        # shipped CAD asset: nose along -Z, wingspan along +X -> nose +X, span +Y, up +Z
        "cad": Matrix(((0.0, 0.0, -1.0), (1.0, 0.0, 0.0), (0.0, -1.0, 0.0))).to_4x4(),
        "+y": Matrix.Rotation(-math.pi / 2.0, 4, "Z"),
        "-y": Matrix.Rotation(math.pi / 2.0, 4, "Z"),
        "+x": Matrix.Identity(4),
        "-x": Matrix.Rotation(math.pi, 4, "Z"),
    }[nose_axis]
    return Matrix.Rotation(-theta, 4, "Y") @ mapping


def build_scene(data):
    clear_scene()
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    shading = scene.display.shading
    shading.light = "FLAT"
    shading.color_type = "OBJECT"
    shading.show_shadows = False
    shading.show_cavity = False
    shading.background_type = "VIEWPORT"
    shading.background_color = (0.95, 0.96, 0.975)
    scene.render.film_transparent = False
    world = bpy.data.worlds.new("world")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (0.93, 0.95, 0.97, 1.0)
    world.node_tree.nodes["Background"].inputs[1].default_value = 1.0
    scene.world = world

    # ground
    bpy.ops.mesh.primitive_plane_add(size=120, location=(0, 0, 0))
    ground = bpy.context.object
    ground.data.materials.append(make_material("ground", (0.82, 0.85, 0.88, 1.0)))
    ground.color = (0.78, 0.81, 0.84, 1.0)

    # trajectory curve
    curve = bpy.data.curves.new("trajectory", "CURVE")
    curve.dimensions = "3D"
    curve.bevel_depth = 0.035
    spline = curve.splines.new("POLY")
    points = data["trajectory"]
    spline.points.add(len(points) - 1)
    for index, (x, z) in enumerate(points):
        spline.points[index].co = (x, 0.0, z, 1.0)
    obj = bpy.data.objects.new("trajectory", curve)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(make_material("trail", (0.10, 0.45, 0.55, 1.0), emission=0.6))
    obj.color = (0.08, 0.42, 0.52, 1.0)

    # airframe
    mesh = import_airframe(data["airframe"])
    mesh.data.materials.append(make_material("airframe", (0.95, 0.48, 0.15, 1.0)))
    mesh.color = (0.93, 0.45, 0.12, 1.0)
    empty = bpy.data.objects.new("aircraft", None)
    bpy.context.collection.objects.link(empty)
    mesh.parent = empty

    # lights
    bpy.ops.object.light_add(type="SUN", location=(10, -20, 30))
    sun = bpy.context.object
    sun.data.energy = 4.0
    sun.rotation_euler = (math.radians(55), 0.0, math.radians(35))
    bpy.ops.object.light_add(type="AREA", location=(-12, -8, 12))
    fill = bpy.context.object
    fill.data.energy = 900.0
    fill.data.size = 14.0

    # camera: 3/4 follow view, repositioned for every pose
    bpy.ops.object.camera_add(location=(0, -10, 4))
    camera = bpy.context.object
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = 6.5
    scene.camera = camera
    return scene, empty, mesh, camera


def aim_camera(camera, pose):
    """Place the orthographic camera at a fixed 3/4 offset from the aircraft."""
    target = Matrix.Translation((pose["x"], 0.0, pose["z"]))
    camera.location = (pose["x"] + 3.5, -7.5, pose["z"] + 3.2)
    look = target.to_translation() - camera.location
    camera.rotation_euler = look.to_track_quat("-Z", "Y").to_euler()


def render_frame(scene, empty, camera, pose, path, nose_axis):
    loc = Matrix.Translation((pose["x"], 0.0, pose["z"]))
    empty.matrix_world = loc @ orient(pose["theta"], nose_axis)
    aim_camera(camera, pose)
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


def main():
    argv = sys.argv[sys.argv.index("--") + 1:]
    data = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    outdir = Path(argv[1])
    frames_dir = outdir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    scene, empty, mesh, camera = build_scene(data)
    scene.render.resolution_x = data.get("width", 720)
    scene.render.resolution_y = data.get("height", 460)
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    nose_axis = data.get("nose_axis", "+y")
    for index, pose in enumerate(data["frames"]):
        render_frame(scene, empty, camera, pose, frames_dir / f"frame_{index:03d}.png", nose_axis)
    for index, pose in enumerate(data["stills"]):
        render_frame(scene, empty, camera, pose, outdir / f"pose_{index:02d}.png", nose_axis)
    print(f"BLENDER_OK frames={len(data['frames'])} stills={len(data['stills'])}")


if __name__ == "__main__":
    main()
