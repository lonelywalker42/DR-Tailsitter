"""Render a Blender scene from a prepared STL trajectory: animation frames and a pose still."""
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Matrix


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def import_airframe(path, display_scale=1.0):
    bpy.ops.wm.stl_import(filepath=str(path))
    obj = bpy.context.selected_objects[0]
    scale = 0.001 * float(display_scale)  # STL is in millimetres; display_scale exaggerates for wide views
    obj.scale = (scale, scale, scale)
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
    ground_size = float(data.get("ground_size", 120.0))
    bpy.ops.mesh.primitive_plane_add(size=ground_size, location=(0, 0, 0))
    ground = bpy.context.object
    ground.data.materials.append(make_material("ground", (0.82, 0.85, 0.88, 1.0)))
    ground.color = (0.78, 0.81, 0.84, 1.0)

    # optional touchdown target marker
    target = data.get("target")
    if target is not None:
        tx, tz = float(target[0]), float(target[1] if len(target) > 1 else 0.0)
        radius = float(data.get("target_radius", 6.0))
        bpy.ops.mesh.primitive_cylinder_add(radius=radius, depth=0.4,
                                            location=(tx, 0.0, max(0.0, tz) + 0.2))
        pad = bpy.context.object
        pad.name = "target_pad"
        pad.data.materials.append(make_material("target_pad", (0.42, 0.20, 0.58, 1.0), emission=1.0))
        pad.color = (0.42, 0.20, 0.58, 1.0)
        bpy.ops.mesh.primitive_cylinder_add(radius=radius * 1.6, depth=0.12,
                                            location=(tx, 0.0, max(0.0, tz) + 0.06))
        ring = bpy.context.object
        ring.name = "target_ring"
        ring.data.materials.append(make_material("target_ring", (0.86, 0.88, 0.90, 1.0)))
        ring.color = (0.86, 0.88, 0.90, 1.0)

    def add_curve(name, points, radius, rgba, emission):
        curve_data = bpy.data.curves.new(name, "CURVE")
        curve_data.dimensions = "3D"
        curve_data.bevel_depth = radius
        spline = curve_data.splines.new("POLY")
        spline.points.add(len(points) - 1)
        for index, (x, z) in enumerate(points):
            spline.points[index].co = (x, 0.0, z, 1.0)
        curve_object = bpy.data.objects.new(name, curve_data)
        bpy.context.collection.objects.link(curve_object)
        curve_object.data.materials.append(make_material(name, rgba, emission=emission))
        curve_object.color = rgba
        return curve_object

    # reference trail (optional) and flown trajectory
    if data.get("trail2"):
        add_curve("reference", data["trail2"], 0.02 * float(data.get("trail2_scale", 1.0)),
                  (0.20, 0.55, 0.52, 1.0), 0.3)
    trail = add_curve("trajectory", data["trajectory"],
                      0.035 * float(data.get("trail_scale", 1.0)), (0.08, 0.42, 0.52, 1.0), 0.6)

    # airframe
    mesh = import_airframe(data["airframe"], data.get("airframe_scale", 1.0))
    mesh.data.materials.append(make_material("airframe", (0.95, 0.48, 0.15, 1.0)))
    mesh.color = (1.0, 0.42, 0.05, 1.0)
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

    # camera: follow view (default) or a fixed frame that contains the whole run
    bpy.ops.object.camera_add(location=(0, -10, 4))
    camera = bpy.context.object
    camera.data.type = "ORTHO"
    camera.data.clip_start = 0.05
    camera.data.clip_end = 5000.0
    scene.camera = camera
    if data.get("camera") == "fixed":
        span_x = max(1.0, max(point[0] for point in data["trajectory"]) - min(point[0] for point in data["trajectory"]))
        top = max(1.0, max(point[1] for point in data["trajectory"]))
        mid_x = 0.5 * (max(point[0] for point in data["trajectory"]) + min(point[0] for point in data["trajectory"]))
        camera.data.ortho_scale = 1.3 * span_x + 10.0
        camera.location = (mid_x + 0.35 * span_x, -0.55 * span_x - 12.0, top * 0.8 + 5.0)
        look = __import__("mathutils").Vector((mid_x, 0.0, top * 0.45)) - __import__("mathutils").Vector(camera.location)
        camera.rotation_euler = look.to_track_quat("-Z", "Y").to_euler()
    else:
        camera.data.ortho_scale = 6.5
    return scene, empty, mesh, camera


def aim_camera(camera, pose, fixed=False):
    """Place the orthographic camera at a fixed 3/4 offset from the aircraft (or keep it fixed)."""
    if fixed:
        return
    target = Matrix.Translation((pose["x"], 0.0, pose["z"]))
    camera.location = (pose["x"] + 3.5, -7.5, pose["z"] + 3.2)
    look = target.to_translation() - camera.location
    camera.rotation_euler = look.to_track_quat("-Z", "Y").to_euler()


def render_frame(scene, empty, camera, pose, path, nose_axis):
    loc = Matrix.Translation((pose["x"], 0.0, pose["z"]))
    empty.matrix_world = loc @ orient(pose["theta"], nose_axis)
    aim_camera(camera, pose, fixed=(bpy.context.scene.get("fixed_camera", 0) == 1))
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


def main():
    argv = sys.argv[sys.argv.index("--") + 1:]
    data = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    outdir = Path(argv[1])
    frames_dir = outdir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    scene, empty, mesh, camera = build_scene(data)
    scene["fixed_camera"] = 1 if data.get("camera") == "fixed" else 0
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

