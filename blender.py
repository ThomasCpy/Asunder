import json
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

# run with: blender -b -P blender.py -- output/photos
ARGS = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
FOLDER = Path(ARGS[0] if ARGS else "output/photos").resolve()
FRAMES = 300
FPS = 30
SIZE = (1080, 1920)
ORBIT = 5  # the scene is scaled so the camera sits about 5 m from the subject
PARTICLE = 0.012  # width of a particle in metres
DRIFT = 2.5  # how far particles fly in metres
GLOW = 3  # extra brightness of the particles that look like lamps
FSTOP = 0.4  # lower means more blur


# finds the point all cameras look at, which becomes the origin and the focus
def look_at_point(positions, forwards):
    planes = np.eye(3) - forwards[:, :, None] * forwards[:, None, :]
    return np.linalg.lstsq(planes.sum(0), (planes @ positions[:, :, None]).sum(0)[:, 0], rcond=None)[0]


# builds the matrix that centres, levels and scales the COLMAP world
def level_matrix(positions, ups, center):
    rotation = Vector(ups.mean(0)).rotation_difference(Vector((0, 0, 1))).to_matrix().to_4x4()
    scale = ORBIT / np.median(np.linalg.norm(positions - center, axis=1))
    return Matrix.Scale(scale, 4) @ rotation @ Matrix.Translation(-Vector(center))


# imports the points and gives each one its turn in the dissolve, from left to right
def import_points(level):
    bpy.ops.wm.ply_import(filepath=str(FOLDER / "points.ply"), forward_axis="Y", up_axis="Z")
    cloud = bpy.context.object
    cloud.name = "Particles"
    cloud.data.transform(level)
    xyz = np.empty(len(cloud.data.vertices) * 3, np.float32)
    cloud.data.vertices.foreach_get("co", xyz)
    x = xyz[::3]
    low, high = np.quantile(x, [0.02, 0.98])
    turn = (x - low) / (high - low) + np.random.default_rng(0).normal(0, 0.08, len(x))
    cloud.data.attributes.new("turn", "FLOAT", "POINT").data.foreach_set("value", np.clip(turn, 0, 1).astype(np.float32))
    return cloud


# makes particles shine with their own colour, much more when all channels are nearly white
def make_material():
    material = bpy.data.materials.new("Particle")
    nodes, links = material.node_tree.nodes, material.node_tree.links
    nodes.clear()
    color = nodes.new("ShaderNodeAttribute")
    color.attribute_name = "Col"
    split = nodes.new("ShaderNodeSeparateColor")
    links.new(color.outputs["Color"], split.inputs[0])
    darkest = split.outputs[0]
    for channel in split.outputs[1:]:
        darkest = math(nodes, links, "MINIMUM", darkest, channel)
    lamp = math(nodes, links, "GREATER_THAN", darkest, 0.9)
    emission = nodes.new("ShaderNodeEmission")
    links.new(color.outputs["Color"], emission.inputs["Color"])
    links.new(math(nodes, links, "MULTIPLY_ADD", lamp, GLOW, 1), emission.inputs["Strength"])
    links.new(emission.outputs[0], nodes.new("ShaderNodeOutputMaterial").inputs["Surface"])
    return material


# adds a math node fed by sockets or plain numbers and returns its output
def math(nodes, links, operation, *values, kind="ShaderNodeMath"):
    node = nodes.new(kind)
    node.operation = operation
    for value, socket in zip(values, node.inputs):
        if isinstance(value, bpy.types.NodeSocket):
            links.new(value, socket)
        else:
            socket.default_value = value
    return node.outputs[0]


# turns points into squares facing the camera that fly off when their turn comes
def add_dissolve(cloud, camera, material):
    tree = bpy.data.node_groups.new("Dissolve", "GeometryNodeTree")
    nodes, links = tree.nodes, tree.links
    tree.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    tree.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")

    def slider(name, value):
        node = nodes.new("ShaderNodeValue")
        node.name = node.label = name
        node.outputs[0].default_value = value
        return node.outputs[0]

    dissolve, drift, size = slider("Dissolve", 0), slider("Drift", DRIFT), slider("Particle size", PARTICLE)
    turn = nodes.new("GeometryNodeInputNamedAttribute")
    turn.inputs["Name"].default_value = "turn"
    front = math(nodes, links, "MULTIPLY", dissolve, 1.5)
    away = math(nodes, links, "SUBTRACT", front, turn.outputs[0])
    away = math(nodes, links, "MINIMUM", math(nodes, links, "MAXIMUM", math(nodes, links, "MULTIPLY", away, 2), 0), 1)

    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 0.8
    swirl = math(nodes, links, "SUBTRACT", noise.outputs["Color"], (0.5, 0.5, 0.45), kind="ShaderNodeVectorMath")
    spread = nodes.new("FunctionNodeRandomValue")
    spread.data_type = "FLOAT_VECTOR"
    spread.inputs[0].default_value = (-0.25, -0.25, -0.25)
    spread.inputs[1].default_value = (0.25, 0.25, 0.25)
    direction = math(nodes, links, "ADD", swirl, spread.outputs[0], kind="ShaderNodeVectorMath")
    distance = math(nodes, links, "MULTIPLY", math(nodes, links, "POWER", away, 2), drift)
    fly = nodes.new("ShaderNodeVectorMath")
    fly.operation = "SCALE"
    links.new(direction, fly.inputs[0])
    links.new(distance, fly.inputs["Scale"])

    move = nodes.new("GeometryNodeSetPosition")
    place = nodes.new("GeometryNodeInstanceOnPoints")
    square = nodes.new("GeometryNodeMeshGrid")
    square.inputs["Vertices X"].default_value = square.inputs["Vertices Y"].default_value = 2
    facing = nodes.new("GeometryNodeObjectInfo")
    facing.inputs["Object"].default_value = camera
    realize = nodes.new("GeometryNodeRealizeInstances")
    paint = nodes.new("GeometryNodeSetMaterial")
    paint.inputs["Material"].default_value = material
    links.new(nodes.new("NodeGroupInput").outputs[0], move.inputs["Geometry"])
    links.new(fly.outputs[0], move.inputs["Offset"])
    links.new(move.outputs[0], place.inputs["Points"])
    links.new(square.outputs["Mesh"], place.inputs["Instance"])
    links.new(facing.outputs["Rotation"], place.inputs["Rotation"])
    luck = nodes.new("FunctionNodeRandomValue")
    luck.inputs["Seed"].default_value = 1
    growth = math(nodes, links, "MULTIPLY", away, math(nodes, links, "POWER", luck.outputs[0], 40))  # a rare few grow into big squares
    links.new(math(nodes, links, "MULTIPLY", size, math(nodes, links, "MULTIPLY_ADD", growth, 6, 1)), place.inputs["Scale"])
    links.new(place.outputs[0], realize.inputs[0])
    links.new(realize.outputs[0], paint.inputs[0])
    links.new(paint.outputs[0], nodes.new("NodeGroupOutput").inputs[0])
    cloud.modifiers.new("Dissolve", "NODES").node_group = tree

    for frame, value in ((FRAMES * 0.3, 0), (FRAMES, 1)):
        dissolve.default_value = value
        dissolve.keyframe_insert("default_value", frame=int(frame))


# averages each camera with its neighbours to remove handheld shake
def smooth(values, width=5):
    padded = np.pad(values, ((width // 2, width // 2), (0, 0)), mode="edge")
    return np.stack([np.convolve(column, np.ones(width) / width, "valid") for column in padded.T], 1)


# flies a camera along the real shooting path, focused on the subject
def add_camera(level, positions, ups, forwards, fov):
    focus = bpy.data.objects.new("Focus", None)
    camera = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
    for thing in (focus, camera):
        bpy.context.collection.objects.link(thing)
    camera.data.sensor_fit = "VERTICAL"
    camera.data.angle_y = fov
    camera.data.dof.use_dof = True
    camera.data.dof.focus_object = focus
    camera.data.dof.aperture_fstop = FSTOP
    camera.rotation_mode = "QUATERNION"
    path = [smooth(values) for values in (positions, ups, forwards)]
    turn, previous = level.to_3x3().normalized(), None
    for frame in range(1, FRAMES + 1, 5):
        at = (frame - 1) / (FRAMES - 1) * (len(positions) - 1)
        position, up, forward = [Vector([np.interp(at, range(len(v)), v[:, i]) for i in range(3)]) for v in path]
        back = -(turn @ forward).normalized()
        right = (turn @ up).cross(back).normalized()
        rotation = Matrix((right, back.cross(right), back)).transposed().to_quaternion()
        if previous:
            rotation.make_compatible(previous)
        previous = rotation
        camera.location, camera.rotation_quaternion = level @ position, rotation
        camera.keyframe_insert("location", frame=frame)
        camera.keyframe_insert("rotation_quaternion", frame=frame)
    return camera


# sets a black world, vertical video, true colours and a halo around bright particles
def setup_render(camera):
    scene = bpy.context.scene
    scene.camera = camera
    scene.frame_end = FRAMES
    scene.render.fps = FPS
    scene.render.resolution_x, scene.render.resolution_y = SIZE
    scene.render.filepath = str(FOLDER / "frames" / "frame_")
    scene.view_settings.view_transform = "Standard"
    scene.world = bpy.data.worlds.new("Black")
    scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0
    tree = bpy.data.node_groups.new("Glow", "CompositorNodeTree")
    tree.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    glare = tree.nodes.new("CompositorNodeGlare")
    glare.inputs["Type"].default_value = "Bloom"
    tree.links.new(tree.nodes.new("CompositorNodeRLayers").outputs["Image"], glare.inputs["Image"])
    tree.links.new(glare.outputs["Image"], tree.nodes.new("NodeGroupOutput").inputs[0])
    scene.compositing_node_group = tree


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    cameras = json.loads((FOLDER / "cameras.json").read_text())
    positions, ups, forwards = [np.array([c[key] for c in cameras]) for key in ("position", "up", "forward")]
    level = level_matrix(positions, ups, look_at_point(positions, forwards))
    cloud = import_points(level)
    camera = add_camera(level, positions, ups, forwards, cameras[0]["fov"])
    add_dissolve(cloud, camera, make_material())
    setup_render(camera)
    out = FOLDER / "scene.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(out), compress=True)
    print(f"Done, {len(cloud.data.vertices)} particles in {out}")


if __name__ == "__main__":
    main()
