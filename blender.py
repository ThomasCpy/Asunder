import json
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Color, Matrix, Vector

sys.path.append(str(Path(__file__).resolve().parent))
from scene import UNIT, Scene

# run with: blender -b -P blender.py -- output/photos
ARGS = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
FOLDER = Path(ARGS[0] if ARGS else "output/photos").resolve()
FRAMES = 300
FPS = 30
SIZE = (1920, 1080)  # width and height of the video, any even numbers work
SCALE = 100  # percentage of SIZE, lower for quick tests
VIDEO = False  # True writes clip.mp4, False writes one image per frame
PARTICLE = 0.012  # width of a particle in metres
DRIFT = 2.5  # how far particles fly in metres
EFFECT = 1  # 0 keeps the scene solid, 1 gives floating squares and the final dissolve
GLITCH = 1  # 0 removes the tearing, colour split and cuts, 1 gives full hits on the beat
LOOSE = 0.03  # share of particles always floating around the scene
BPM = 150  # tempo of the track, glitches land on every second beat
CUT = 4  # beats between two camera cuts
GLOW = 1  # extra brightness of the particles that look like lamps
FSTOP = 0.4  # lower means more blur
BACKGROUND = "#000000"  # colour behind the particles
CAMERA = []  # one camera per frame from the app, empty follows the shooting path
if (FOLDER / "look.json").exists():
    globals().update(json.loads((FOLDER / "look.json").read_text()))  # values chosen in the app replace the ones above


# gives the frame where a beat lands
def beat_frame(beat):
    return 1 + round(beat * 60 / BPM * FPS)


# imports the points and gives each one its turn in the final dissolve, left to right or near to far in a scene
def import_points(scene):
    bpy.ops.wm.ply_import(filepath=str(FOLDER / "points.ply"), forward_axis="Y", up_axis="Z")
    cloud = bpy.context.object
    cloud.name = "Particles"
    cloud.data.transform(Matrix.Scale(scene.scale, 4) @ Matrix(scene.rotation).to_4x4() @ Matrix.Translation(-Vector(scene.center)))
    xyz = np.empty(len(cloud.data.vertices) * 3, np.float32)
    cloud.data.vertices.foreach_get("co", xyz)
    x = np.log(np.linalg.norm(xyz.reshape(-1, 3), axis=1) + 1e-6) if scene.inside else xyz[::3]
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


# turns points into squares facing the camera that float, tear on the beat and fly off at the end
def add_dissolve(cloud, camera, material, inside):
    tree = bpy.data.node_groups.new("Dissolve", "GeometryNodeTree")
    nodes, links = tree.nodes, tree.links
    tree.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    tree.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")

    def slider(name, value):
        node = nodes.new("ShaderNodeValue")
        node.name = node.label = name
        node.outputs[0].default_value = value
        return node.outputs[0]

    def calc(operation, *values):
        return math(nodes, links, operation, *values)

    def vector(operation, *values):
        return math(nodes, links, operation, *values, kind="ShaderNodeVectorMath")

    def scaled(direction, amount):
        node = nodes.new("ShaderNodeVectorMath")
        node.operation = "SCALE"
        links.new(direction, node.inputs[0])
        links.new(amount, node.inputs["Scale"])
        return node.outputs[0]

    def length(value):
        node = nodes.new("ShaderNodeVectorMath")
        node.operation = "LENGTH"
        links.new(value, node.inputs[0])
        return node.outputs["Value"]

    def luck(seed):
        node = nodes.new("FunctionNodeRandomValue")
        node.inputs["Seed"].default_value = seed
        return node.outputs[0]

    effect, dissolve, glitch = slider("Effect", EFFECT), slider("Dissolve", 0), slider("Glitch", 0)
    drift, size, loose = slider("Drift", DRIFT), slider("Particle size", PARTICLE), slider("Loose", LOOSE)
    time = nodes.new("GeometryNodeInputSceneTime")
    step = calc("FLOOR", calc("DIVIDE", time.outputs["Frame"], 2))  # glitches change every 2 frames

    # how far each particle has left its place, from 0 to 1
    turn = nodes.new("GeometryNodeInputNamedAttribute")
    turn.inputs["Name"].default_value = "turn"
    leaving = calc("MULTIPLY", calc("SUBTRACT", calc("MULTIPLY", dissolve, 1.5), turn.outputs[0]), 2)
    floating = calc("MULTIPLY", calc("LESS_THAN", luck(1), loose), calc("ADD", luck(2), 0.3))
    burst = calc("MULTIPLY", calc("LESS_THAN", luck(3), 0.1), calc("MULTIPLY", glitch, 0.6))
    away = calc("MINIMUM", calc("MAXIMUM", calc("MULTIPLY", calc("MAXIMUM", leaving, floating), effect), burst), 1)

    # particles swirl away and keep moving slowly
    position = nodes.new("GeometryNodeInputPosition").outputs[0]
    reach = slider("Reach", 1)
    if inside:  # distant particles are bigger and fly further, so that they look the same as near ones
        reach = calc("MAXIMUM", calc("DIVIDE", length(position), UNIT), 1)
    around = scaled(position, calc("DIVIDE", 1, reach))
    noise = nodes.new("ShaderNodeTexNoise")
    noise.noise_dimensions = "4D"
    noise.inputs["Scale"].default_value = 0.8
    links.new(around, noise.inputs["Vector"])
    links.new(calc("MULTIPLY", time.outputs["Seconds"], 0.15), noise.inputs["W"])
    spread = nodes.new("FunctionNodeRandomValue")
    spread.data_type = "FLOAT_VECTOR"
    spread.inputs[0].default_value = (-0.5, -0.5, -0.5)
    spread.inputs[1].default_value = (0.5, 0.5, 0.5)
    direction = vector("ADD", vector("SUBTRACT", noise.outputs["Color"], (0.5, 0.5, 0.45)), spread.outputs[0])
    fly = scaled(direction, calc("MULTIPLY", calc("MULTIPLY", calc("POWER", away, 2), drift), reach))

    # horizontal slices of the scene jump sideways during a glitch
    height = nodes.new("ShaderNodeSeparateXYZ")
    links.new(around, height.inputs[0])
    dice = nodes.new("ShaderNodeTexWhiteNoise")
    dice.noise_dimensions = "2D"
    seed = nodes.new("ShaderNodeCombineXYZ")
    links.new(calc("FLOOR", calc("MULTIPLY", height.outputs["Z"], 5)), seed.inputs["X"])
    links.new(step, seed.inputs["Y"])
    links.new(seed.outputs[0], dice.inputs["Vector"])
    jump = calc("MULTIPLY", calc("GREATER_THAN", dice.outputs["Value"], 0.5), calc("SUBTRACT", dice.outputs["Value"], 0.75))
    facing = nodes.new("GeometryNodeObjectInfo")
    facing.inputs["Object"].default_value = camera
    sideways = nodes.new("FunctionNodeRotateVector")
    sideways.inputs["Vector"].default_value = (1, 0, 0)
    links.new(facing.outputs["Rotation"], sideways.inputs["Rotation"])
    tear = scaled(sideways.outputs[0], calc("MULTIPLY", calc("MULTIPLY", calc("MULTIPLY", jump, glitch), 4), reach))

    move = nodes.new("GeometryNodeSetPosition")
    place = nodes.new("GeometryNodeInstanceOnPoints")
    square = nodes.new("GeometryNodeMeshGrid")
    square.inputs["Vertices X"].default_value = square.inputs["Vertices Y"].default_value = 2
    realize = nodes.new("GeometryNodeRealizeInstances")
    paint = nodes.new("GeometryNodeSetMaterial")
    paint.inputs["Material"].default_value = material
    growth = calc("MULTIPLY", away, calc("POWER", luck(4), 40))  # a rare few grow into big squares
    links.new(nodes.new("NodeGroupInput").outputs[0], move.inputs["Geometry"])
    links.new(vector("ADD", fly, tear), move.inputs["Offset"])
    links.new(move.outputs[0], place.inputs["Points"])
    links.new(square.outputs["Mesh"], place.inputs["Instance"])
    links.new(facing.outputs["Rotation"], place.inputs["Rotation"])
    links.new(calc("MULTIPLY", calc("MULTIPLY", size, reach), calc("MULTIPLY_ADD", growth, 6, 1)), place.inputs["Scale"])
    links.new(place.outputs[0], realize.inputs[0])
    links.new(realize.outputs[0], paint.inputs[0])
    links.new(paint.outputs[0], nodes.new("NodeGroupOutput").inputs[0])
    cloud.modifiers.new("Dissolve", "NODES").node_group = tree

    for frame, value in ((FRAMES * 0.85, 0), (FRAMES, 0.8)):
        dissolve.default_value = value
        dissolve.keyframe_insert("default_value", frame=int(frame))
    key_glitch(glitch, GLITCH)


# keys a value that hits on every second beat, hardest on the cuts, and is gone 8 frames later
def key_glitch(socket, strength):
    beat = 2
    while beat_frame(beat) < FRAMES:
        hit = strength if beat % CUT == 0 else strength / 2
        for delay, value in ((-1, 0), (0, hit), (4, hit / 2), (8, 0)):
            socket.default_value = value
            socket.keyframe_insert("default_value", frame=beat_frame(beat) + delay)
        beat += 2


# averages each camera with its neighbours to remove handheld shake
def smooth(values, width=5):
    padded = np.pad(values, ((width // 2, width // 2), (0, 0)), mode="edge")
    return np.stack([np.convolve(column, np.ones(width) / width, "valid") for column in padded.T], 1)


# cuts between real shooting positions on the beat, or follows the whole path smoothly without glitches
def add_camera(scene):
    positions, ups, forwards, fov = scene.positions, scene.ups, scene.forwards, scene.fov
    focus = bpy.data.objects.new("Focus", None)
    camera = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
    for thing in (focus, camera):
        bpy.context.collection.objects.link(thing)
    camera.data.sensor_fit = "VERTICAL"
    camera.data.angle_y = fov
    camera.data.dof.use_dof = True
    camera.data.dof.focus_object = focus
    camera.data.dof.aperture_fstop = FSTOP
    camera.data.clip_start, camera.data.clip_end = 0.05, 10_000
    if scene.inside:  # no subject to focus on, so the focus stays at the distance of the surroundings
        camera.data.dof.focus_object = None
        camera.data.dof.focus_distance = UNIT * 1.5
        camera.data.dof.aperture_fstop = FSTOP * 3
    camera.rotation_mode = "QUATERNION"
    if CAMERA:
        previous = None
        for frame, c in enumerate(CAMERA, 1):
            rotation = Vector(c["forward"]).to_track_quat("-Z", "Y")
            if previous:
                rotation.make_compatible(previous)
            previous = rotation
            camera.location, camera.rotation_quaternion = c["position"], rotation
            camera.keyframe_insert("location", frame=frame)
            camera.keyframe_insert("rotation_quaternion", frame=frame)
        return camera
    path = [smooth(values) for values in (positions, ups, forwards)]
    previous = None
    keys = [(frame, (frame - 1) / (FRAMES - 1) * (len(positions) - 1), 1) for frame in range(1, FRAMES + 1, 5)]
    if GLITCH:
        shots = [beat_frame(b) for b in range(0, 1000, CUT) if beat_frame(b) < FRAMES] + [FRAMES + 1]
        keys = []
        for i, (start, end) in enumerate(zip(shots, shots[1:])):
            first = i * 0.382 % 1 * (len(positions) - 3)  # golden ratio steps keep neighbouring shots far apart
            keys += [(start, first, 1), (end - 1, first + 2, 0.85)]
    for frame, at, distance in keys:
        position, up, forward = [Vector([np.interp(at, range(len(v)), v[:, i]) for i in range(3)]) for v in path]
        back = -forward.normalized()
        right = up.cross(back).normalized()
        rotation = Matrix((right, back.cross(right), back)).transposed().to_quaternion()
        if previous:
            rotation.make_compatible(previous)
        previous = rotation
        camera.location, camera.rotation_quaternion = position * (1 if scene.inside else distance), rotation
        camera.keyframe_insert("location", frame=frame)
        camera.keyframe_insert("rotation_quaternion", frame=frame)
    return camera


# sets the background, the video format, true colours, a soft halo and a colour split on glitches
def setup_render(camera):
    scene = bpy.context.scene
    scene.camera = camera
    scene.frame_end = FRAMES
    scene.render.fps = FPS
    scene.render.resolution_x, scene.render.resolution_y = SIZE
    scene.render.resolution_percentage = SCALE
    scene.render.filepath = str(FOLDER / "frames" / "frame_")
    if VIDEO:
        scene.render.filepath = str(FOLDER / "clip.mp4")
        scene.render.image_settings.media_type = "VIDEO"
        scene.render.image_settings.file_format = "FFMPEG"
        scene.render.ffmpeg.format = "MPEG4"
        scene.render.ffmpeg.codec = "H264"
        scene.render.ffmpeg.constant_rate_factor = "HIGH"
    scene.view_settings.view_transform = "Standard"
    scene.world = bpy.data.worlds.new("Black")
    red, green, blue = [int(BACKGROUND[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    scene.world.node_tree.nodes["Background"].inputs["Color"].default_value = (*Color((red, green, blue)).from_srgb_to_scene_linear(), 1)
    scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 1
    tree = bpy.data.node_groups.new("Glow", "CompositorNodeTree")
    tree.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    glare = tree.nodes.new("CompositorNodeGlare")
    glare.inputs["Type"].default_value = "Bloom"
    tree.links.new(tree.nodes.new("CompositorNodeRLayers").outputs["Image"], glare.inputs["Image"])
    glare.inputs["Strength"].default_value = 0.3
    split = tree.nodes.new("CompositorNodeLensdist")
    tree.links.new(glare.outputs["Image"], split.inputs["Image"])
    tree.links.new(split.outputs["Image"], tree.nodes.new("NodeGroupOutput").inputs[0])
    key_glitch(split.inputs["Dispersion"], 0.03 * GLITCH)
    scene.compositing_node_group = tree


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.edit.keyframe_new_interpolation_type = "LINEAR"
    scene = Scene(FOLDER)
    cloud = import_points(scene)
    camera = add_camera(scene)
    add_dissolve(cloud, camera, make_material(), scene.inside)
    setup_render(camera)
    out = FOLDER / "scene.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(out), compress=True)
    print(f"Done, {len(cloud.data.vertices)} particles in {out}")


if __name__ == "__main__":
    main()
