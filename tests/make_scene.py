"""Build a small test scene: a moving camera, a moving box, a bending sheet and a compositor.

    blender -b --python tests/make_scene.py -- test.blend
"""

import bpy, sys
from math import radians

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.engine = "CYCLES"
sc.render.resolution_x, sc.render.resolution_y = 480, 270
sc.frame_start, sc.frame_end = 1, 12
sc.render.use_motion_blur = True
sc.render.compositor_device = "CPU"  # Works on machines without a display.
sc.view_layers[0].use_pass_mist = True
sc.world = bpy.data.worlds.new("Sky")
sc.world.use_nodes = True
sc.world.node_tree.nodes["Background"].inputs[0].default_value = (0.35, 0.5, 0.8, 1)
sc.world.mist_settings.start, sc.world.mist_settings.depth = 5, 40


def paint(name, color, rough, scale):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nodes, links = m.node_tree.nodes, m.node_tree.links
    bsdf = nodes["Principled BSDF"]
    bsdf.inputs["Roughness"].default_value = rough
    check = nodes.new("ShaderNodeTexChecker")
    where = nodes.new("ShaderNodeTexCoord")
    links.new(where.outputs["Object"], check.inputs["Vector"])
    check.inputs["Scale"].default_value = scale
    check.inputs["Color1"].default_value = (*color, 1)
    check.inputs["Color2"].default_value = (*(c * 0.4 for c in color), 1)
    links.new(check.outputs["Color"], bsdf.inputs["Base Color"])
    return m


def add(op, material, **k):
    op(**k)
    o = bpy.context.object
    o.data.materials.append(material)
    return o


floor = paint("Floor", (0.5, 0.48, 0.45), 0.25, 1.3)
add(bpy.ops.mesh.primitive_plane_add, floor, size=60)
for i in range(7):
    m = paint(f"Block {i}", (0.8 - 0.1 * i, 0.3 + 0.05 * i, 0.1 + 0.1 * i), 0.5, 3)
    o = add(bpy.ops.mesh.primitive_cube_add, m, size=1, location=(i * 1.7 - 5, 3 + i % 3, 1))
    o.scale = (1, 1, 2)
car = add(bpy.ops.mesh.primitive_cube_add, paint("Car", (0.9, 0.6, 0.05), 0.2, 4), size=1)
for frame, x in ((1, -2), (12, -1)):
    car.location = (x, 0.5, 0.5)
    car.keyframe_insert("location", frame=frame)
sheet = add(
    bpy.ops.mesh.primitive_grid_add,
    paint("Sheet", (0.2, 0.6, 0.4), 0.6, 5),
    x_subdivisions=20,
    y_subdivisions=20,
    size=1.6,
    location=(3, 0.5, 1),
)
sheet.rotation_euler[0] = radians(80)
sheet.modifiers.new("Wave", "WAVE").height = 0.2
sun = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN"))
sun.data.energy, sun.data.angle = 3, 0.1
sun.rotation_euler = (0.8, 0.3, 0.5)
sc.collection.objects.link(sun)
cam = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
sc.collection.objects.link(cam)
sc.camera = cam
cam.rotation_euler = (radians(78), 0, 0)
for frame, x in ((1, -0.15), (12, 0.15)):
    cam.location = (x, -8, 2.6)
    cam.keyframe_insert("location", frame=frame)

# A compositor that uses Mist, to prove that it survives.
new_api = hasattr(sc, "compositing_node_group")
if new_api:
    tree = bpy.data.node_groups.new("Comp", "CompositorNodeTree")
    tree.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    sc.compositing_node_group = tree
else:
    sc.use_nodes = True
    tree = sc.node_tree
    tree.nodes.clear()
layers = tree.nodes.new("CompositorNodeRLayers")
over = tree.nodes.new("ShaderNodeMix" if new_api else "CompositorNodeMixRGB")
if new_api:
    over.data_type = "RGBA"
    fac, a, b, result = over.inputs[0], over.inputs[6], over.inputs[7], over.outputs[2]
else:
    fac, a, b, result = *over.inputs[:3], over.outputs[0]
b.default_value = (0.9, 0.5, 0.3, 1)
tree.links.new(layers.outputs["Mist"], fac)
tree.links.new(layers.outputs["Image"], a)
end = tree.nodes.new("NodeGroupOutput" if new_api else "CompositorNodeComposite")
tree.links.new(result, end.inputs["Image"])
bpy.ops.wm.save_as_mainfile(filepath=sys.argv[-1])
