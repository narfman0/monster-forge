"""Look sheet of a built creature: several views, rendered in Cycles, tiled into one image.

    tools/build/bl.sh tools/build/look.py -- <id> [hero|hero_fast|game] [views...]
    views: front q left back qb head top       (default: front q left back head)
    env: PX (tile width, default 360), SPP (samples, default 24), DEVICE (CPU|OPTIX|CUDA)

Reads out/srd-built/<id>/hero.blend (or the exported game.glb), writes out/srd-built/<id>/look/<what>_<view>.png
and look/<what>_sheet.png. The creature faces -Y as built; a game.glb faces +Y and is turned back.
"""
import bpy, sys, os, math
import numpy as np
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))
argv = sys.argv[sys.argv.index("--") + 1:]
mid = argv[0]
what = argv[1] if len(argv) > 1 and argv[1] in ("hero", "hero_fast", "game") else "hero"
views = [a for a in argv[1:] if a not in ("hero", "hero_fast", "game")] or (os.environ.get("VIEWS") or "front q left back head").split()
PX = int(os.environ.get("PX") or 360); SPP = int(os.environ.get("SPP") or 24)
ROOT = os.path.dirname(os.path.dirname(HERE))
d = os.path.join(os.environ.get("MF_OUT") or os.path.join(ROOT, "out", "srd-built"), mid)
os.makedirs(os.path.join(d, "look"), exist_ok=True)

if what == "game":
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=os.path.join(d, "game.glb"))
    from mathutils import Matrix
    for o in bpy.context.scene.objects:
        if o.parent is None:
            o.matrix_world = Matrix.Rotation(math.pi, 4, "Z") @ o.matrix_world   # glTF +Y forward back to -Y (importer uses quaternions)
        if o.type == "MESH" and o.name.startswith("Icosphere"):
            o.hide_render = True
else:
    bpy.ops.wm.open_mainfile(filepath=os.path.join(d, what + ".blend"))
sc = bpy.context.scene
for o in list(sc.objects):
    if o.type in ("CAMERA", "LIGHT"):
        bpy.data.objects.remove(o, do_unlink=True)
bpy.context.view_layer.update()
dg = bpy.context.evaluated_depsgraph_get()
pts = []
for o in sc.objects:
    if o.type == "MESH" and not o.hide_render:
        me = o.evaluated_get(dg).to_mesh()
        co = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", co)
        M = np.array(o.matrix_world); co = co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
        pts.append(co[::max(1, len(co) // 20000)])
        o.evaluated_get(dg).to_mesh_clear()
P = np.concatenate(pts); lo, hi = P.min(0), P.max(0)
H = hi[2] - lo[2]; ctr = (lo + hi) / 2; size = max(H, hi[0] - lo[0], hi[1] - lo[1])
# head: the topmost tenth of the points on the -Y half, or the armature's head bone when there is one
fr = P[P[:, 1] < np.percentile(P[:, 1], 6)]                 # no head bone: the front of the creature
head = Vector(fr.mean(0)) if len(fr) else Vector((ctr[0], ctr[1], hi[2] - 0.12 * H))
for o in sc.objects:
    if o.type == "ARMATURE":
        for nm in ("head", "Head", "DEF-head"):
            if nm in o.pose.bones:
                b = o.pose.bones[nm]; head = o.matrix_world @ ((b.head + b.tail) / 2); break

bpy.ops.mesh.primitive_plane_add(size=max(40, size * 20), location=(0, 0, lo[2]))
g = bpy.data.materials.new("floor"); g.use_nodes = True
g.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.2, 0.2, 0.22, 1)
g.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.8
bpy.context.object.data.materials.append(g)
w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True
bg = w.node_tree.nodes["Background"]; bg.inputs[0].default_value = (0.42, 0.45, 0.5, 1); bg.inputs[1].default_value = 0.3


def light(loc, energy, sz, kind="AREA"):
    ld = bpy.data.lights.new("L", kind); ld.energy = energy
    if kind == "AREA":
        ld.size = sz
    ob = bpy.data.objects.new("L", ld); sc.collection.objects.link(ob)
    ob.location = Vector(loc)
    dv = Vector(ctr) - ob.location
    ob.rotation_euler = dv.to_track_quat("-Z", "Y").to_euler()


s = size
light((ctr[0] - 1.2 * s, ctr[1] - 2.0 * s, ctr[2] + 1.6 * s), 130 * s * s, 1.6 * s)          # key, front left
light((ctr[0] + 1.8 * s, ctr[1] - 0.6 * s, ctr[2] + 0.5 * s), 40 * s * s, 1.6 * s)           # fill, right
light((ctr[0] + 0.6 * s, ctr[1] + 2.2 * s, ctr[2] + 1.6 * s), 140 * s * s, 1.2 * s)          # rim, behind
sc.render.engine = "CYCLES"; sc.cycles.samples = SPP; sc.cycles.use_denoising = True
sc.cycles.device = "GPU" if os.environ.get("DEVICE", "CPU") != "CPU" else "CPU"
if sc.cycles.device == "GPU":
    pr = bpy.context.preferences.addons["cycles"].preferences
    pr.compute_device_type = os.environ["DEVICE"]; pr.get_devices()
    for dv in pr.devices:
        dv.use = True
sc.view_settings.view_transform = "AgX"
LAND = max(hi[0] - lo[0], hi[1] - lo[1]) > 1.25 * (hi[2] - lo[2])      # long creatures: landscape frames
sc.render.resolution_x = int(PX * 4 / 3) if LAND else PX; sc.render.resolution_y = PX if LAND else int(PX * 4 / 3)
sc.render.image_settings.file_format = "PNG"; sc.render.film_transparent = False
cd = bpy.data.cameras.new("cam"); cam = bpy.data.objects.new("cam", cd); sc.collection.objects.link(cam); sc.camera = cam
cd.lens = 85; cd.clip_start = 0.01 * s; cd.clip_end = 100 * s
tv = cd.sensor_width / 2 / cd.lens                     # the long side of the frame gets the sensor width
tvH, tvW = (0.75 * tv, tv) if LAND else (tv, 0.75 * tv)
mid_ = Vector((ctr[0], ctr[1], lo[2] + 0.5 * H))
wx, wy = hi[0] - lo[0], hi[1] - lo[1]


def dist_for(across, depth):
    """Camera distance that fits the height and the width seen across the frame."""
    return max(1.12 * H / 2 / tvH, 1.12 * across / 2 / tvW) + depth / 2


dist = dist_for(max(wx, wy), max(wx, wy))
hd = max(0.35 * H if H < 3 else 0.25 * H, 0.18)
df, ds, dq = dist_for(wx, wy), dist_for(wy, wx), dist_for(0.75 * (wx + wy), 0.75 * (wx + wy))
CAMS = {"front": (mid_ + Vector((0, -df, 0.08 * H)), mid_), "back": (mid_ + Vector((0, df, 0.08 * H)), mid_),
        "left": (mid_ + Vector((ds, 0, 0.08 * H)), mid_),
        "q": (mid_ + Vector((0.64 * dq, -0.77 * dq, 0.2 * H if H > 0.35 * max(wx, wy) else 0.55 * dq)), mid_),   # flat creatures: from above
        "qb": (mid_ + Vector((-0.64 * dq, 0.77 * dq, 0.25 * H)), mid_), "top": (mid_ + Vector((0, -0.6 * dist, 0.9 * dist)), mid_),
        "head": (head + Vector((0.35 * hd, -1.0 * hd * 3.2, 0.05 * hd)), head)}
tiles = []
for v in views:
    loc, tgt = CAMS[v]
    cam.location = loc; cam.rotation_euler = (tgt - loc).to_track_quat("-Z", "Y").to_euler()
    out = os.path.join(d, "look", f"{what}_{v}.png")
    sc.render.filepath = out
    bpy.ops.render.render(write_still=True)
    im = bpy.data.images.load(out); a = np.array(im.pixels[:], dtype=np.float32).reshape(im.size[1], im.size[0], 4)
    tiles.append(a); bpy.data.images.remove(im)
    print("VIEW", v, out, flush=True)
sheet = np.concatenate(tiles, axis=1)
img = bpy.data.images.new("sheet", sheet.shape[1], sheet.shape[0], alpha=True)
img.pixels = sheet.ravel(); img.filepath_raw = os.path.join(d, "look", f"{what}_sheet.png"); img.file_format = "PNG"; img.save()
print("SHEET", img.filepath_raw, flush=True)
