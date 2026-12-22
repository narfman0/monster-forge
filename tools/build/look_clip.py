"""Clip sheet of a promoted built creature: the rigged model in its clips, a few frames each, one row per clip.

    tools/build/bl.sh tools/build/look_clip.py -- <id> [clip ...]        (default: idle walk attack_melee hit death)
    env: PX (tile width, default 300), SPP (default 16)

Reads out/srd-built/<id>/model_rigged.glb + anims/<clip>.glb (rigs face +Y: the camera stands at +Y, three-quarter),
writes out/srd-built/<id>/look/clips_sheet.png.
"""
import bpy, sys, os, math
import numpy as np
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))
argv = sys.argv[sys.argv.index("--") + 1:]
mid = argv[0]; clips = argv[1:] or ["idle", "walk", "attack_melee", "hit", "death"]
PX = int(os.environ.get("PX") or 300); SPP = int(os.environ.get("SPP") or 16)
ROOT = os.path.dirname(os.path.dirname(HERE))
d = os.path.join(os.environ.get("MF_OUT") or os.path.join(ROOT, "out", "srd-built"), mid)
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
bpy.ops.import_scene.gltf(filepath=os.path.join(d, "model_rigged.glb"))
arm = next(o for o in sc.objects if o.type == "ARMATURE")
for o in sc.objects:
    if o.type == "MESH" and o.name.startswith("Icosphere"):
        o.hide_render = True
for a in list(bpy.data.actions):
    bpy.data.actions.remove(a)
keep = set(sc.objects)
acts = {}
for c in clips:
    p = os.path.join(d, "anims", f"{c}.glb")
    if not os.path.exists(p):
        print("NO CLIP", c); continue
    before = set(bpy.data.actions)
    bpy.ops.import_scene.gltf(filepath=p)
    new = [a for a in bpy.data.actions if a not in before]
    for o in list(sc.objects):
        if o not in keep:
            bpy.data.objects.remove(o, do_unlink=True)
    if new:
        acts[c] = new[0]
dg = bpy.context.evaluated_depsgraph_get()
pts = []
for o in sc.objects:
    if o.type == "MESH" and not o.hide_render:
        for v in o.data.vertices:
            pts.append(o.matrix_world @ v.co)
P = np.array(pts); lo, hi = P.min(0), P.max(0); H = hi[2] - lo[2]; ctr = (lo + hi) / 2; s = max(H, hi[0] - lo[0])
bpy.ops.mesh.primitive_plane_add(size=s * 30, location=(0, 0, lo[2]))
g = bpy.data.materials.new("floor"); g.use_nodes = True
g.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.2, 0.2, 0.22, 1)
bpy.context.object.data.materials.append(g)
w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True
w.node_tree.nodes["Background"].inputs[0].default_value = (0.42, 0.45, 0.5, 1); w.node_tree.nodes["Background"].inputs[1].default_value = 0.55
for loc, e in (((-1.2 * s, 2.0 * s, 1.6 * s), 260), ((1.8 * s, 0.6 * s, 0.5 * s), 90), ((0.6 * s, -2.2 * s, 1.6 * s), 220)):
    ld = bpy.data.lights.new("L", "AREA"); ld.energy = e * s * s; ld.size = 1.5 * s
    ob = bpy.data.objects.new("L", ld); sc.collection.objects.link(ob); ob.location = Vector(loc) + Vector(ctr)
    ob.rotation_euler = (Vector(ctr) - ob.location).to_track_quat("-Z", "Y").to_euler()
sc.render.engine = "CYCLES"; sc.cycles.samples = SPP; sc.cycles.use_denoising = True
sc.view_settings.view_transform = "AgX"
LAND = max(hi[0] - lo[0], hi[1] - lo[1]) > 1.25 * H
sc.render.resolution_x = int(PX * 4 / 3) if LAND else PX; sc.render.resolution_y = PX if LAND else int(PX * 4 / 3)
cd = bpy.data.cameras.new("cam"); cam = bpy.data.objects.new("cam", cd); sc.collection.objects.link(cam); sc.camera = cam
cd.lens = 50
tv = cd.sensor_width / 2 / cd.lens
tgt = Vector((ctr[0], ctr[1], lo[2] + 0.45 * H))
dist = (max(1.3 * H / 2 / (0.75 * tv), 1.1 * s / 2 / tv) if LAND else 1.25 * H / 2 / tv) + s * 0.3
cam.location = tgt + Vector((0.55 * dist, 0.83 * dist, 0.25 * H)); cam.rotation_euler = (tgt - cam.location).to_track_quat("-Z", "Y").to_euler()
arm.animation_data_create()
rows = []
for c, act in acts.items():
    arm.animation_data.action = act
    if hasattr(arm.animation_data, "action_slot") and act.slots:
        arm.animation_data.action_slot = act.slots[0]
    f0, f1 = (int(x) for x in act.frame_range)
    tiles = []
    for f in np.linspace(f0, f1, 5).astype(int):
        sc.frame_set(int(f))
        out = os.path.join(d, "look", f"_clip_{c}_{f}.png"); sc.render.filepath = out
        bpy.ops.render.render(write_still=True)
        im = bpy.data.images.load(out); tiles.append(np.array(im.pixels[:], np.float32).reshape(im.size[1], im.size[0], 4)); bpy.data.images.remove(im)
        os.remove(out)
    rows.append(np.concatenate(tiles, 1)); print("CLIP", c, f0, f1, flush=True)
sheet = np.concatenate(rows[::-1], 0)
img = bpy.data.images.new("s", sheet.shape[1], sheet.shape[0], alpha=True); img.pixels = sheet.ravel()
img.filepath_raw = os.path.join(d, "look", "clips_sheet.png"); img.file_format = "PNG"; img.save()
print("SHEET", img.filepath_raw)
