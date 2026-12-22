"""Build one creature from its recipe into a rigged hero .blend.

    tools/build/bl.sh tools/build/make.py -- <id> [fast]        (FAST=1 works too)

Runs tools/build/recipes/<id>.py: it must define build(fast) -> armature object, made with kit.py (and humanoid.py
for anything human-shaped). Writes out/srd-built/<id>/hero.blend and hero.json (parts, triangles, bones, materials).
Conventions (kit.py): metres, Z up, the creature faces -Y, its left is +X, rest pose = the modelling pose.
"""
import bpy, sys, os, json, time, importlib.util
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kit as K

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
mid = argv[0]
FAST = "fast" in argv or os.environ.get("FAST") == "1"
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.environ.get("MF_OUT") or os.path.join(ROOT, "out", "srd-built")
d = os.path.join(OUT, mid)

spec = importlib.util.spec_from_file_location(f"recipe_{mid.replace('-', '_')}", os.path.join(HERE, "recipes", f"{mid}.py"))
rec = importlib.util.module_from_spec(spec)
bpy.ops.wm.read_factory_settings(use_empty=True)
K.SCALE = 1.0; K.DROP = 0.0
t0 = time.time()
spec.loader.exec_module(rec)
arm = rec.build(FAST)
arm.name = "Rig"; arm.data.name = "Rig"
tris = 0; parts = []
for o in bpy.data.objects:
    if o.type == "MESH":
        n = sum(len(p.vertices) - 2 for p in o.data.polygons); tris += n
        parts.append({"name": o.name, "tris": n, "materials": [m.name for m in o.data.materials if m]})
info = {"id": mid, "fast": FAST, "seconds": round(time.time() - t0, 1), "tris": tris, "parts": parts,
        "bones": len(arm.data.bones), "deform_bones": sum(1 for b in arm.data.bones if b.use_deform),
        "height_m": round(max((o.matrix_world @ v.co).z for o in bpy.data.objects if o.type == "MESH" for v in list(o.data.vertices)[::7]), 3),
        "look": getattr(rec, "LOOK", ""), "built": time.strftime("%Y-%m-%d %H:%M")}
path = os.path.join(d, "hero_fast.blend" if FAST else "hero.blend")
K.finish(path)
json.dump(info, open(os.path.join(d, "hero_fast.json" if FAST else "hero.json"), "w"), indent=1)
print("BUILT", mid, "tris", tris, "bones", info["bones"], "height", info["height_m"], "in", info["seconds"], "s", flush=True)
