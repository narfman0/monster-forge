"""Skin stretch per animation clip for built creatures (the forge measures it only for humanoid UAL retargets).

    tools/build/bl.sh tools/build/stretch.py -- <id> [<id> ...]        # writes out/srd-built/<id>/anims/stretch.json
    tools/build/bl.sh tools/build/stretch.py -- --stale --shard=0/3    # every creature without a fresh one (one third)

For each clip in anims/*.glb: pose model_rigged.glb through the clip (every 2nd frame), take each edge's longest
length over its rest length, and record the 99.9th percentile, the count of edges over 5x, and the bones carrying
the worst edges. tools/build/audit.py flags clips over STRETCH_MAX.
"""
import bpy
import json
import os
import sys
import numpy as np

MF = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(MF, "out", "srd-built")


def clip_action(path, before):
    bpy.ops.import_scene.gltf(filepath=path)
    new = [a for a in bpy.data.actions if a not in before]
    for o in [o for o in bpy.context.scene.objects if o.select_get()]:      # drop the clip's own rig and meshes
        bpy.data.objects.remove(o, do_unlink=True)
    return new[0] if new else None


def measure(mid):
    d = os.path.join(OUT, mid)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=os.path.join(d, "model_rigged.glb"))
    arm = next(o for o in bpy.context.scene.objects if o.type == "ARMATURE")
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH" and o.find_armature() is not None]
    if not meshes:
        return {"error": "no skinned mesh"}
    mesh = max(meshes, key=lambda o: len(o.data.vertices))
    me = mesh.data
    E = np.array([e.vertices[:] for e in me.edges])
    rest = np.array([v.co[:] for v in me.vertices])
    L0 = np.linalg.norm(rest[E[:, 0]] - rest[E[:, 1]], axis=1)
    keep = L0 > 1e-3 * float(np.ptp(rest[:, 2]) or 1.0)    # as the forge gate (blender_retarget_ual.py): decimation leaves
    E, L0 = E[keep], L0[keep]                               # near-zero seam edges whose ratio is noise, not tearing
    gi = {g.index: g.name for g in mesh.vertex_groups}
    top = np.full(len(rest), "", object)
    for v in me.vertices:
        if v.groups:
            top[v.index] = gi.get(max(v.groups, key=lambda g: g.weight).group, "")
    res = {}
    sc = bpy.context.scene
    for f in sorted(os.listdir(os.path.join(d, "anims"))):
        if not f.endswith(".glb"):
            continue
        before = set(bpy.data.actions)
        act = clip_action(os.path.join(d, "anims", f), before)
        if act is None:
            continue
        arm.animation_data_create(); arm.animation_data.action = act
        try:
            arm.animation_data.action_slot = act.slots[0]
        except Exception:
            pass
        worst = np.ones(len(E))
        f0, f1 = map(int, act.frame_range)
        for fr in range(f0, f1 + 1, 2):
            sc.frame_set(fr)
            ev = mesh.evaluated_get(bpy.context.evaluated_depsgraph_get())
            m = ev.to_mesh()
            c = np.empty(len(m.vertices) * 3); m.vertices.foreach_get("co", c); c = c.reshape(-1, 3)
            ev.to_mesh_clear()
            worst = np.maximum(worst, np.linalg.norm(c[E[:, 0]] - c[E[:, 1]], axis=1) / L0)
        bad = np.nonzero(worst > 5)[0]
        where = {}
        for i in bad:
            b = top[E[i, 0]] or "?"
            where[b] = where.get(b, 0) + 1
        res[f[:-4]] = {"p999": round(float(np.percentile(worst, 99.9)), 2), "max": round(float(worst.max()), 1),
                       "over5": int(len(bad)), "edges": int(len(E)), "where": dict(sorted(where.items(), key=lambda kv: -kv[1])[:6])}
        arm.animation_data.action = None
    json.dump(res, open(os.path.join(d, "anims", "stretch.json"), "w"), indent=1)
    return res


def targets(args):
    """ids, or --stale (every promoted creature with no stretch.json newer than its model) [--shard i/n]"""
    shard = next((a.split("=", 1)[1] for a in args if a.startswith("--shard=")), "0/1")
    ids = [a for a in args if not a.startswith("--")]
    if "--all" in args:
        ids += [d for d in sorted(os.listdir(OUT)) if os.path.exists(os.path.join(OUT, d, "model_rigged.glb"))]
    elif "--stale" in args:
        for d in sorted(os.listdir(OUT)):
            m, j = os.path.join(OUT, d, "model_rigged.glb"), os.path.join(OUT, d, "anims", "stretch.json")
            if os.path.exists(m) and not (os.path.exists(j) and os.path.getmtime(j) >= os.path.getmtime(m)):
                ids.append(d)
    i, n = map(int, shard.split("/"))
    return ids[i::n]


for mid in targets(sys.argv[sys.argv.index("--") + 1:]):
    try:
        r = measure(mid)
        print("STRETCH", mid, json.dumps({k: (v["p999"], v["over5"]) for k, v in r.items()} if "error" not in r else r), flush=True)
    except Exception as e:                                     # one broken creature must not stop the sweep
        print("STRETCH", mid, "ERROR", repr(e)[:200], flush=True)
