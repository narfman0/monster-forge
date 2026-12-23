"""Game export of a built creature: hero .blend -> one skinned, UV-mapped, texture-baked mesh -> game.glb.

    tools/build/bl.sh tools/build/export_game.py -- <id> [tris] [tex]          (TEX=2048 also works)

1. every mesh of hero.blend (rigid bone-parented props become skinned to that bone) is copied and joined: "hi";
2. a copy of each part is decimated (Collapse, X symmetry) to its share of the budget (by surface area, faces and
   hands weighted up; every closed piece such as an eye or tooth keeps ISL_MIN tris) and joined: "low"; skin weights
   ride along, then are limited to 4 and normalised;
3. low is unwrapped (smart project on a smoothed copy, except small pieces the smoothing would collapse to a point;
   faces left with no UV area are re-unwrapped; the head's islands scaled up for texel density, packed);
4. Cycles bakes hi onto low through a cage (each piece reaches out at most a quarter of its own size, so eyes and
   teeth don't bake the lid or gum): base colour, roughness, metallic, emission (through an Emission swap of each input),
   tangent-space normal (with the materials' bump), ambient occlusion; packed ORM (R occlusion, G rough, B metal);
5. the low mesh gets one glTF-ready material, the rig is turned to face +Y, game.glb + game.json are written.
Budget: TRI_BUDGET_BY_SIZE x 2.5 (cinematic) from the registry size unless given; texture 2048 (tiny, small) or 4096.
"""
import bpy, bmesh, sys, os, json, math, time
import numpy as np
from mathutils import Matrix

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
argv = sys.argv[sys.argv.index("--") + 1:]
mid = argv[0]
d = os.path.join(os.environ.get("MF_OUT") or os.path.join(ROOT, "out", "srd-built"), mid)
reg = json.load(open(os.path.join(ROOT, "data", "registry", "srd-5.2.1.json")))
reg = reg if isinstance(reg, list) else reg.get("monsters", list(reg.values()))
mon = next(r for r in reg if r["id"] == mid)
BUDGET = {"tiny": 5000, "small": 8000, "medium": 12000, "large": 15000, "huge": 20000, "gargantuan": 25000}
TRIS = int(argv[1]) if len(argv) > 1 else int(BUDGET[mon["size"]] * 2.5)
TEX = int(argv[2]) if len(argv) > 2 else int(os.environ.get("TEX") or (2048 if mon["size"] in ("tiny", "small") else 4096))
t0 = time.time()
bpy.ops.wm.open_mainfile(filepath=os.path.join(d, "hero.blend"))
sc = bpy.context.scene
arm = next(o for o in sc.objects if o.type == "ARMATURE")
log = lambda *a: print("EXPORT", *a, round(time.time() - t0, 1), "s", flush=True)


def select(objs, active=None):
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = active or objs[0]


# ---------------------------------------------------------------- 1. hi
src = [o for o in sc.objects if o.type == "MESH" and not o.hide_render]
proxies = {o["game_proxy_for"]: o for o in sc.objects if o.type == "MESH" and "game_proxy_for" in o}
for o in src:
    if o.parent_type == "BONE":                                  # a rigid prop: skin it to its bone
        mw = o.matrix_world.copy(); bn = o.parent_bone
        o.parent = None; o.matrix_world = mw
        g = o.vertex_groups.new(name=bn); g.add(list(range(len(o.data.vertices))), 1.0, "REPLACE")
        md = o.modifiers.new("Armature", "ARMATURE"); md.object = arm
parts = []
proxy_parts = {}


def flat_copy(o):
    c = o.copy(); c.data = o.data.copy(); sc.collection.objects.link(c)
    c.hide_render = False; c.hide_set(False)
    c.parent = None; c.matrix_world = o.matrix_world.copy()
    select([c])
    for md in list(c.modifiers):
        if md.type == "ARMATURE":
            c.modifiers.remove(md)
        else:
            bpy.ops.object.modifier_apply(modifier=md.name)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    return c


for name, px in proxies.items():
    proxy_parts[name] = flat_copy(px)
for o in src:
    c = o.copy(); c.data = o.data.copy(); sc.collection.objects.link(c)
    c.parent = None; c.matrix_world = o.matrix_world.copy()
    select([c])
    for md in list(c.modifiers):
        if md.type == "ARMATURE":
            c.modifiers.remove(md)
        else:
            bpy.ops.object.modifier_apply(modifier=md.name)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    parts.append(c)
    o.hide_render = True; o.hide_set(True)


def area(o):
    bm = bmesh.new(); bm.from_mesh(o.data); a = sum(f.calc_area() for f in bm.faces); bm.free()
    return a


def tris(o):
    return sum(len(p.vertices) - 2 for p in o.data.polygons)


hi_tris = sum(tris(o) for o in parts)
w = {}
for o in parts:
    n = o.name.lower()
    k = 3.0 if "head" in n else 1.6 if ("hand" in n or "claw" in n) else 1.0
    w[o.name] = k * area(o) ** 0.8
tot = sum(w.values())


def vert_islands(me):
    """Connected-component label of every vertex (min-label propagation over the edges)."""
    nv = len(me.vertices)
    ev = np.empty(len(me.edges) * 2, np.int64); me.edges.foreach_get("vertices", ev); ev = ev.reshape(-1, 2)
    lab = np.arange(nv)
    while len(ev):
        m = np.minimum(lab[ev[:, 0]], lab[ev[:, 1]])
        new = lab.copy(); np.minimum.at(new, ev[:, 0], m); np.minimum.at(new, ev[:, 1], m)
        new = new[new]
        if np.array_equal(new, lab):
            break
        lab = new
    return lab


# small closed pieces (eyes, teeth, claws) got the 60-tri part minimum shared between all of a part's pieces: a row of
# teeth collapsed to 4-tri slivers. Every piece keeps ISL_MIN tris (or all it has), within ISL_CAP of the budget.
ISL_MIN, ISL_CAP = 48, 0.15
base, floor = {}, {}
for o in parts:
    nt = tris(o)
    isl = len(np.unique(vert_islands(o.data))) if nt < 60000 else 1
    floor[o.name] = min(nt, ISL_MIN * isl)
# the floors come out of the budget, not on top of it (tiny creatures ended 6-15% over: rat 13207 / 12500)
avail = TRIS * 0.97                                              # Collapse lands a little over its ratio
for _ in range(3):
    for o in parts:
        base[o.name] = max(60, avail * w[o.name] / tot)
    extra = sum(max(0.0, floor[k] - base[k]) for k in base)
    fk = min(1.0, ISL_CAP * TRIS / extra) if extra > 0 else 1.0
    avail = max(0.5 * TRIS, TRIS * 0.97 - fk * extra - 60 * len(parts) * 0.5)
lows = []
for o in parts:
    srcname = o.name.rsplit(".", 1)[0]
    if srcname in proxy_parts:                                   # reduce the smooth proxy, bake the hero surface onto it
        lo = proxy_parts.pop(srcname)
    else:
        lo = o.copy(); lo.data = o.data.copy(); sc.collection.objects.link(lo)
    target = base[o.name] + fk * max(0.0, floor[o.name] - base[o.name])
    ratio = min(1.0, target / max(1, tris(lo)))
    select([lo])
    if ratio < 0.999:                                            # Collapse never touches a non-manifold edge (surface nets
        bm = bmesh.new(); bm.from_mesh(lo.data)                  # pinch points): split them or dense fans keep the budget
        nm = [e for e in bm.edges if not e.is_manifold and not e.is_boundary]
        if nm:
            bmesh.ops.split_edges(bm, edges=nm); bm.to_mesh(lo.data)
        bm.free()
        md = lo.modifiers.new("dec", "DECIMATE"); md.decimate_type = "COLLAPSE"; md.ratio = ratio
        md.use_symmetry = True; md.symmetry_axis = "X"; md.use_collapse_triangulate = True
        bpy.context.view_layer.update()
        dg = bpy.context.evaluated_depsgraph_get()
        got = len(lo.evaluated_get(dg).data.polygons)
        if got > 1.3 * target:                                   # an asymmetric surface (fur): symmetry stalls the collapse
            md.use_symmetry = False
        bpy.ops.object.modifier_apply(modifier=md.name)
    lows.append(lo)
select(parts); bpy.ops.object.join(); hi = bpy.context.object; hi.name = "Hi"
select(lows); bpy.ops.object.join(); low = bpy.context.object; low.name = mid
low_tris = tris(low)
log("hi", hi_tris, "tris ->", low_tris)
for a in [a for a in low.data.attributes if not a.name.startswith(".") and a.name not in ("position", "sharp_face", "material_index")]:
    try:
        low.data.attributes.remove(a)
    except Exception:
        pass
select([low])
bpy.ops.object.vertex_group_limit_total(limit=4)
bpy.ops.object.vertex_group_normalize_all(lock_active=False)
bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT")
bpy.ops.mesh.normals_make_consistent(inside=False)
bpy.ops.object.mode_set(mode="OBJECT")


def orient_islands(me):
    """Flip every connected piece whose signed volume is negative (normals_make_consistent can turn a big decimated
    body inside-out, which renders black in the game and bakes black AO). Returns how many pieces were flipped."""
    lab = vert_islands(me)
    n = len(me.polygons)
    ls = np.empty(n, np.int64); me.polygons.foreach_get("loop_start", ls)
    lv = np.empty(len(me.loops), np.int64); me.loops.foreach_get("vertex_index", lv)
    isl = lab[lv[ls]]
    c = np.empty(n * 3); me.polygons.foreach_get("center", c)
    nr = np.empty(n * 3); me.polygons.foreach_get("normal", nr)
    ar = np.empty(n); me.polygons.foreach_get("area", ar)
    contrib = np.einsum("ij,ij->i", c.reshape(-1, 3), nr.reshape(-1, 3)) * ar
    keys, inv = np.unique(isl, return_inverse=True)
    vol = np.bincount(inv, weights=contrib)
    bad = np.nonzero(vol < 0)[0]
    if len(bad):
        flip = np.isin(inv, bad)
        bm = bmesh.new(); bm.from_mesh(me); bm.faces.ensure_lookup_table()
        bmesh.ops.reverse_faces(bm, faces=[bm.faces[i] for i in np.nonzero(flip)[0]])
        bm.to_mesh(me); bm.free(); me.update()
    return len(bad), len(keys)


_fl = orient_islands(low.data)
log("orient: flipped", _fl[0], "of", _fl[1], "pieces")
low.data.shade_smooth()

# ---------------------------------------------------------------- 3. UVs
while low.data.uv_layers:
    low.data.uv_layers.remove(low.data.uv_layers[0])
low.data.uv_layers.new(name="UVMap")
# unwrap a smoothed copy of the surface: fur and folds would cut it into one island per triangle
co = np.empty(len(low.data.vertices) * 3, np.float32); low.data.vertices.foreach_get("co", co)
md = low.modifiers.new("uvsmooth", "LAPLACIANSMOOTH"); md.iterations = 40; md.lambda_factor = 1.0; md.use_volume_preserve = True
md.use_normalized = True
md2 = low.modifiers.new("uvsmooth2", "SMOOTH"); md2.iterations = 20; md2.factor = 0.8
bpy.ops.object.modifier_apply(modifier=md.name); bpy.ops.object.modifier_apply(modifier=md2.name)
# smoothing shrinks a small closed piece (eye, tooth, claw, horn) to a point and smart project then gives it a zero-area
# UV island: the whole eye samples one texel (a black pupil) and teeth go black. Such pieces unwrap unsmoothed.
_lab = vert_islands(low.data)
_keys, _vi = np.unique(_lab, return_inverse=True)
_ls = np.empty(len(low.data.polygons), np.int64); low.data.polygons.foreach_get("loop_start", _ls)
_lv = np.empty(len(low.data.loops), np.int64); low.data.loops.foreach_get("vertex_index", _lv)
_fi = _vi[_lv[_ls]]


def piece_area(coords):
    low.data.vertices.foreach_set("co", coords); low.data.update()
    ar = np.empty(len(low.data.polygons)); low.data.polygons.foreach_get("area", ar)
    return np.bincount(_fi, weights=ar, minlength=len(_keys))


sm = np.empty_like(co); low.data.vertices.foreach_get("co", sm)
_a0 = piece_area(co); _a1 = piece_area(sm)
_raw = _a1 < 0.6 * _a0
_mix = np.where(np.repeat(_raw[_vi], 3), co, sm)
low.data.vertices.foreach_set("co", _mix); low.data.update()
log("uv: unsmoothed", int(_raw.sum()), "of", len(_keys), "pieces")
bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT")
bpy.ops.uv.smart_project(angle_limit=math.radians(66), island_margin=0.002, area_weight=0.0, correct_aspect=True, scale_to_bounds=False)
bpy.ops.object.mode_set(mode="OBJECT")
low.data.vertices.foreach_set("co", co); low.data.update()


def uv_density():
    me = low.data; n = len(me.polygons)
    uv = np.empty(len(me.loops) * 2); me.uv_layers.active.uv.foreach_get("vector", uv); uv = uv.reshape(-1, 2)
    lt = np.empty(n, np.int64); me.polygons.foreach_get("loop_total", lt)
    a3 = np.empty(n); me.polygons.foreach_get("area", a3)
    au = np.zeros(n)
    for k in range(1, lt.max() - 1):                             # fan triangles of every polygon
        ok = lt > k + 1
        p0 = uv[_ls[ok]]; p1 = uv[_ls[ok] + k]; p2 = uv[_ls[ok] + k + 1]
        au[ok] += 0.5 * np.abs((p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0]))
    return au, a3


# faces still collapsed by the smoothing (a thin fin of a big piece) re-unwrap on the real surface at the median density
_au, _a3 = uv_density()
_ok = _a3 > 1e-12
_med = np.median(_au[_ok] / _a3[_ok])
_bad = _ok & (_au < 0.05 * _med * _a3)
if _bad.any():
    bm = bmesh.new(); bm.from_mesh(low.data); bm.faces.ensure_lookup_table()
    for f in bm.faces:
        f.select_set(False)
    for i in np.nonzero(_bad)[0]:
        bm.faces[i].select_set(True)
    bm.to_mesh(low.data); bm.free()
    bpy.context.tool_settings.mesh_select_mode = (False, False, True)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(66), island_margin=0.002, area_weight=0.0, correct_aspect=True, scale_to_bounds=False)
    bpy.ops.object.mode_set(mode="OBJECT")
    _au2, _ = uv_density()
    k = math.sqrt(_med * _a3[_bad].sum() / max(_au2[_bad].sum(), 1e-12))
    me_ = low.data; lt_ = np.empty(len(me_.polygons), np.int64); me_.polygons.foreach_get("loop_total", lt_)
    li = np.concatenate([np.arange(a, a + b) for a, b in zip(_ls[_bad], lt_[_bad])])
    uv = np.empty(len(me_.loops) * 2); me_.uv_layers.active.uv.foreach_get("vector", uv); uv = uv.reshape(-1, 2)
    cen = uv[li].mean(0); uv[li] = cen + (uv[li] - cen) * k
    me_.uv_layers.active.uv.foreach_set("vector", uv.ravel()); me_.update()
log("uv: re-unwrapped", int(_bad.sum()), "collapsed faces of", len(_bad))
hg = low.vertex_groups.get("head")
if hg is not None:                                               # faces: twice the texel density
    bm = bmesh.new(); bm.from_mesh(low.data)
    dl = bm.verts.layers.deform.verify(); uvl = bm.loops.layers.uv.active
    for f in bm.faces:
        if sum(v[dl].get(hg.index, 0.0) for v in f.verts) / len(f.verts) > 0.5:
            for l in f.loops:
                l[uvl].uv *= 1.8                                  # islands keep their shape; pack separates them
    bm.to_mesh(low.data); bm.free()
bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT")
bpy.ops.uv.average_islands_scale() if hg is None else None
bpy.ops.uv.pack_islands(rotate=True, margin=0.003)
bpy.ops.object.mode_set(mode="OBJECT")
log("uv")

# ---------------------------------------------------------------- 4. bake
sc.render.engine = "CYCLES"; sc.cycles.device = "CPU"
sc.render.bake.use_selected_to_active = True
_co = np.array([v.co[:] for v in low.data.vertices])
_ext = _co.max(0) - _co.min(0)
H = max(_ext[2], 0.5 * max(_ext[0], _ext[1]))                    # flat sprawlers (octopus, rug, swarm): reach by their span too
# the reduced surface cuts through fur and folds: reach out past it and back in far enough to find the hero surface
dev = float(os.environ.get("BAKE_REACH") or 0.022)
sc.render.bake.cage_extrusion = dev * H; sc.render.bake.max_ray_distance = 2.5 * dev * H
# ...but a small piece (eye, tooth) reaches only a quarter of its own size: from dev * H out its rays started inside the
# eyelid or gum and baked that instead. A cage (low pushed out along its normals by each piece's reach) does both.
_lab = vert_islands(low.data); _keys, _vi = np.unique(_lab, return_inverse=True)
_lo = np.full((len(_keys), 3), np.inf); _hi = np.full((len(_keys), 3), -np.inf)
np.minimum.at(_lo, _vi, _co); np.maximum.at(_hi, _vi, _co)
_reach = np.clip(0.25 * (_hi - _lo).max(1), 1e-4, dev * H)
_vn = np.empty(len(low.data.vertices) * 3); low.data.vertex_normals.foreach_get("vector", _vn); _vn = _vn.reshape(-1, 3)
_vn[np.linalg.norm(_vn, axis=1) < 0.5] = (0.0, 0.0, 1.0)
cage = low.copy(); cage.data = low.data.copy(); cage.name = "BakeCage"; sc.collection.objects.link(cage)
cage.data.vertices.foreach_set("co", (_co + _vn * _reach[_vi][:, None]).ravel()); cage.data.update()
cage.hide_render = True
sc.render.bake.use_cage = True; sc.render.bake.cage_object = cage
log("cage: reach", round(dev * H, 4), "short for", int((_reach < dev * H).sum()), "of", len(_keys), "pieces")
sc.render.bake.margin = 16; sc.render.bake.margin_type = "EXTEND"
bake_mat = bpy.data.materials.new("bake"); bake_mat.use_nodes = True
bn = bake_mat.node_tree.nodes.new("ShaderNodeTexImage")
bake_mat.node_tree.nodes.active = bn
low.data.materials.clear(); low.data.materials.append(bake_mat)
for p in low.data.polygons:
    p.material_index = 0
imgs = {}


def new_img(name, color):
    im = bpy.data.images.new(f"{mid}_{name}", TEX, TEX, alpha=False, float_buffer=False)
    im.colorspace_settings.name = "sRGB" if color else "Non-Color"
    return im


def bake(kind, name, color, samples=4, **kw):
    im = new_img(name, color); bn.image = im
    sc.cycles.samples = samples
    select([hi, low], low)
    bpy.ops.object.bake(type=kind, **kw)
    imgs[name] = im
    _px = np.array(im.pixels[:], dtype=np.float32).reshape(-1, 4)[::7, :3]
    _nz = _px[_px.max(1) > 0.002]
    log("baked", name, "cover", round(len(_nz) / len(_px), 3), "median", np.median(_nz, 0).round(3).tolist() if len(_nz) else None)
    return im


SOCK = {"base": "Base Color", "rough": "Roughness", "metal": "Metallic", "emit": "Emission Color"}


def swap(which):
    """Route one Principled input of every hi material into an Emission shader on the output; returns undo info."""
    undo = []
    for m in {s.material for s in hi.material_slots if s.material}:
        nt = m.node_tree
        out = next((n for n in nt.nodes if n.bl_idname == "ShaderNodeOutputMaterial" and n.is_active_output), None)
        bs = next((n for n in nt.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled"), None)
        if out is None:
            continue
        old = out.inputs["Surface"].links[0].from_socket if out.inputs["Surface"].links else None
        em = nt.nodes.new("ShaderNodeEmission"); em.inputs["Strength"].default_value = 1.0
        if bs is None:
            em.inputs["Color"].default_value = (0, 0, 0, 1) if which != "base" else (0.5, 0.5, 0.5, 1)
        else:
            sock = bs.inputs[SOCK[which]]
            if sock.links:
                nt.links.new(sock.links[0].from_socket, em.inputs["Color"])
            else:
                v = sock.default_value
                em.inputs["Color"].default_value = tuple(v) if hasattr(v, "__len__") else (v, v, v, 1.0)
            if which == "emit":
                st = bs.inputs["Emission Strength"]
                if st.links:
                    nt.links.new(st.links[0].from_socket, em.inputs["Strength"])
                else:
                    em.inputs["Strength"].default_value = st.default_value
        nt.links.new(em.outputs[0], out.inputs["Surface"])
        undo.append((nt, em, old, out))
    return undo


def unswap(undo):
    for nt, em, old, out in undo:
        nt.nodes.remove(em)
        if old is not None:
            nt.links.new(old, out.inputs["Surface"])


def has_emission():
    for m in {s.material for s in hi.material_slots if s.material}:
        bs = next((n for n in m.node_tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled"), None)
        if bs is not None and (bs.inputs["Emission Strength"].links or bs.inputs["Emission Strength"].default_value > 0) and \
                (bs.inputs["Emission Color"].links or any(c > 0 for c in bs.inputs["Emission Color"].default_value[:3])):
            return True
    return False


for which, color in (("base", True), ("rough", False), ("metal", False)):
    u = swap(which); bake("EMIT", which, color, samples=4); unswap(u)
if has_emission():
    u = swap("emit"); bake("EMIT", "emit", True, samples=4); unswap(u)
bake("NORMAL", "normal", False, samples=8, normal_space="TANGENT")
bake("AO", "ao", False, samples=48)

# ORM: R occlusion (softened), G roughness, B metallic
px = lambda im: np.array(im.pixels[:], dtype=np.float32).reshape(-1, 4)
ao, ro, me = px(imgs["ao"]), px(imgs["rough"]), px(imgs["metal"])
orm = np.ones_like(ao); orm[:, 0] = 0.35 + 0.65 * ao[:, 0]; orm[:, 1] = ro[:, 0]; orm[:, 2] = me[:, 0]
im_orm = new_img("orm", False); im_orm.pixels = orm.ravel(); imgs["orm"] = im_orm
texdir = os.path.join(d, "textures"); os.makedirs(texdir, exist_ok=True)
for name in ("base", "normal", "orm", "emit", "ao"):
    if name in imgs:
        im = imgs[name]; im.filepath_raw = os.path.join(texdir, f"{name}.png"); im.file_format = "PNG"; im.save()

# ---------------------------------------------------------------- 5. material, facing, export
mat = bpy.data.materials.new(f"{mid}_mat"); mat.use_nodes = True
nt = mat.node_tree; bs = next(n for n in nt.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")


def tex(name, cs):
    n = nt.nodes.new("ShaderNodeTexImage"); n.image = imgs[name]; n.image.colorspace_settings.name = cs
    return n


nt.links.new(tex("base", "sRGB").outputs["Color"], bs.inputs["Base Color"])
sep = nt.nodes.new("ShaderNodeSeparateColor"); nt.links.new(tex("orm", "Non-Color").outputs["Color"], sep.inputs[0])
nt.links.new(sep.outputs[1], bs.inputs["Roughness"]); nt.links.new(sep.outputs[2], bs.inputs["Metallic"])
nm = nt.nodes.new("ShaderNodeNormalMap"); nt.links.new(tex("normal", "Non-Color").outputs["Color"], nm.inputs["Color"])
nt.links.new(nm.outputs[0], bs.inputs["Normal"])
if "emit" in imgs:
    nt.links.new(tex("emit", "sRGB").outputs["Color"], bs.inputs["Emission Color"]); bs.inputs["Emission Strength"].default_value = 1.0
grp = bpy.data.node_groups.new("glTF Material Output", "ShaderNodeTree")      # the exporter's occlusion hook
grp.interface.new_socket("Occlusion", in_out="INPUT", socket_type="NodeSocketFloat")
gn = nt.nodes.new("ShaderNodeGroup"); gn.node_tree = grp
nt.links.new(sep.outputs[0], gn.inputs["Occlusion"])
low.data.materials.clear(); low.data.materials.append(mat)

bpy.data.objects.remove(hi, do_unlink=True)
for o in src + list(proxies.values()):
    bpy.data.objects.remove(o, do_unlink=True)
for o in list(sc.objects):
    if o not in (arm, low):
        bpy.data.objects.remove(o, do_unlink=True)
# face +Y like every monster-forge model (built creatures face -Y)
R = Matrix.Rotation(math.pi, 4, "Z")
arm.matrix_world = R @ arm.matrix_world; low.matrix_world = R @ low.matrix_world
select([arm, low], arm); bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
low.parent = arm
md = low.modifiers.new("Armature", "ARMATURE"); md.object = arm
glb = os.path.join(d, "game.glb")
select([arm, low], arm)
bpy.ops.export_scene.gltf(filepath=glb, export_format="GLB", use_selection=True, export_skins=True, export_animations=False,
                          export_apply=False, export_image_format="JPEG", export_jpeg_quality=92, export_yup=True)
info = {"id": mid, "hi_tris": hi_tris, "tris": low_tris, "budget": TRIS, "tex": TEX, "maps": sorted(imgs),
        "bones": len(arm.data.bones), "seconds": round(time.time() - t0, 1), "glb_bytes": os.path.getsize(glb),
        "exported": time.strftime("%Y-%m-%d %H:%M")}
json.dump(info, open(os.path.join(d, "game.json"), "w"), indent=1)
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(d, "game.blend"), compress=True)
log("DONE", json.dumps(info))
