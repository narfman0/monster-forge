"""Game export of a built creature: hero .blend -> one skinned, UV-mapped, texture-baked mesh -> game.glb.

    tools/build/bl.sh tools/build/export_game.py -- <id> [tris] [tex]          (TEX=2048 also works)

1. every mesh of hero.blend (rigid bone-parented props become skinned to that bone) is copied and joined: "hi"; a piece
   with mixed-up face winding is mended and a closed piece facing inward is turned out (the bake reads hero normals);
2. a copy of each part is decimated (Collapse, X symmetry) to its share of the budget (by surface area, faces and
   hands weighted up; every closed piece such as an eye or tooth keeps ISL_MIN tris) and joined: "low"; skin weights
   ride along, then are limited to 4 and normalised; the slits that splitting non-manifold edges opened are filled,
   closed pieces face out, open pieces (cards, ears) face the hero side, faces folded over by the collapse are turned;
3. low is unwrapped (smart project on a smoothed copy, except small pieces the smoothing would collapse to a point;
   faces left with no UV area are re-unwrapped; the head's islands scaled up for texel density, packed);
4. Cycles bakes hi onto low through a cage (each piece reaches out at most a quarter of its own size, so eyes and
   teeth don't bake the lid or gum; no cage vertex inside a hero solid): base colour, roughness, metallic, emission
   (through an Emission swap of each input; baked linear, stored as colour / strength with the strength in the material,
   KHR_materials_emissive_strength), tangent-space normal (with the materials' bump), ambient occlusion; texels whose ray
   still met a surface from behind are refilled from their neighbours; packed ORM (R occlusion, G rough, B metal);
5. the low mesh gets one glTF-ready material, the rig is turned to face +Y, game.glb + game.json are written.
Budget: TRI_BUDGET_BY_SIZE x 2.5 (cinematic) from the registry size unless given; texture 2048 (tiny, small) or 4096.
"""
import bpy, bmesh, sys, os, json, math, time
import numpy as np
from mathutils import Matrix
from mathutils.bvhtree import BVHTree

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


def face_islands(me):
    """(island of every face, closed flag per island label) from vert_islands; closed = no boundary edge."""
    lab = vert_islands(me)
    n = len(me.polygons)
    ls = np.empty(n, np.int64); me.polygons.foreach_get("loop_start", ls)
    lv = np.empty(len(me.loops), np.int64); me.loops.foreach_get("vertex_index", lv)
    le = np.empty(len(me.loops), np.int64); me.loops.foreach_get("edge_index", le)
    ev = np.empty(len(me.edges) * 2, np.int64); me.edges.foreach_get("vertices", ev); ev = ev.reshape(-1, 2)
    open_lab = np.unique(lab[ev[np.bincount(le, minlength=len(me.edges)) == 1, 0]])
    return lab[lv[ls]], open_lab


def orient_islands(me, closed_only=False):
    """Flip every connected piece whose signed volume is negative (normals_make_consistent can turn a big decimated
    body inside-out, which renders black in the game and bakes black AO). Returns how many pieces were flipped.
    closed_only: leave open pieces (cards, sheets) alone, their volume says nothing about which side is out."""
    isl, open_lab = face_islands(me)
    n = len(me.polygons)
    c = np.empty(n * 3); me.polygons.foreach_get("center", c)
    nr = np.empty(n * 3); me.polygons.foreach_get("normal", nr)
    ar = np.empty(n); me.polygons.foreach_get("area", ar)
    contrib = np.einsum("ij,ij->i", c.reshape(-1, 3), nr.reshape(-1, 3)) * ar
    keys, inv = np.unique(isl, return_inverse=True)
    vol = np.bincount(inv, weights=contrib)
    bad = vol < 0
    if closed_only:
        bad &= ~np.isin(keys, open_lab)
    bad = np.nonzero(bad)[0]
    if len(bad):
        flip_faces(me, np.isin(inv, bad))
    return len(bad), len(keys)


def flip_faces(me, mask):
    bm = bmesh.new(); bm.from_mesh(me); bm.faces.ensure_lookup_table()
    bmesh.ops.reverse_faces(bm, faces=[bm.faces[i] for i in np.nonzero(mask)[0]])
    bm.to_mesh(me); bm.free(); me.update()


def winding_errors(me):
    """Manifold edges whose two faces run round them the same way (a piece with mixed-up face winding)."""
    nl = len(me.loops)
    if not nl:
        return 0
    le = np.empty(nl, np.int64); me.loops.foreach_get("edge_index", le)
    lv = np.empty(nl, np.int64); me.loops.foreach_get("vertex_index", lv)
    o = np.argsort(le, kind="stable")
    cnt = np.bincount(le, minlength=len(me.edges)); first = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    two = np.nonzero(cnt == 2)[0]
    return int((lv[o[first[two]]] == lv[o[first[two] + 1]]).sum())


# The bake reads the hero's face normals: a hero piece with mixed-up winding or turned inside out (hero claws were 8 of
# 16) renders fine in Cycles but bakes a normal facing away from the game surface, black in the game. Mend the winding
# (keeping each piece's majority side), then turn closed pieces outward. The lows are copied from these parts.
_hw = _hf = 0
for o in parts:
    me = o.data
    e = winding_errors(me)
    if e:
        n0 = np.empty(len(me.polygons) * 3); me.polygons.foreach_get("normal", n0)
        bm = bmesh.new(); bm.from_mesh(me); bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.to_mesh(me); bm.free()
        me.update()
        n1 = np.empty(len(me.polygons) * 3); me.polygons.foreach_get("normal", n1)
        ar = np.empty(len(me.polygons)); me.polygons.foreach_get("area", ar)
        isl, _ = face_islands(me); keys, inv = np.unique(isl, return_inverse=True)
        agree = np.bincount(inv, weights=ar * np.einsum("ij,ij->i", n0.reshape(-1, 3), n1.reshape(-1, 3)))
        if (agree < 0).any():
            flip_faces(me, agree[inv] < 0)
    _hw += e; _hf += orient_islands(me, closed_only=True)[0]
log("hero winding: mended", _hw, "edges, turned out", _hf, "closed pieces")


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


def close_seams(lo):
    """Fill every open loop of lo that runs through a vertex of a split seam; drop the marker group."""
    g = lo.vertex_groups["_seam"]
    bm = bmesh.new(); bm.from_mesh(lo.data)
    dl = bm.verts.layers.deform.verify()
    open_ = [e for e in bm.edges if e.is_boundary]
    seen, fill = set(), []
    for e in open_:                                               # walk each boundary loop once
        if e.index in seen:
            continue
        loop, st = [], [e]
        seen.add(e.index)
        while st:
            x = st.pop(); loop.append(x)
            for v in x.verts:
                for y in v.link_edges:
                    if y.is_boundary and y.index not in seen:
                        seen.add(y.index); st.append(y)
        if any(v[dl].get(g.index, 0.0) > 0.0 for x in loop for v in x.verts):
            fill += loop
    n = 0
    if fill:
        r = bmesh.ops.holes_fill(bm, edges=fill, sides=0)
        if r["faces"]:
            bmesh.ops.triangulate(bm, faces=r["faces"])
            n = len(r["faces"])
        bm.to_mesh(lo.data)
    bm.free()
    lo.vertex_groups.remove(g)
    return n


filled = 0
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
            pre = {v.index for e in bm.edges if e.is_boundary for v in e.verts}
            bmesh.ops.split_edges(bm, edges=nm); bm.to_mesh(lo.data)
            seam = lo.vertex_groups.new(name="_seam")            # the vertices of the slits the split opened
            seam.add(sorted({v.index for e in bm.edges if e.is_boundary for v in e.verts} - pre), 1.0, "REPLACE")
        bm.free()
        md = lo.modifiers.new("dec", "DECIMATE"); md.decimate_type = "COLLAPSE"; md.ratio = ratio
        md.use_symmetry = True; md.symmetry_axis = "X"; md.use_collapse_triangulate = True
        bpy.context.view_layer.update()
        dg = bpy.context.evaluated_depsgraph_get()
        got = len(lo.evaluated_get(dg).data.polygons)
        if got > 1.3 * target:                                   # an asymmetric surface (fur): symmetry stalls the collapse
            md.use_symmetry = False
        bpy.ops.object.modifier_apply(modifier=md.name)
        if "_seam" in lo.vertex_groups:
            try:
                filled += close_seams(lo)
            except Exception as ex:                               # a slit left open beats a failed export
                log("close_seams failed on", o.name, ex)
                if "_seam" in lo.vertex_groups:
                    lo.vertex_groups.remove(lo.vertex_groups["_seam"])
    lows.append(lo)
select(parts); bpy.ops.object.join(); hi = bpy.context.object; hi.name = "Hi"
select(lows); bpy.ops.object.join(); low = bpy.context.object; low.name = mid
low_tris = tris(low)
log("hi", hi_tris, "tris ->", low_tris, "; filled", filled, "holes the non-manifold split had opened")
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


_fl = orient_islands(low.data)
# an open piece (feather card, ear, wing membrane) has no inside: signed volume and normals_make_consistent pick its
# side at random, and a card facing against its hero surface bakes a normal facing away (black from both sides)
_bvh = BVHTree.FromObject(hi, bpy.context.evaluated_depsgraph_get())
_isl, _open = face_islands(low.data)
_of = np.nonzero(np.isin(_isl, _open))[0]
_nf = 0
if len(_of):
    _c = np.empty(len(low.data.polygons) * 3); low.data.polygons.foreach_get("center", _c); _c = _c.reshape(-1, 3)
    _n = np.empty(len(low.data.polygons) * 3); low.data.polygons.foreach_get("normal", _n); _n = _n.reshape(-1, 3)
    _a = np.empty(len(low.data.polygons)); low.data.polygons.foreach_get("area", _a)
    _dot = np.zeros(len(low.data.polygons))
    for i in _of:
        hn = _bvh.find_nearest(_c[i])[1]
        if hn is not None:
            _dot[i] = _n[i].dot(hn)
    _keys, _inv = np.unique(_isl, return_inverse=True)
    _vote = np.bincount(_inv, weights=_a * _dot); _tot = np.bincount(_inv, weights=_a * (_dot != 0))
    _bad = np.nonzero(np.isin(_keys, _open) & (_vote < -0.2 * _tot))[0]
    if len(_bad):
        flip_faces(low.data, np.isin(_inv, _bad))
    _nf = len(_bad)
log("orient: flipped", _fl[0], "of", _fl[1], "pieces; open", len(_open), "turned to the hero side", _nf)


def unfold(me, rounds=3):
    """Reverse faces that face against the mean of their own vertex normals (folded over by the decimation)."""
    tot = 0
    for _ in range(rounds):
        n = len(me.polygons)
        fn = np.empty(n * 3); me.polygons.foreach_get("normal", fn); fn = fn.reshape(-1, 3)
        vn = np.empty(len(me.vertices) * 3); me.vertex_normals.foreach_get("vector", vn); vn = vn.reshape(-1, 3)
        ls = np.empty(n, np.int64); me.polygons.foreach_get("loop_start", ls)
        lt = np.empty(n, np.int64); me.polygons.foreach_get("loop_total", lt)
        lv = np.empty(len(me.loops), np.int64); me.loops.foreach_get("vertex_index", lv)
        o = np.argsort(ls); s = np.empty((n, 3)); s[o] = np.add.reduceat(vn[lv], ls[o]) if n else s[o]
        bad = np.einsum("ij,ij->i", fn, s / lt[:, None]) < -0.3          # unnormalised: a thin rim's mean is ~0
        if not bad.any():
            break
        flip_faces(me, bad); tot += int(bad.sum())
    return tot


log("unfold: turned", unfold(low.data), "folded faces")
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


def cage_reach(p, n, R, eps):
    """How far to push a cage vertex out along n: R unless that lands inside a hero solid (a brow over the muzzle stop,
    the ear over its root, a beard on the shoulder, the eyeball in its lid). A ray started in a solid first meets that
    solid's far wall from behind and bakes its back: black normal, black AO, the wrong colour. Walk the hero surfaces
    out from p: a hit whose normal faces along n leaves a solid, one facing against n enters one. Use the outside gap
    nearest below R, else the first one just above it (within 2R)."""
    hits = []
    t = -eps
    while len(hits) < 8:
        loc, hn, _, dist = _bvh.ray_cast(p + n * t, n, 3 * R - t)
        if loc is None:
            break
        t += dist
        hits.append((t, hn.dot(n) > 0))
        if t > R:
            break
        t += eps
    if not hits:
        return R
    gaps = []                                                     # outside gaps: before a hit that enters a solid,
    a = 0.0                                                       # and after a last hit that leaves one
    for t, leaving in hits:
        if not leaving:
            gaps.append((a, t))
        a = t
    if hits[-1][1]:
        gaps.append((a, np.inf))
    if any(g[0] <= R < g[1] for g in gaps):
        return R
    below = [g for g in gaps if g[1] <= R]
    if below:
        g = below[-1]
        return max(eps, 0.5 * (g[0] + g[1]))
    above = [g for g in gaps if R < g[0] < 2 * R]
    if above:
        g = above[0]
        return g[0] + min(0.5 * (g[1] - g[0]), 0.25 * R)
    return R
cage = low.copy(); cage.data = low.data.copy(); cage.name = "BakeCage"; sc.collection.objects.link(cage)
_R = _reach[_vi]
_eps = 1e-5 * H
_r = np.array([cage_reach(_co[i], _vn[i], _R[i], _eps) for i in range(len(_co))])
cage.data.vertices.foreach_set("co", (_co + _vn * _r[:, None]).ravel()); cage.data.update()
log("cage: moved", int((np.abs(_r - _R) > 1e-6).sum()), "of", len(_r), "vertices out of hero solids (shorter",
    int((_r < _R - 1e-6).sum()), ")")
del _bvh                                                          # ~1 GB on a 3M-tri hero, freed before Cycles builds its own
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


def new_img(name, color, hdr=False):
    im = bpy.data.images.new(f"{mid}_{name}", TEX, TEX, alpha=False, float_buffer=hdr)
    im.colorspace_settings.name = "sRGB" if color and not hdr else "Non-Color"         # hdr: keep linear values
    return im


def bake(kind, name, color, samples=4, hdr=False, **kw):
    im = new_img(name, color, hdr); bn.image = im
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
    u = swap("emit"); bake("EMIT", "emit", True, samples=4, hdr=True); unswap(u)
bake("NORMAL", "normal", False, samples=8, normal_space="TANGENT")
bake("AO", "ao", False, samples=48)



def pix(im):
    a = np.empty(TEX * TEX * 4, np.float32); im.pixels.foreach_get(a)
    return a.reshape(TEX, TEX, 4)


def pushpull(v, ok):
    """Fill the texels where ok is False from the valid ones around them (pull-push over a mip pyramid)."""
    lv = [(v * ok[..., None], ok.astype(np.float32))]
    while min(lv[-1][1].shape) > 1 and not any(s % 2 for s in lv[-1][1].shape):
        a, w = lv[-1]; h, k = w.shape[0] // 2, w.shape[1] // 2
        lv.append((a.reshape(h, 2, k, 2, -1).sum((1, 3)), w.reshape(h, 2, k, 2).sum((1, 3))))
    a, w = lv[-1]
    f = np.where((w > 0)[..., None], a / np.maximum(w, 1e-8)[..., None], a.sum((0, 1)) / max(w.sum(), 1e-8))
    for a, w in reversed(lv[:-1]):
        up = f.repeat(2, 0).repeat(2, 1)
        k = np.minimum(w, 1.0)[..., None]
        f = k * (a / np.maximum(w, 1e-8)[..., None]) + (1 - k) * up
    return f


# a bake ray that still started inside a hero solid (the cage is only checked at its vertices) met that solid's far wall
# from behind: its tangent normal points into the surface (z < 0), and every map there holds the wrong surface, its AO
# black. Refill those texels in every map from the good texels around them.
_nm = pix(imgs["normal"])
_bg = _nm[..., :3].max(2) < 0.002
_badtx = ~_bg & (_nm[..., 2] < 0.5)
log("bake: refilled", int(_badtx.sum()), "texels hit from behind (", round(_badtx.sum() / max(1, (~_bg).sum()), 4), "of cover)")
if _badtx.any():
    for _im in imgs.values():
        _a = pix(_im); _a[_badtx, :3] = pushpull(_a[..., :3], ~_bg & ~_badtx)[_badtx]; _im.pixels.foreach_set(_a.ravel())
    del _a
del _nm
EMIT_S = 1.0
if "emit" in imgs:
    _ef = imgs.pop("emit"); _a = pix(_ef)
    _m = _a[..., :3].max(2)
    EMIT_S = float(max(1.0, np.percentile(_m[_m > 0.002], 99.9))) if (_m > 0.002).any() else 1.0
    _c = np.clip(_a[..., :3] / EMIT_S, 0.0, 1.0)
    _a[..., :3] = np.where(_c <= 0.0031308, 12.92 * _c, 1.055 * np.power(_c, 1 / 2.4) - 0.055)   # sRGB bytes
    _a[..., 3] = 1.0
    imgs["emit"] = new_img("emit", True); imgs["emit"].pixels.foreach_set(_a.ravel())
    bpy.data.images.remove(_ef); del _a, _c, _m
    log("emit: strength", round(EMIT_S, 3), "(texture = colour / strength, keeps the hue)")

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
    nt.links.new(tex("emit", "sRGB").outputs["Color"], bs.inputs["Emission Color"]); bs.inputs["Emission Strength"].default_value = EMIT_S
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
info = {"id": mid, "emit_strength": round(EMIT_S, 3), "hi_tris": hi_tris, "tris": low_tris, "budget": TRIS, "tex": TEX, "maps": sorted(imgs),
        "bones": len(arm.data.bones), "seconds": round(time.time() - t0, 1), "glb_bytes": os.path.getsize(glb),
        "exported": time.strftime("%Y-%m-%d %H:%M")}
json.dump(info, open(os.path.join(d, "game.json"), "w"), indent=1)
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(d, "game.blend"), compress=True)
log("DONE", json.dumps(info))
