"""A human torso, arms and head to graft onto a non-human body (centaur, lamia, drider): shapes added to the body's
Shape and bones parented to one of its bones, in metres.

    bones, info = add_torso(S, base, scale, parent="chest", female=False)    # base: the waist point on the creature's body
    box = grow_box(box, info)                       # the body's meshing box must reach the hands and the crown
    # ... build the body as usual (with the torso's region marked bare if it is furred), then:
    torso_eyes(arm, info, eye_mat, name, skin=skin_mat)    # eyes in their sockets (+ lids when given the skin)
    hair(arm, info, hair_mat, name, length=1.2)            # outfit.hair on the grafted head
    beard(arm, info, hair_mat, name)                       # outfit.beard
    cuirass(arm, S, info, mat, name)                       # a shell of armour over the human torso

The torso faces -Y. scale 1.0 is a man-sized torso (waist to crown about 0.85 m). The head is the humanoid kit's own
(humanoid.Body: skull, face, nose, lips, ears, eye sockets), moved and scaled onto the graft's neck, so hair and beards
come from outfit.py unchanged. Bone names follow the humanoid kit (torso_01, torso_02, neck, head,
shoulder/upper_arm/forearm/hand .L/.R) so the anim stage finds the arms and the head.
"""
import numpy as np
import kit as K
from kit import A, Part, Offset, sphere, ellipsoid, cone, chain, unit, sstep


def _ref_body(female=False, fast=False):
    """The humanoid kit's reference body, made without touching the global kit.SCALE (Body sets it)."""
    import humanoid as HU
    sc = K.SCALE
    try:
        kw = dict(jaw=0.92, brow=0.9, chin=0.95, lips=1.15, cheek=1.05, nose=0.92) if female else dict(jaw=1.08, brow=1.12, nose=1.05)
        B = HU.Body("TorsoRef", fast=fast, **kw)
    finally:
        K.SCALE = sc
    return B


def _moved(f, hb, ht, s):
    """A field defined around the reference body's head centre `hb`, moved to `ht` and scaled by `s` (stays a distance)."""
    hb, ht = A(hb), A(ht)
    return lambda P: f(((P - ht) / K.F(s) + hb).astype(P.dtype)) * K.F(s)


def _bounded(f, c, R, margin):
    """f (all inside the ball c, R) as one cheap field: points farther than `margin` outside the ball get the distance to
    the ball (a lower bound, far from any surface or blend), only the rest pay for the ~50 pieces of a humanoid head."""
    c = A(c)

    def g(P):
        d = (np.linalg.norm(P - c.astype(P.dtype), axis=1) - R).astype(P.dtype)
        near = d < margin
        if near.any():
            d[near] = f(P[near])
        return d
    return g


HEAD = 1.2     # the grafted head against the reference body's: at 1.0 it read small on the broad graft torso (the human part,
               # waist to crown, should be about three heads, as on a man 7.5 heads tall)


def _arm_pitch(clear, sg, sh, el, wr, hd, s, bulk, need):
    """The least forward pitch (degrees, about the shoulder's X axis: the hand swings forward and up) that keeps the
    upper arm, forearm and hand `need` clear of the field `clear` (the host's legs), and the turned el, wr, hd."""
    T = np.linspace(0.0, 1.0, 25)

    def turned(deg):
        c, s_ = np.cos(np.radians(deg)), np.sin(np.radians(deg))
        Rx = np.array([[1.0, 0.0, 0.0], [0.0, c, s_], [0.0, -s_, c]])
        return [sh + Rx @ (p - sh) for p in (el, wr, hd)]

    def gap(e, w, h):
        g = 9.0
        for a, b_, ra, rb in ((sh, e, 0.052 * bulk, 0.038), (e, w, 0.04 * bulk, 0.027), (w, h, 0.04, 0.04)):
            pts = (a[None, :] + T[:, None] * (b_ - a)[None, :]).astype(K.F)
            g = min(g, float(np.min(clear(pts) - (ra + (rb - ra) * T) * s)))
        return g
    deg = 0.0
    while deg < 60.0 and gap(*turned(deg)) < need:
        deg += 1.0
    return deg, turned(deg)


def add_torso(S, base, scale=1.0, parent="chest", female=False, bulk=1.0, head=HEAD, clear=None, need=0.04):
    """`clear`: a field of the host's own limbs (a drider's legs). Each arm is then pitched forward about its shoulder by
    the least angle that keeps it `need` x scale clear of them: an arm built through a leg meshes as one skin with it, and
    that tears when either moves (drider attack clips 17-19x). info["arm_pitch"] records the angles."""
    s, b = scale, A(base)
    pitch = []
    hs_ = s * head                                                              # the head's own scale
    P = lambda x, y, z: b + np.array([x, y, z]) * s
    add = lambda f, k, bone, r: S.add(f, k * s, bone, r * s)
    add(ellipsoid(P(0, 0.01, 0.0), np.array((0.17, 0.13, 0.12)) * s * bulk), 0.08, "torso_01", 0.15)                # hips into the body
    add(cone(P(0, 0.01, 0.04), P(0, 0.0, 0.3), 0.14 * s * bulk, 0.17 * s * bulk), 0.1, "torso_01", 0.15)          # waist up to the ribs
    add(ellipsoid(P(0, 0.0, 0.32), np.array((0.19, 0.12, 0.16)) * s * bulk), 0.1, "torso_02", 0.15)                 # ribcage
    add(ellipsoid(P(0, -0.035, 0.37), np.array((0.17, 0.08, 0.1)) * s * bulk), 0.06, "torso_02", 0.12)              # chest
    if female:
        for sg in (1, -1):
            add(sphere(P(sg * 0.07, -0.1, 0.33), 0.065 * s), 0.03, "torso_02", 0.08)
    nk = head ** 0.5
    add(cone(P(0, 0.01, 0.46), P(0, -0.005, 0.63), 0.056 * s * nk, 0.05 * s * nk), 0.03, "neck", 0.06)
    add(cone(P(0, 0.02, 0.44), P(0, 0.01, 0.52), 0.075 * s * nk, 0.05 * s * nk), 0.04, "neck", 0.06)               # the trapezius into the neck
    # the head: the humanoid kit's (skull, face, nose, lips, ears, sockets); the chin stays where the old head's was
    RB = _ref_body(female)
    hc = P(0, -0.0, 0.705 + 0.126 * (head - 1))
    hb = A(RB.HC)
    probe = (hb + np.stack(np.meshgrid(*[np.linspace(-0.14, 0.14, 9)] * 3, indexing="ij"), -1).reshape(-1, 3)).astype(K.F)
    probe = probe[probe[:, 2] > RB.N1[2] - 0.02]
    hs = K.Shape()                                                              # the head's own pieces and cuts, in order
    hs.ops = [o for o in RB.S.ops if (o[0] == "u" and o[3] == "head") or (o[0] == "c" and float(np.min(o[1](probe))) < 0.0)]
    S.add(_bounded(_moved(hs, hb, hc, hs_), hc, 0.17 * hs_ * RB.head, 0.08 * s), 0.03 * s, "head", 0.1 * s)
    eyes = []
    er = RB.EYE_R * RB.head * hs_
    for sg in (1, -1):
        ec = hc + (A(RB.hp(sg * RB.EYE[0], RB.EYE[1], RB.EYE[2])) - hb) * hs_
        eyes.append((ec, unit(np.array([sg * 0.07, -1.0, 0.0])), er))
    top_z = hc[2] + (RB.top - hb[2]) * hs_
    B = [("torso_01", parent, tuple(P(0, 0.01, -0.02)), tuple(P(0, 0.01, 0.2)), (0, -1, 0), True),
         ("torso_02", "torso_01", tuple(P(0, 0.01, 0.2)), tuple(P(0, 0.01, 0.48)), (0, -1, 0), True),
         ("neck", "torso_02", tuple(P(0, 0.01, 0.48)), tuple(P(0, 0.0, 0.61)), (0, -1, 0), True),
         ("head", "neck", tuple(P(0, 0.0, 0.61)), (0.0, float(hc[1]), float(top_z)), (0, -1, 0), True)]
    for sg, side in ((1, "L"), (-1, "R")):
        sh0, sh = P(sg * 0.05, 0.01, 0.45), P(sg * 0.19, 0.01, 0.44)
        el, wr, hd = P(sg * 0.33, 0.03, 0.24), P(sg * 0.4, -0.06, 0.04), P(sg * 0.42, -0.1, -0.05)
        if clear is not None:
            deg, (el, wr, hd) = _arm_pitch(clear, sg, sh, el, wr, hd, s, bulk, need * s)
            pitch.append(deg)
        add(sphere(sh, 0.06 * s * bulk), 0.04, f"upper_arm.{side}", 0.06)
        add(cone(sh, el, 0.052 * s * bulk, 0.038 * s), 0.025, f"upper_arm.{side}", 0.05)
        add(cone(el, wr, 0.04 * s * bulk, 0.027 * s), 0.02, f"forearm.{side}", 0.04)
        add(ellipsoid((wr + hd) / 2, (0.022 * s, 0.04 * s, 0.05 * s)), 0.015, f"hand.{side}", 0.03)
        for k in range(4):
            f0 = hd + np.array([sg * (0.012 * (k - 1.5)) * 0.8, -0.01, -0.02]) * s
            add(cone(f0, f0 + np.array([sg * 0.005, -0.02, -0.06]) * s, 0.008 * s, 0.006 * s), 0.004, f"hand.{side}", 0.02)
        B += [(f"shoulder.{side}", "torso_02", tuple(sh0), tuple(sh), (0, 0, 1), True),
              (f"upper_arm.{side}", f"shoulder.{side}", tuple(sh), tuple(el), (0, -1, 0), True),
              (f"forearm.{side}", f"upper_arm.{side}", tuple(el), tuple(wr), (0, -1, 0), True),
              (f"hand.{side}", f"forearm.{side}", tuple(wr), tuple(hd), (0, -1, 0), True)]
    info = {"head": hc, "eyes": eyes, "base": b, "scale": s, "hscale": hs_, "top": np.array([0.0, hc[1], top_z]), "ref": RB, "female": female,
            "arm_pitch": pitch}
    return B, info


def graft_head(S, neck_top, hscale, female=False, bone="head", fwd=0.0, beard=False, face=None):
    """Only the humanoid kit's head (skull, face, nose, lips, ears, sockets) on a beast's neck (sphinx, manticore):
    the reference body's neck top N1 placed at `neck_top`, everything scaled by `hscale` (1: a man's head), all of it
    tagged `bone`, the neck joining it blended in. `face`: Body face settings (jaw, brow, nose...). Returns `info` for
    torso_eyes / hair / beard / headdress (same keys as add_torso's)."""
    import humanoid as HU
    sc = K.SCALE
    kw = dict(jaw=0.92, brow=0.9, chin=0.95, lips=1.15, cheek=1.05, nose=0.92) if female else dict(jaw=1.08, brow=1.12, nose=1.05)
    kw.update(face or {})
    try:
        RB = HU.Body("GraftRef", fast=False, **kw)
    finally:
        K.SCALE = sc
    hb = A(RB.HC)
    hc = A(neck_top) + (hb - A(RB.N1)) * hscale + np.array([0.0, -fwd, 0.0]) * hscale
    probe = (hb + np.stack(np.meshgrid(*[np.linspace(-0.14, 0.14, 9)] * 3, indexing="ij"), -1).reshape(-1, 3)).astype(K.F)
    probe = probe[probe[:, 2] > RB.N1[2] - 0.02]
    hs = K.Shape()
    hs.ops = [o for o in RB.S.ops if (o[0] == "u" and o[3] in ("head", "neck")) or (o[0] == "c" and float(np.min(o[1](probe))) < 0.0)]
    S.add(_bounded(_moved(hs, hb, hc, hscale), hc, 0.2 * hscale * RB.head, 0.08 * hscale), 0.02 * hscale, bone, 0.1 * hscale)
    eyes = []
    er = RB.EYE_R * RB.head * hscale
    for sg in (1, -1):
        ec = hc + (A(RB.hp(sg * RB.EYE[0], RB.EYE[1], RB.EYE[2])) - hb) * hscale
        eyes.append((ec, unit(np.array([sg * 0.07, -1.0, 0.0])), er))
    top_z = hc[2] + (RB.top - hb[2]) * hscale
    return {"head": hc, "eyes": eyes, "base": A(neck_top), "scale": hscale, "hscale": hscale, "top": np.array([0.0, hc[1], top_z]),
            "ref": RB, "female": female}


def head_region(info, reach=1.0):
    """0..1: on the grafted head (its skin: bare on a furred body), fading out down the neck."""
    hc, s = A(info["head"]), float(info["hscale"])
    def f(P):
        d = np.linalg.norm((P - hc) * A((1.0, 0.85, 1.0)), axis=1)
        return np.clip((0.15 * s * reach - d) / (0.03 * s), 0, 1) * np.clip((P[:, 2] - (hc[2] - 0.17 * s)) / (0.04 * s), 0, 1)
    return f


def headdress(arm, info, mat, name, stripe=None, rename=None):
    """people.nemes (a striped royal headcloth with lappets) made on the reference body and moved onto the grafted head."""
    import people as PE
    RB = info["ref"]
    ob = _place(PE.nemes(RB, arm, mat, name, stripe=stripe), info)
    to = rename or "neck_02"                                  # the reference body's neck and chest: the beast's neck
    names = {g.index: g.name for g in ob.vertex_groups}
    w = {}
    for v in ob.data.vertices:
        for ge in v.groups:
            if names[ge.group] != "head":
                w[v.index] = w.get(v.index, 0.0) + ge.weight
    for g in list(ob.vertex_groups):
        if g.name != "head":
            ob.vertex_groups.remove(g)
    g = ob.vertex_groups.get(to) or ob.vertex_groups.new(name=to)
    for i, x in w.items():
        g.add([i], float(x), "REPLACE")
    return ob


def grow_box(box, info, pad=0.04):
    """Wrap a body's box(pad=None) -> (lo, hi) so it also holds the torso: hands, hair down the back, and the crown.
    Without it a centaur's head is clipped off at the top of the horse's box (a neck stump under floating eyes)."""
    b, s = info["base"], info["scale"]
    tlo = b + np.array([-0.5, -0.25, -0.12]) * s - pad
    thi = np.array([b[0] + 0.5 * s, b[1] + 0.25 * s, info["top"][2]]) + pad

    def f(pad_=None):
        lo, hi = box(pad_)
        return np.minimum(lo, tlo), np.maximum(hi, thi)
    return f


def torso_region(info):
    """0..1 how much a point is on the torso (above the waist): mark it bare skin on a furred body."""
    b, s = info["base"], info["scale"]
    def f(P):
        up = np.clip((P[:, 2] - (b[2] - 0.02 * s)) / (0.05 * s), 0, 1)
        near = np.clip((0.3 * s - np.linalg.norm(P[:, :2] - b[:2], axis=1)) / (0.08 * s), 0, 1)
        return up * near
    return f


def torso_eyes(arm, info, eye_mat, name, skin=None, skin_attrs=None):
    """The eyeballs in the head's sockets; with `skin`, upper and lower lids over them (as humanoid.Body.build)."""
    RB = info["ref"]
    H = RB.head * info.get("hscale", info["scale"])
    p = Part(name)
    for c, look, er in info["eyes"]:
        tt = np.linspace(0, np.pi, 20)[1:-1]
        EV, EF = K.lathe(np.stack([np.sin(tt) * er, np.cos(tt) * er], 1)[::-1], 24)
        EV[-2] = (0, 0, -er); EV[-1] = (0, 0, er)
        p.add((K.xf(EV, K.frame(c, look, (0, 0, 1))), EF), eye_mat, bone="head", attrs={"eye": np.arccos(np.clip(EV[:, 2] / er, -1, 1))})
        if skin is None:
            continue
        u, v = np.meshgrid(np.linspace(-1.2, 1.2, 16), np.linspace(0.0, 1.0, 8), indexing="ij")
        side = unit(np.cross((0, 0, 1.0), look)); Fl = np.eye(4)
        Fl[:3, 0] = side; Fl[:3, 1] = np.cross(look, side); Fl[:3, 2] = look; Fl[:3, 3] = c
        for lo_, sgn in ((RB.lid, 1.0), (RB.lid_low, -1.0)):
            el = np.radians(lo_ + (82 - lo_) * v) * sgn
            loc = np.stack([np.cos(el) * np.sin(u), np.sin(el), np.cos(el) * np.cos(u)], -1) * (er + 0.0012 * H)
            G = K.xf(loc.reshape(-1, 3), Fl).reshape(16, 8, 3)
            LV, LF = K.sheet(G, 0.002 * H, flip=(sgn < 0))
            at = {k: np.full(len(LV), float(x)) for k, x in (skin_attrs or {}).items()}
            p.add((LV, LF), skin, bone="head", attrs={"eye": np.zeros(len(LV)), **at})
    return p.object(arm)


def _place(ob, info, rename=None):
    """Move an object made on the reference body (outfit.py) onto the grafted head: same map as the head's fields."""
    hb, hc, s = A(info["ref"].HC), A(info["head"]), float(info.get("hscale", info["scale"]))
    drop = np.array([0.0, 0.0, K.DROP])
    me = ob.data
    V = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get("co", V)
    V = ((V.reshape(-1, 3) / K.SCALE + drop - hb) * s + hc - drop) * K.SCALE
    me.vertices.foreach_set("co", V.astype(np.float32).ravel())
    if "rest" in me.attributes:
        me.attributes["rest"].data.foreach_set("vector", V.astype(np.float32).ravel())
    me.update()
    for a, b in (rename or {}).items():
        if a in ob.vertex_groups:
            ob.vertex_groups[a].name = b
    return ob


def _back_hair(RB, arm, mat, name, length=1.0, seed=11):
    """Thick locks over the back of the head and down the nape (on the reference body, like outfit.hair): seen from
    behind, a full head of hair rather than a few thin strands on a bare scalp."""
    hp, H, HC = RB.hp, RB.head, A(RB.HC)
    sh = K.Shape()
    rng = np.random.default_rng(seed)
    sh.add(ellipsoid(hp(0, 0.03, 0.02), np.array((0.084, 0.088, 0.104)) * H), 0.02, "head", 0.1)          # a dome over the crown and occiput
    for x0 in np.linspace(-0.08, 0.08, 9):
        sw = rng.normal(0, 0.006, 2)
        a2 = (x0 / 0.08) ** 2
        yb = 0.115 - 0.045 * a2                                                   # the curtain wraps round the head
        pts = [hp(x0 * 0.6, 0.07 - 0.02 * a2, 0.09 - 0.05 * a2), hp(x0, yb, 0.0), hp(x0 * 1.08 + sw[0], yb + 0.008, -0.08),
               np.array([x0 * 1.2 * H + sw[1], HC[1] + (yb + 0.015) * H, RB.N1[2] - 0.1 * length])]
        sh.add(chain(pts, [0.022 * H, 0.025 * H, 0.021 * H, 0.009 * H]), 0.012, "head", 0.1)
    f = Offset(sh, 0.0, [lambda P: (A(HC[1] - 0.012 * H) - P[:, 1]).astype(P.dtype)])     # nothing in front of the ears
    lo = np.array([-0.2, HC[1] - 0.06, RB.N1[2] - 0.12 * length - 0.06]); hi = np.array([0.2, HC[1] + 0.22, HC[2] + 0.14])
    V, Q = f.mesh(lo, hi, 0.005 if RB.fast else 0.0026, band=8)
    Nn = K.vertex_normals(V, Q)
    V = V + Nn * (0.003 * K.lumps(V * np.array([1.0, 1.0, 0.12]), 420, 3, 11) + 0.004 * K.lumps(V * np.array([1.0, 1.0, 0.2]), 160, 5, 9))[:, None]
    wh = sstep(RB.N0[2] + 0.01, RB.N1[2] + 0.03, V[:, 2])
    return Part(name).add((V, Q), mat, weights={"head": wh, "chest": 1 - wh}).object(arm, sharp=40)


def hair(arm, info, mat, name, length=1.0, seed=5, style="long", fast=False, rename=None):
    """outfit.hair on the grafted head: a scalp, combed tufts and (long) locks down the back of the neck; long and wild
    hair also get a full mass of locks over the back of the head (_back_hair), so the head reads from behind."""
    import outfit as OF
    RB = info["ref"]; RB.fast = fast
    rn = rename or {"chest": "torso_02"}                              # the nape's bone (a grafted head alone: the beast's neck)
    ob = _place(OF.hair(RB, arm, mat, name, style=style, length=length, seed=seed), info, rn)
    if style in ("long", "wild"):
        _place(_back_hair(RB, arm, mat, name + "Back", length=length, seed=seed + 6), info, rn)
    return ob


def beard(arm, info, mat, name, length=0.5, style=None, fast=False):
    import outfit as OF
    RB = info["ref"]; RB.fast = fast
    return _place(OF.beard(RB, arm, mat, name, length=length, style=style), info)


def cuirass(arm, S, info, mat, name, trim=None, off=0.022, fast=False):
    """A shell of armour over the human torso (waist, over the shoulders, open round the neck and the arm joints), grown
    from the torso's own shapes so it moves with them, with a belt round the bottom edge."""
    from outfit import ring
    b, s = info["base"], info["scale"]
    keep = lambda bn: bn in ("torso_01", "torso_02")
    sub = S.only(keep)
    z0 = b[2] + 0.06 * s
    nc = A(b + np.array([0, 0.005, 0]) * s)
    clips = [lambda P: (z0 - P[:, 2]).astype(P.dtype),
             lambda P: np.minimum(0.068 * s - np.linalg.norm(P[:, :2] - nc[:2], axis=1), P[:, 2] - (b[2] + 0.4 * s)).astype(P.dtype)]   # the neck hole
    clips += [lambda P, c=A(b + np.array([sg * 0.2, 0.01, 0.44]) * s): (0.06 * s - np.linalg.norm((P - c) * np.array([1.0, 1.0, 1.3]), axis=1)).astype(P.dtype)
              for sg in (1, -1)]                                 # open round each shoulder joint, so the arms swing free
    f = Offset(sub, off * s, clips)
    lo = b + np.array([-0.3, -0.25, 0.02]) * s; hi = b + np.array([0.3, 0.25, 0.56]) * s
    V, Q = f.mesh(lo, hi, (0.007 if fast else 0.0035) * s, band=8)
    p = Part(name).add((V, Q), mat, weights=sub.weights(V))
    if trim is not None:
        field = Offset(sub, off * s + 0.002)
        Pr, Nr = ring(field, np.array([0, b[1], z0 + 0.014 * s]), 96, far=0.5 * s)
        p.add(K.tube(np.concatenate([Pr + Nr * 0.003, Pr[:1] + Nr[:1] * 0.003]), 0.014 * s, 8, caps=False), trim, bone="torso_01")
    return p.object(arm, sharp=30)


def held(arm, info, kind, pre, side="L", tilt=8.0):
    """An item from weapons.py (kind: longbow, pike, spear ...) upright in the torso's hand of `side`, rigid on hand.L/R:
    its +Z (toward the tip) up and tipped `tilt` degrees forward, its +X (the bow's belly, the blade's edge) forward.
    weapons.py owns the item shapes and materials; if it is missing or fails, the creature is built without it."""
    try:
        import math
        import weapons as W
        mats = W.Mats(f"{pre}_W")
        chunks = getattr(W, kind)()
        b, s = info["base"], info["scale"]
        sg = 1.0 if side == "L" else -1.0
        wr, hd = b + np.array([sg * 0.4, -0.06, 0.04]) * s, b + np.array([sg * 0.42, -0.1, -0.05]) * s
        t = math.radians(tilt)
        Z = np.array([0.0, -math.sin(t), math.cos(t)]); X = np.array([0.0, -math.cos(t), -math.sin(t)])
        M = np.eye(4); M[:3, 0] = X * s; M[:3, 1] = np.cross(Z, X) * s; M[:3, 2] = Z * s; M[:3, 3] = (wr + hd) / 2 + np.array([sg * 0.012, 0, 0]) * s
        p = Part(f"{pre}_{kind.capitalize()}")
        local = []
        for ch in chunks:
            V, Fs, mk = ch[:3]
            m = mats(mk) if isinstance(mk, str) else mats(*mk)
            p.add((K.xf(V, M), Fs), m, bone=f"hand.{side}", attrs=ch[3] if len(ch) > 3 else None)
            local.append(np.asarray(V, float) * s)
        ob = p.object(arm, sharp=50)
        L = np.concatenate(local) * K.SCALE                       # grain along the stave, not the world
        if len(L) == len(ob.data.vertices):
            ob.data.attributes["rest"].data.foreach_set("vector", L.astype(np.float32).ravel())
        return ob
    except Exception:
        import traceback
        traceback.print_exc()
        print(f"torso.held: no {kind} (weapons.py missing or failed); built without it", flush=True)
        return None
