"""Oozes and blob-bodied creatures as shapes on the forge's amorphous rig (a vertical chain spine_00 at the base ..
spine_03 at the top; the anim stage squashes, stretches and leans it, tools/blender_clips.py STACK).

A recipe is two lines:   from oozes import make;  build, LOOK = make("black-pudding")
"""
import math
import numpy as np
import kit as K
from kit import A, Shape, Part, sphere, ellipsoid, cone, chain, rbox, torus, sstep, unit

OOZES = {
    "black-pudding": dict(look="a heaving mound of glossy black tar 3 m across, with slow drips and bubbles, a sheen like oil",
                          size=3.0, height=1.5, kind="mound", col=(0.004, 0.004, 0.005), rough=0.08, sss=0.0, lobes=7, bubbles=14,
                          mottle=(0.022, 0.02, 0.028)),   # oily dark-grey patches: the base alone bakes flat (sRGB 11-12)
    "grayooze": dict(look="a puddle-like grey ooze 1.5 m across, glistening like wet stone, with low pseudopods",
                      size=1.6, height=0.45, kind="mound", col=(0.12, 0.12, 0.11), rough=0.15, sss=0.2, lobes=5),
    "ochre-jelly": dict(look="a translucent yellow-brown jelly 2.5 m across, gelatinous and quivering, with darker cores inside",
                        size=2.6, height=0.9, kind="mound", col=(0.45, 0.28, 0.05), rough=0.1, sss=0.8, lobes=6),
    "gelatinous-cube": dict(look="a 3 m cube of clear quivering jelly tinged green: the skeleton of a swallowed adventurer, a "
                                 "second skull, loose bones, a dented helmet, a heap of coins and a rusty sword seen through it, the "
                                 "sword's hilt and a thighbone poking out of its faces",
                            size=3.0, height=3.0, kind="cube", col=(0.26, 0.46, 0.28), rough=0.05, sss=0.0),
    "gibbering-mouther": dict(look="a heaving, lumpy mound of pale pink oozing flesh studded all over with dozens of eyes of every "
                                   "size and gaping mouths ringed with teeth, drooling pseudopods round its base",
                              size=1.8, height=1.0, kind="mouther", col=(0.4, 0.22, 0.2), rough=0.3, sss=0.4, lobes=8,
                              dark=(0.18, 0.06, 0.07), vein=(0.16, 0.03, 0.05)),
    "lemure": dict(look="a lemure: a melting humanoid of reddish devil flesh: a sagging face with drooping jowls, blank sunken "
                        "eyes and a slack mouth, slumped shoulders ending in arm stubs that drip, the lower body sloughing into a "
                        "puddle of molten flesh",
                   size=1.0, height=1.5, kind="lemure", col=(0.3, 0.1, 0.08), rough=0.55, sss=0.3, lobes=4,
                   dark=(0.1, 0.03, 0.03), vein=(0.12, 0.02, 0.025)),
    "will-o-wisp": dict(look="a will-o'-wisp: a floating ball of pale blue-white light the size of a head, a brighter core and a "
                              "faint swirling halo", size=0.3, height=1.2, kind="wisp", col=(0.5, 0.75, 1.0), rough=0.3, sss=0.0),
    "mimic": dict(look="a mimic as a treasure chest: an iron-bound wooden chest whose lid gapes open on rows of jagged teeth "
                       "and a long purple tongue, a few pseudopod feet at the base",
                  size=1.0, height=0.75, kind="mimic", col=(0.18, 0.09, 0.04), rough=0.5, sss=0.0),
}


def goo_mat(name, col, rough, sss, clear=False, mottle=None):
    """`mottle`: a second, lighter colour in large soft blotches (a near-black ooze's own range is too
    small to read or to survive the bake as anything but one flat value)."""
    m, nt, b = K._new(name); N = K.Nodes(nt)
    P = N.rest()
    n = N.noise(P, 3.0, 3.0, 0.6)
    c = N.mix(N.math("MULTIPLY", N.ramp(n, [(0.3, (0, 0, 0)), (0.7, (1, 1, 1))]), 0.35), col, tuple(x * 0.55 for x in col))
    if mottle:
        big = N.ramp(N.noise(P, 1.4, 4.0, 0.6), [(0.44, (0, 0, 0)), (0.64, (1, 1, 1))])
        fine = N.ramp(N.noise(P, 7.0, 3.0, 0.5), [(0.5, (0, 0, 0)), (0.75, (0.5, 0.5, 0.5))])
        c = N.mix(N.math("MAXIMUM", big, fine, clamp=True), c, mottle)
    N.link(c, b.inputs["Base Color"])
    K._set(b, rough=rough, coat=0.8, sss=sss)
    if clear:
        b.inputs["Transmission Weight"].default_value = 0.92
        b.inputs["IOR"].default_value = 1.33
        b.inputs["Alpha"].default_value = 1.0
    b.inputs["Subsurface Radius"].default_value = (0.4, 0.25, 0.1)
    N.link(N.bump(N.noise(P, 14.0, 4.0, 0.6), 0.25, 0.004), b.inputs["Normal"])
    return m


def flesh_mat(name, col, dark, vein, rough, sss):
    """Living ooze flesh: blotched with a darker tone, fine veins; `mouth` (inside a mouth: dark red), `lip` (a red rim)."""
    m, nt, b = K._new(name); N = K.Nodes(nt)
    P = N.rest()
    mott = N.ramp(N.noise(P, 2.5, 4.0, 0.6), [(0.38, (0, 0, 0)), (0.62, (1, 1, 1))])
    c = N.mix(N.math("MULTIPLY", mott, 0.85), col, dark)
    vo = N.voronoi(P, 6.0, "DISTANCE_TO_EDGE")
    veins = N.ramp(vo.outputs["Distance"], [(0.0, (1, 1, 1)), (0.035, (0, 0, 0))])
    c = N.mix(N.math("MULTIPLY", veins, 0.3), c, vein)
    c = N.mix(N.attr("lip"), c, (0.28, 0.04, 0.05))
    c = N.mix(N.attr("mouth"), c, (0.04, 0.004, 0.008))
    N.link(c, b.inputs["Base Color"])
    K._set(b, rough=rough, coat=0.3, sss=sss)
    b.inputs["Subsurface Radius"].default_value = (0.3, 0.1, 0.08)
    N.link(N.bump(N.math("ADD", N.noise(P, 16.0, 4.0, 0.6), N.math("MULTIPLY", veins, 0.4)), 0.3, 0.004), b.inputs["Normal"])
    return m


def jelly_mat(name, col):
    """A gelatinous cube that bakes: no transparency (the game bake has none), so what it has swallowed is painted in, seen
    through the jelly from each face (`in_bone`, `in_gold`, `in_rust`, `in_iron`: how strongly, fading with depth), over a
    glossy pale-green jelly with brighter thick edges (`rim`)."""
    m, nt, b = K._new(name); N = K.Nodes(nt)
    P = N.rest()
    c = N.mix(N.ramp(N.noise(P, 1.2, 3.0, 0.5), [(0.3, (0, 0, 0)), (0.7, (1, 1, 1))]), col, tuple(x * 0.8 for x in col))
    c = N.mix(N.attr("rim"), c, tuple(min(1.0, x * 1.35 + 0.05) for x in col))
    for a, tint in (("in_bone", (0.62, 0.62, 0.42)), ("in_gold", (0.75, 0.52, 0.05)), ("in_rust", (0.2, 0.09, 0.03)), ("in_iron", (0.06, 0.08, 0.06))):
        c = N.mix(N.attr(a), c, tint)
    bub = N.ramp(N.voronoi(P, 9.0, "F1").outputs["Distance"], [(0.0, (1, 1, 1)), (0.06, (0, 0, 0))])
    c = N.mix(N.math("MULTIPLY", bub, 0.5), c, tuple(min(1.0, x * 1.6 + 0.1) for x in col))     # tiny trapped bubbles
    N.link(c, b.inputs["Base Color"])
    K._set(b, rough=0.04, coat=1.0, sss=0.15)
    b.inputs["Coat Roughness"].default_value = 0.02
    b.inputs["Subsurface Radius"].default_value = (0.2, 0.4, 0.2)
    N.link(N.bump(N.noise(P, 3.0, 3.0, 0.5), 0.15, 0.01), b.inputs["Normal"])
    return m


def _frame_box(a, b, w, t):
    """A thin blade-like box from a to b, `w` wide and `t` thick."""
    ax = unit(np.asarray(b, float) - a); sd = unit(np.cross(ax, (0.3, 0.1, 1.0))); nm = np.cross(sd, ax)
    R = np.stack([sd, ax, nm], 1)
    return rbox((np.asarray(a) + b) / 2, (w / 2, np.linalg.norm(np.asarray(b, float) - a) / 2, t / 2), R)


def cube_contents(W, rng):
    """What the cube has swallowed, as signed distance fields by material: {class: [field, ...]}, cube centred on x, y,
    floor at z=0, edge W. Laid out for W = 3 and scaled."""
    s = W / 3.0
    S_ = lambda *v: np.array(v) * s
    C = {"bone": [], "gold": [], "rust": [], "iron": []}
    bone = C["bone"]
    # a whole adventurer's skeleton, tumbling
    sk = S_(0.35, -0.15, 1.95)
    bone.append(ellipsoid(sk, S_(0.11, 0.13, 0.12)))
    bone.append(ellipsoid(sk + S_(0.0, -0.08, -0.1), S_(0.07, 0.06, 0.04)))
    sp = [S_(0.3, -0.05, 1.8), S_(0.25, 0.0, 1.55), S_(0.15, 0.08, 1.3), S_(0.1, 0.1, 1.15)]
    for a, b in zip(sp, sp[1:]):
        bone.append(cone(a, b, 0.028 * s, 0.028 * s))
    ax = unit(sp[0] - sp[2])
    for i, f in enumerate(np.linspace(0.15, 0.8, 5)):
        q = sp[0] + (sp[2] - sp[0]) * f + S_(0, -0.07, 0)
        bone.append(torus(q, ax, (0.15 - 0.012 * i) * s, 0.013 * s))
    bone.append(ellipsoid(S_(0.08, 0.12, 1.12), S_(0.16, 0.08, 0.09)))
    for arm in ([S_(0.48, -0.05, 1.68), S_(0.78, -0.2, 1.42), S_(0.9, -0.12, 1.12)], [S_(0.12, 0.05, 1.7), S_(-0.18, 0.18, 1.52), S_(-0.38, 0.05, 1.33)],
                [S_(0.0, 0.15, 1.08), S_(-0.22, 0.32, 0.7), S_(-0.38, 0.15, 0.3)], [S_(0.2, 0.12, 1.08), S_(0.42, 0.3, 0.74), S_(0.36, 0.52, 0.36)]):
        for a, b in zip(arm, arm[1:]):
            bone.append(cone(a, b, 0.03 * s, 0.024 * s))
            bone.append(sphere(b, 0.04 * s))
    # a second skull and loose bones
    bone.append(ellipsoid(S_(-0.6, 0.55, 0.45), S_(0.11, 0.13, 0.1)))
    for k in range(6):
        c = S_(*rng.uniform([-1.0, -1.0, 0.3], [1.0, 1.0, 2.5])); d = unit(rng.normal(size=3))
        bone.append(cone(c - d * 0.22 * s, c + d * 0.22 * s, 0.03 * s, 0.025 * s))
    # coins heaped on the floor
    for k in range(45):
        c = S_(0.55, 0.45, 0.0) + S_(*rng.normal([0, 0, 0.12], [0.18, 0.18, 0.06]))
        C["gold"].append(ellipsoid(np.array([c[0], c[1], max(c[2], 0.03 * s)]), (0.045 * s, 0.045 * s, 0.01 * s)))
    # a rusty sword through the top (its hilt sticks out) and a helmet
    C["rust"].append(_frame_box(S_(-0.2, -0.15, 1.7), S_(-0.55, -0.35, 2.9), 0.09 * s, 0.02 * s))
    hc = S_(-0.75, -0.55, 0.9)
    C["iron"].append(lambda P, hc=hc: np.maximum(np.maximum(np.linalg.norm(P - hc.astype(K.F), axis=1) - 0.16 * s,
                                                            0.14 * s - np.linalg.norm(P - hc.astype(K.F), axis=1)), hc[2] - 0.02 * s - P[:, 2]).astype(K.F))
    # a thighbone poking out of the front face
    bone.append(cone(S_(0.9, -0.95, 0.8), S_(1.0, -1.7, 0.88), 0.035 * s, 0.035 * s))
    bone.append(sphere(S_(1.0, -1.72, 0.88), 0.06 * s))
    return C


def ghost(V, Nn, C, W, depth=None, soft=None):
    """How strongly each class of swallowed thing shows at each surface point, looking straight in (along -normal):
    the nearest thing along the ray, fading with depth, soft at its edges."""
    depth = depth or 1.2 * W; soft = soft or 0.01 * W
    fs = {k: (lambda P, L=v: np.minimum.reduce([f(P) for f in L])) for k, v in C.items() if v}
    out = {k: np.zeros(len(V)) for k in fs}
    D = -Nn
    t = np.full(len(V), 0.01 * W); alive = np.ones(len(V), bool)
    for _ in range(48):
        idx = np.nonzero(alive)[0]
        if not len(idx):
            break
        P = (V[idx] + D[idx] * t[idx, None]).astype(K.F)
        ds = {k: f(P).astype(float) for k, f in fs.items()}
        dmin = np.minimum.reduce(list(ds.values()))
        fade = np.exp(-t[idx] / depth)
        for k, d in ds.items():
            out[k][idx] = np.maximum(out[k][idx], np.exp(-np.maximum(d, 0) / soft) * fade * (d <= dmin + 1e-6))
        t[idx] += np.maximum(dmin, 0.01 * W) * 0.9
        alive[idx] = (dmin > 0.002 * W) & (t[idx] < 1.1 * W)
    return {k: np.clip(v * 0.97, 0, 1) for k, v in out.items()}


def bones(h):
    """The amorphous chain: spine_00 at the base, up the middle."""
    z = np.linspace(0.0, h, 5)
    return [(f"spine_{i:02d}", f"spine_{i - 1:02d}" if i else None, (0, 0, z[i]), (0, 0, z[i + 1]), (0, -1, 0), True) for i in range(4)]


def bone_for(z, h):
    return f"spine_{min(3, max(0, int(z / h * 4))):02d}"


def make(mid):
    E = OOZES[mid]
    look = f"{mid.replace('-', ' ').capitalize()} (SRD 5.2.1), built in Blender: {E['look']}."

    def build(fast):
        pre = "".join(w[0].upper() for w in mid.split("-"))[:3]
        W, H = E["size"], E["height"]
        s = Shape()
        rng = np.random.default_rng(5)
        kind = E["kind"]
        extras = []
        feats = []                                                  # (centre, normal, radius, kind) of mouths and eyes on the surface
        if kind == "mound":
            s.add(ellipsoid((0, 0, H * 0.32), (W * 0.42, W * 0.4, H * 0.42)), 0.15 * W, "spine_01", 0.3 * W)
            for k in range(E["lobes"]):
                a = 2 * np.pi * k / E["lobes"] + rng.uniform(-0.3, 0.3)
                r = W * rng.uniform(0.25, 0.4)
                c = np.array([math.cos(a) * r, math.sin(a) * r, H * rng.uniform(0.15, 0.3)])
                s.add(ellipsoid(c, np.array([rng.uniform(0.18, 0.26), rng.uniform(0.18, 0.26), rng.uniform(0.18, 0.3)]) * W * np.array([1, 1, H / W * 1.6])), 0.12 * W, "spine_00", 0.2 * W)
            s.add(ellipsoid((0, 0, 0.02 * H), (W * 0.55, W * 0.52, H * 0.12)), 0.1 * W, "spine_00", 0.2 * W)        # the spreading foot
        elif kind == "mouther":                                     # a heaving lumpy mound of flesh, mouths and eyes all over it
            s.add(ellipsoid((0, 0, H * 0.3), (W * 0.44, W * 0.41, H * 0.45)), 0.15 * W, "spine_01", 0.3 * W)
            s.add(ellipsoid((0, 0, 0.02 * H), (W * 0.56, W * 0.53, H * 0.12)), 0.1 * W, "spine_00", 0.2 * W)
            for k in range(24):                                     # lumps of every size
                a = rng.uniform(0, 2 * np.pi); el = rng.uniform(0.05, 1.35)
                d = np.array([math.cos(a) * math.cos(el), math.sin(a) * math.cos(el), math.sin(el)])
                c = np.array([0, 0, H * 0.3]) + d * np.array([W * 0.36, W * 0.34, H * 0.38])
                r = W * rng.uniform(0.07, 0.2)
                s.add(ellipsoid(c, r * np.array([rng.uniform(0.8, 1.2), rng.uniform(0.8, 1.2), rng.uniform(0.6, 1.0)])), 0.07 * W, bone_for(c[2], H), 0.2 * W)
            for k in range(8):                                      # pseudopods oozing out over the floor
                a = 2 * np.pi * k / 8 + rng.uniform(-0.3, 0.3)
                d = np.array([math.cos(a), math.sin(a), 0.0])
                s.add(cone(d * W * 0.42 + np.array([0, 0, 0.08 * H]), d * W * rng.uniform(0.62, 0.75) + np.array([0, 0, 0.03 * H]), 0.09 * W, 0.04 * W), 0.08 * W, "spine_00", 0.15 * W)
            # mouths and eyes, spread out over the surface (no two touching)
            spots = []
            want = [("mouth", W * rng.uniform(0.045, 0.08)) for _ in range(13)] + [("eye", W * rng.uniform(0.04, 0.06)) for _ in range(4)] + \
                   [("eye", W * rng.uniform(0.014, 0.035)) for _ in range(30)]
            for kd, r in want:
                for _try in range(60):
                    a = rng.uniform(0, 2 * np.pi); el = rng.uniform(-0.05, 1.4)
                    d = np.array([math.cos(a) * math.cos(el), math.sin(a) * math.cos(el), math.sin(el)])
                    q = s.trace(np.array([0, 0, H * 0.3]), d, 2 * W)
                    if q[2] < 0.04 * H or any(np.linalg.norm(q - q2) < (r + r2) * 1.5 + 0.01 * W for q2, _, r2, _ in spots):
                        continue
                    nn = unit(K.grad(s, K.A(q)[None])[0])
                    spots.append((q, nn, r, kd)); break
            for q, nn, r, kd in spots:
                b_ = bone_for(q[2], H)
                if kd == "mouth":
                    s.add(torus(q - nn * 0.15 * r, nn, r, 0.34 * r), 0.25 * r, b_, r)              # the lips
                    s.cut(ellipsoid(q + nn * 0.1 * r, (r * 0.95, r * 0.95, r * 0.95)), 0.15 * r)
                else:
                    s.add(torus(q - nn * 0.2 * r, nn, r * 0.95, 0.28 * r), 0.2 * r, b_, r)           # a lid ring round the eye
                    s.cut(sphere(q + nn * 0.25 * r, r * 0.92), 0.1 * r)
            feats = spots
        elif kind == "lemure":                                      # a melting humanoid: sagging head and torso over a puddle of itself
            s.add(ellipsoid((0, 0.02 * W, 0.012 * H), (0.6 * W, 0.56 * W, 0.03 * H)), 0.05 * W, "spine_00", 0.2 * W)          # the puddle
            for k in range(7):
                a = 2 * np.pi * k / 7 + rng.uniform(-0.3, 0.3); r = W * rng.uniform(0.38, 0.55)
                s.add(ellipsoid((math.cos(a) * r, math.sin(a) * r, 0.01 * H), (W * rng.uniform(0.14, 0.22), W * rng.uniform(0.12, 0.18), 0.025 * H)), 0.06 * W, "spine_00", 0.15 * W)
            s.add(cone((0, 0.01 * W, 0.04 * H), (0, 0.0, 0.43 * H), 0.27 * W, 0.19 * W), 0.12 * W, "spine_00", 0.3 * W)        # the sagging lower body
            for sg in (1, -1):                                                                                                  # two legs half melted into it
                s.add(cone((sg * 0.1 * W, -0.04 * W, 0.42 * H), (sg * 0.14 * W, -0.1 * W, 0.06 * H), 0.11 * W, 0.12 * W), 0.08 * W, "spine_00", 0.15 * W)
            for z_, r_ in ((0.15, 0.24), (0.29, 0.21)):                                                                         # sagging folds of flesh
                s.add(torus((0, -0.015 * W, z_ * H), (0, 0.25, 1.0), r_ * W, 0.06 * W), 0.1 * W, bone_for(z_ * H, H), 0.1 * W)
            for k in range(11):                                                                                                  # runs of molten flesh down to the pool
                a = 2 * np.pi * k / 11 + rng.uniform(-0.2, 0.2); z0 = rng.uniform(0.3, 0.55) * H
                rz = lambda z: float(np.interp(z / H, [0.04, 0.43, 0.6], [0.27, 0.19, 0.2])) * W
                d = np.array([math.cos(a), math.sin(a), 0.0])
                s.add(cone(d * rz(z0) * 0.92 + np.array([0, 0, z0]), d * (rz(0.06 * H) + 0.03 * W) + np.array([0, 0, 0.04 * H]), 0.035 * W, 0.06 * W), 0.07 * W, "spine_00", 0.08 * W)
            s.add(ellipsoid((0, 0.0, 0.6 * H), (0.21 * W, 0.14 * W, 0.13 * H)), 0.08 * W, "spine_02", 0.2 * W)                 # chest
            s.add(ellipsoid((0, -0.05 * W, 0.47 * H), (0.19 * W, 0.15 * W, 0.09 * H)), 0.08 * W, "spine_01", 0.2 * W)           # sagging belly
            for sg in (1, -1):
                s.add(ellipsoid((sg * 0.16 * W, 0.01 * W, 0.67 * H), (0.1 * W, 0.08 * W, 0.06 * H)), 0.06 * W, "spine_02", 0.1 * W)   # slumped shoulders
                s.add(cone((sg * 0.2 * W, 0, 0.66 * H), (sg * 0.27 * W, -0.07 * W, 0.5 * H), 0.075 * W, 0.06 * W), 0.05 * W, "spine_02", 0.1 * W)   # arm stub
                s.add(sphere((sg * 0.28 * W, -0.08 * W, 0.49 * H), 0.065 * W), 0.04 * W, "spine_02", 0.1 * W)
                s.add(cone((sg * 0.28 * W, -0.08 * W, 0.47 * H), (sg * 0.3 * W, -0.1 * W, 0.34 * H), 0.04 * W, 0.015 * W), 0.03 * W, "spine_01", 0.06 * W)  # a drip off it
            s.add(cone((0, 0.0, 0.68 * H), (0, -0.03 * W, 0.8 * H), 0.09 * W, 0.075 * W), 0.05 * W, "spine_03", 0.1 * W)        # neck
            hc = np.array([0, -0.07 * W, 0.85 * H]); hs = 0.095 * H
            s.add(ellipsoid(hc, (0.85 * hs, 0.95 * hs, 1.0 * hs)), 0.04 * W, "spine_03", 0.1 * W)                                 # skull, hunched forward
            s.add(ellipsoid(hc + np.array([0, -0.6, 0.35]) * hs, (0.75 * hs, 0.35 * hs, 0.22 * hs)), 0.04 * W, "spine_03", 0.08 * W)   # heavy brow
            for sg in (1, -1):
                s.add(ellipsoid(hc + np.array([sg * 0.55, -0.5, -0.8]) * hs, (0.42 * hs, 0.38 * hs, 0.62 * hs)), 0.05 * W, "spine_03", 0.08 * W)   # drooping jowls
                s.add(ellipsoid(hc + np.array([sg * 0.45, -0.75, -0.15]) * hs, (0.3 * hs, 0.22 * hs, 0.2 * hs)), 0.03 * W, "spine_03", 0.06 * W)    # bags under the eyes
            s.add(ellipsoid(hc + np.array([0, -0.6, -0.95]) * hs, (0.42 * hs, 0.32 * hs, 0.35 * hs)), 0.05 * W, "spine_03", 0.08 * W)   # sagging chin
            s.add(ellipsoid(hc + np.array([0.04, -0.98, -0.05]) * hs, (0.16 * hs, 0.2 * hs, 0.3 * hs)), 0.03 * W, "spine_03", 0.05 * W)  # a melted nose
            spots = []
            for sg in (1, -1):                                       # sunken, sagging eye sockets with blank eyes
                q = s.trace(hc + np.array([sg * 0.35, 0, 0.0]) * hs, np.array([sg * 0.3, -1.0, -0.15]), 3 * hs)
                nn = unit(np.array([sg * 0.3, -1.0, -0.15]))
                ca, sa = math.cos(sg * 0.5), math.sin(sg * 0.5)                  # sockets sliding down and out
                s.cut(ellipsoid(q + nn * 0.05 * hs - np.array([0, 0, 0.08 * hs]), (0.24 * hs, 0.3 * hs, 0.4 * hs), np.array([[ca, 0, -sa], [0, 1, 0], [sa, 0, ca]])), 0.05 * hs)
                spots.append((q - nn * 0.12 * hs, nn, 0.17 * hs, "blank"))
            q = s.trace(hc + np.array([0.03, 0, -0.6]) * hs, np.array([0.05, -1.0, -0.1]), 3 * hs)                                       # the slack, lopsided mouth
            s.cut(ellipsoid(q + np.array([0, 0.05, -0.08]) * hs, (0.4 * hs, 0.3 * hs, 0.34 * hs), np.array([[0.97, 0, -0.24], [0, 1, 0], [0.24, 0, 0.97]])), 0.05 * hs)
            s.add(ellipsoid(q + np.array([0.04, -0.05, -0.5]) * hs, (0.36 * hs, 0.16 * hs, 0.14 * hs)), 0.04 * hs, "spine_03", 0.05 * W)   # a hanging lower lip
            spots.append((q + np.array([0, 0.1, 0]) * hs, np.array([0, -1.0, 0]), 0.3 * hs, "mouth"))
            feats = spots
        elif kind == "cube":
            s.add(rbox((0, 0, H / 2), (W / 2, W / 2, H / 2), rnd=0.08 * W), 0.02, "spine_01", 0.5 * W)
        elif kind == "wisp":                                       # a glowing orb hovering at head height
            s.add(sphere((0, 0, H * 0.85), W * 0.4), 0.02, "spine_03", 0.2)
        elif kind == "mimic":
            # the chest body; the lid is a separate part on spine_03 (it opens in the bite)
            s.add(rbox((0, 0, 0.3 * H), (0.5 * W, 0.32 * W, 0.28 * H), rnd=0.03), 0.01, "spine_01", 0.2)
            for sg in (1, -1):
                for k in (-1, 1):
                    s.add(ellipsoid((sg * 0.38 * W, k * 0.22 * W, 0.04 * H), (0.08 * W, 0.08 * W, 0.08 * H)), 0.04, "spine_00", 0.1)   # pseudopod feet
        # height field cut: nothing below the floor
        lo = np.array([-W * 0.8, -W * 0.8, -0.02]); hi = np.array([W * 0.8, W * 0.8, H * 1.15])
        h = max(W, H) * (0.012 if fast else 0.0045)
        V, Q = s.mesh(lo, hi, h, band=8)
        fmask = np.zeros(len(V)); mouth = np.zeros(len(V)); lip = np.zeros(len(V))
        for q, nn, r, kd in feats:
            dq = np.linalg.norm(V - q, axis=1)
            fmask = np.maximum(fmask, sstep(r * 2.2, r * 1.3, dq))
            if kd == "mouth":
                mouth = np.maximum(mouth, sstep(r * 1.0, r * 0.7, dq))
                lip = np.maximum(lip, sstep(r * 1.55, r * 1.15, dq) * (1 - sstep(r * 1.0, r * 0.7, dq)))
        if kind != "cube":                                         # wobbly surface (still round the eyes and mouths)
            V = V + K.vertex_normals(V, Q) * ((0.012 * W * K.lumps(V / W, 6, 3, 5) + 0.004 * W * K.lumps(V / W, 22, 5, 7)) * (1 - fmask))[:, None]
        else:                                                      # a slight quiver
            V = V + K.vertex_normals(V, Q) * (0.004 * W * K.lumps(V / W, 3, 2, 4))[:, None]
        if kind != "wisp":
            V[:, 2] = np.maximum(V[:, 2], 0.0)
        wts = {}
        for i in range(4):
            zc = (i + 0.5) / 4 * H
            wts[f"spine_{i:02d}"] = np.exp(-((V[:, 2] - zc) / (0.22 * H)) ** 2)
        tot = sum(wts.values()) + 1e-9
        wts = {k: v / tot for k, v in wts.items()}
        attrs = {}
        if kind == "wisp":
            mat = K.glow(f"{pre}_Light", E["col"], 12.0, base=E["col"])
        elif kind in ("mouther", "lemure"):
            mat = flesh_mat(f"{pre}_Flesh", E["col"], E["dark"], E["vein"], E["rough"], E["sss"])
            attrs = {"mouth": mouth, "lip": lip}
        elif kind == "cube":
            mat = jelly_mat(f"{pre}_Jelly", E["col"])
            Nn = K.vertex_normals(V, Q)
            contents = cube_contents(W, np.random.default_rng(9))
            g = ghost(V, Nn, contents, W)
            attrs = {f"in_{k}": v for k, v in g.items()}
            ex = np.abs(V[:, :2]).max(1); ez = np.abs(V[:, 2] - H / 2)
            edge = np.sort(np.stack([np.abs(V[:, 0]), np.abs(V[:, 1]), ez], 1), 1)[:, 1]        # second-largest offset: near an edge
            attrs["rim"] = sstep(W * 0.38, W * 0.48, edge)
        else:
            mat = goo_mat(f"{pre}_Goo", E["col"], E["rough"], E["sss"], clear=False, mottle=E.get("mottle"))
        arm = K.armature(f"{pre}_Rig", bones(H))
        Part(f"{pre}_Body").add((V, Q), mat, weights=wts, attrs=attrs).object(arm)
        if kind == "cube":                                         # the bits poking out: a sword's hilt from the top, a thighbone's knob
            p = Part(f"{pre}_Contents")
            s3 = W / 3.0
            bone_m = K.flat(f"{pre}_Bone", (0.5, 0.45, 0.33), 0.55)
            rust = K.metal(f"{pre}_Rust", (0.3, 0.14, 0.06), 0.6)
            iron = K.metal(f"{pre}_Iron", (0.12, 0.11, 0.1), 0.45)
            leather = K.flat(f"{pre}_Grip", (0.06, 0.035, 0.02), 0.7)
            a0 = np.array([-0.2, -0.15, 1.7]) * s3; a1 = np.array([-0.55, -0.35, 2.9]) * s3
            ax = unit(a1 - a0)
            p.add(K.tube(np.array([a0 + (a1 - a0) * 0.82, a1]), np.array([0.045, 0.045]) * s3, 4, squash=0.22), rust, bone=bone_for(a1[2], H))   # blade where it leaves the jelly
            sd = unit(np.cross(ax, (0.3, 0.1, 1.0)))
            p.add(K.tube(np.array([a1 - sd * 0.16 * s3, a1 + sd * 0.16 * s3]), np.array([0.025, 0.025]) * s3, 8), iron, bone=bone_for(a1[2], H))  # crossguard
            g1 = a1 + ax * 0.32 * s3
            p.add(K.tube(np.array([a1, g1]), np.array([0.026, 0.024]) * s3, 10), leather, bone=bone_for(a1[2], H))                          # grip
            p.add(K.ball(g1 + ax * 0.03 * s3, 0.045 * s3, 14), iron, bone=bone_for(a1[2], H))                                                # pommel
            b0 = np.array([1.0, -1.42, 0.87]) * s3; b1 = np.array([1.0, -1.7, 0.88]) * s3
            p.add(K.tube(np.array([b0, b1]), np.array([0.035, 0.035]) * s3, 10), bone_m, bone=bone_for(b1[2], H))
            for sg in (1, -1):
                p.add(K.ball(b1 + np.array([sg * 0.035, -0.02, 0]) * s3, 0.045 * s3, 14), bone_m, bone=bone_for(b1[2], H))                    # condyles
            p.object(arm)
        if E.get("bubbles"):                                      # glossy blisters on the surface
            p = Part(f"{pre}_Bubbles")
            for k in range(E["bubbles"]):
                a = rng.uniform(0, 6.28); el = rng.uniform(0.2, 1.3)
                d = np.array([math.cos(a) * math.cos(el), math.sin(a) * math.cos(el), math.sin(el)])
                q = s.trace(np.array([0, 0, H * 0.3]), d, 2 * W)
                p.add(K.ball(q, W * rng.uniform(0.02, 0.06), 14, squash=(1, 1, 0.7)), mat, bone=bone_for(q[2], H))
            p.object(arm)
        if feats:                                                  # eyes in their sockets, teeth round every mouth
            p = Part(f"{pre}_Eyes")
            eye = K.eye(f"{pre}_Eye", (0.5, 0.42, 0.08), size=1.5) if kind == "mouther" else K.flat(f"{pre}_Blank", (0.55, 0.5, 0.38), 0.25)
            teeth = K.flat(f"{pre}_Teeth", (0.45, 0.4, 0.28), 0.35)
            for q, nn, r, kd in feats:
                b_ = bone_for(q[2], H)
                if kd in ("eye", "blank"):
                    look = unit(nn + rng.normal(size=3) * 0.25) if kd == "eye" else nn
                    c_ = q - nn * 0.15 * r
                    BV, BF = K.ball(c_, r * 0.95, 16)
                    ang = np.arccos(np.clip(((BV - c_) / (r * 0.95)) @ look, -1, 1))
                    p.add((BV, BF), eye, bone=b_, attrs={"eye": ang})
                elif kd == "mouth" and kind == "mouther":
                    sd = unit(np.cross(nn, (0.3, 0.2, 1.0))); up = np.cross(nn, sd)
                    nt = 9 if r > 0.06 * W else 7
                    for j in range(nt):
                        a = 2 * np.pi * (j + 0.5) / nt
                        rd = sd * math.cos(a) + up * math.sin(a)
                        b0 = q + rd * r * 0.9 - nn * 0.12 * r
                        p.add(K.tube(np.array([b0, b0 + (-rd * 0.55 + nn * 0.5) * r * 0.75]), np.array([0.16, 0.015]) * r, 6), teeth, bone=b_)
            p.object(arm)
        if kind == "mimic":
            p = Part(f"{pre}_Chest")
            wood = K.wood(f"{pre}_Wood", (0.2, 0.1, 0.045))
            iron = K.metal(f"{pre}_Iron", (0.15, 0.14, 0.13), 0.5, scratches=0.4)
            teeth = K.flat(f"{pre}_Teeth", (0.7, 0.65, 0.5), 0.35)
            tongue = K.flat(f"{pre}_Tongue", (0.25, 0.04, 0.12), 0.3)
            hz = 0.58 * H
            for x in (-0.42, 0.0, 0.42):                             # iron bands round the box
                p.add(K.superbox((0.06 * W, 0.66 * W, 0.58 * H), K.frame(np.array([x * W, 0, 0.3 * H]), (0, 0, 1.0), (1, 0, 0)), e=0.15, n=10), iron, bone="spine_01")
            # the lid: a half cylinder hinged at the back, tilted open
            nu, nv = 16, 14
            hinge = np.array([0, 0.32 * W, hz])
            ang = math.radians(55)
            G = np.zeros((nu, nv, 3))
            for i, a in enumerate(np.linspace(0, math.pi, nu)):
                for j, x in enumerate(np.linspace(-0.5, 0.5, nv)):
                    yz = np.array([-0.32 * W * (1 - math.cos(a)) , 0.2 * H * math.sin(a)])
                    y = yz[0] * math.cos(ang) + yz[1] * math.sin(ang); z = -yz[0] * math.sin(ang) + yz[1] * math.cos(ang)   # swung up and back
                    G[i, j] = hinge + np.array([x * W, y, z])
            V2, F2 = K.sheet(np.transpose(G, (1, 0, 2)), 0.03 * W)
            p.add((V2, F2), wood, bone="spine_03")
            for i in range(14):                                     # teeth on the box rim and the lid rim
                x = (-0.45 + 0.9 * i / 13) * W
                p.add(K.tube(np.array([[x, -0.3 * W, hz - 0.01], [x, -0.32 * W, hz + 0.08 * H]]), np.array([0.025, 0.002]) * W, 6), teeth, bone="spine_02")
                lip = G[-1, int(i / 13 * (nv - 1))]
                p.add(K.tube(np.array([lip, lip + unit(hinge - lip) * 0.02 * H + np.array([0, -0.04, -0.07]) * H]), np.array([0.022, 0.002]) * W, 6), teeth, bone="spine_03")
            p.add(K.tube(K.smooth_path([np.array([0, 0.0, hz]), np.array([0, -0.35, hz + 0.1]) * np.array([W, W, 1]), np.array([0.05, -0.6, hz - 0.15]) * np.array([W, W, 1]),
                                        np.array([0.1, -0.7, 0.05]) * np.array([W, W, 1])], 20), np.linspace(0.07, 0.03, 20) * W, 12, squash=0.4), tongue, bone="spine_02")
            p.object(arm, sharp=40)
        return arm
    return build, look
