"""Oozes and blob-bodied creatures as shapes on the forge's amorphous rig (a vertical chain spine_00 at the base ..
spine_03 at the top; the anim stage squashes, stretches and leans it, tools/blender_clips.py STACK).

A recipe is two lines:   from oozes import make;  build, LOOK = make("black-pudding")
"""
import math
import numpy as np
import kit as K
from kit import A, Shape, Part, sphere, ellipsoid, cone, chain, rbox, sstep, unit

OOZES = {
    "black-pudding": dict(look="a heaving mound of glossy black tar 3 m across, with slow drips and bubbles, a sheen like oil",
                          size=3.0, height=1.5, kind="mound", col=(0.004, 0.004, 0.005), rough=0.08, sss=0.0, lobes=7, bubbles=14,
                          mottle=(0.022, 0.02, 0.028)),   # oily dark-grey patches: the base alone bakes flat (sRGB 11-12)
    "grayooze": dict(look="a puddle-like grey ooze 1.5 m across, glistening like wet stone, with low pseudopods",
                      size=1.6, height=0.45, kind="mound", col=(0.12, 0.12, 0.11), rough=0.15, sss=0.2, lobes=5),
    "ochre-jelly": dict(look="a translucent yellow-brown jelly 2.5 m across, gelatinous and quivering, with darker cores inside",
                        size=2.6, height=0.9, kind="mound", col=(0.45, 0.28, 0.05), rough=0.1, sss=0.8, lobes=6),
    "gelatinous-cube": dict(look="a 3 m cube of clear quivering jelly tinged green, with bones, a skull, coins and a rusty sword "
                                 "suspended inside",
                            size=3.0, height=3.0, kind="cube", col=(0.55, 0.75, 0.55), rough=0.05, sss=0.0),
    "gibbering-mouther": dict(look="a mound of pale, fleshy ooze covered in dozens of eyes and mouths full of teeth, constantly "
                                   "reshaping",
                              size=1.8, height=1.0, kind="mouther", col=(0.42, 0.3, 0.25), rough=0.4, sss=0.4, lobes=8),
    "lemure": dict(look="a lemure: a molten mass of reddish-grey devil flesh sloughing downward, with a vague human head and "
                        "torso rising from it, blank eyes",
                   size=1.0, height=1.5, kind="lemure", col=(0.22, 0.1, 0.08), rough=0.55, sss=0.3, lobes=4),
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
        if kind in ("mound", "mouther", "lemure"):
            s.add(ellipsoid((0, 0, H * 0.32), (W * 0.42, W * 0.4, H * 0.42)), 0.15 * W, "spine_01", 0.3 * W)
            for k in range(E["lobes"]):
                a = 2 * np.pi * k / E["lobes"] + rng.uniform(-0.3, 0.3)
                r = W * rng.uniform(0.25, 0.4)
                c = np.array([math.cos(a) * r, math.sin(a) * r, H * rng.uniform(0.15, 0.3)])
                s.add(ellipsoid(c, np.array([rng.uniform(0.18, 0.26), rng.uniform(0.18, 0.26), rng.uniform(0.18, 0.3)]) * W * np.array([1, 1, H / W * 1.6])), 0.12 * W, "spine_00", 0.2 * W)
            s.add(ellipsoid((0, 0, 0.02 * H), (W * 0.55, W * 0.52, H * 0.12)), 0.1 * W, "spine_00", 0.2 * W)        # the spreading foot
            if kind == "mouther":
                s.add(ellipsoid((0, 0.05 * W, H * 0.62), (W * 0.3, W * 0.3, H * 0.3)), 0.12 * W, "spine_02", 0.2 * W)
            if kind == "lemure":                                   # a torso and a head rising out of the mass
                s.add(ellipsoid((0, 0, H * 0.62), (0.22 * W, 0.16 * W, 0.24 * H)), 0.08, "spine_02", 0.15)
                s.add(sphere((0, -0.02, H * 0.9), 0.11 * H), 0.06, "spine_03", 0.1)
                s.add(ellipsoid((0, -0.07, H * 0.86), (0.07 * H, 0.06 * H, 0.06 * H)), 0.03, "spine_03", 0.1)
                for sg in (1, -1):
                    s.cut(sphere((sg * 0.045 * H, -0.1 * H, H * 0.92), 0.022 * H), 0.01)
                    s.add(cone((sg * 0.2 * W, 0, H * 0.7), (sg * 0.34 * W, -0.1 * W, H * 0.35), 0.06 * W, 0.08 * W), 0.06, "spine_02", 0.1)   # arms melting down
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
        if kind != "cube":                                         # wobbly surface
            V = V + K.vertex_normals(V, Q) * (0.012 * W * K.lumps(V / W, 6, 3, 5) + 0.004 * W * K.lumps(V / W, 22, 5, 7))[:, None]
        if kind != "wisp":
            V[:, 2] = np.maximum(V[:, 2], 0.0)
        wts = {}
        for i in range(4):
            zc = (i + 0.5) / 4 * H
            wts[f"spine_{i:02d}"] = np.exp(-((V[:, 2] - zc) / (0.22 * H)) ** 2)
        tot = sum(wts.values()) + 1e-9
        wts = {k: v / tot for k, v in wts.items()}
        mat = K.glow(f"{pre}_Light", E["col"], 12.0, base=E["col"]) if kind == "wisp" else goo_mat(f"{pre}_Goo", E["col"], E["rough"], E["sss"], clear=(kind == "cube"), mottle=E.get("mottle"))
        arm = K.armature(f"{pre}_Rig", bones(H))
        Part(f"{pre}_Body").add((V, Q), mat, weights=wts).object(arm)
        if kind == "cube":                                         # what it has swallowed
            p = Part(f"{pre}_Contents")
            bone_m = K.flat(f"{pre}_Bone", (0.6, 0.55, 0.42), 0.5)
            gold = K.metal(f"{pre}_Gold", (0.8, 0.6, 0.2), 0.25)
            rust = K.metal(f"{pre}_Rust", (0.3, 0.14, 0.06), 0.6)
            sk = np.array([0.4, -0.2, 1.3]) * W / 3
            p.add(K.ball(sk, 0.11 * W / 3, 18, squash=(0.9, 1.1, 1.0)), bone_m, bone="spine_01")
            for sg in (1, -1):
                p.add(K.ball(sk + np.array([sg * 0.04, -0.09, 0.01]) * W / 3, 0.03 * W / 3, 10), K.flat(f"{pre}_Socket{sg}", (0.05, 0.04, 0.03), 0.7), bone="spine_01")
            for k in range(6):
                a = rng.uniform(0, 6.28); c = np.array([rng.uniform(-0.3, 0.3) * W, rng.uniform(-0.3, 0.3) * W, rng.uniform(0.2, 0.8) * H])
                d = np.array([math.cos(a), math.sin(a), rng.uniform(-0.4, 0.4)])
                p.add(K.tube(np.array([c - d * 0.18 * W / 3, c + d * 0.18 * W / 3]), np.array([0.025, 0.02]) * W / 3, 8), bone_m, bone=bone_for(c[2], H))
            for k in range(30):
                c = np.array([rng.uniform(-0.4, 0.4) * W, rng.uniform(-0.4, 0.4) * W, rng.uniform(0.05, 0.6) * H])
                p.add(K.cyl(c, c + np.array([0, 0, 0.006]), 0.03 * W / 3, 14), gold, bone=bone_for(c[2], H))
            p.add(K.tube(np.array([[-0.7, 0.2, 0.5], [-0.2, 0.4, 1.4]]) * W / 3, np.array([0.03, 0.01]) * W / 3, 4), rust, bone="spine_01")   # a rusty blade
            p.object(arm)
        if E.get("bubbles"):                                      # glossy blisters on the surface
            p = Part(f"{pre}_Bubbles")
            for k in range(E["bubbles"]):
                a = rng.uniform(0, 6.28); el = rng.uniform(0.2, 1.3)
                d = np.array([math.cos(a) * math.cos(el), math.sin(a) * math.cos(el), math.sin(el)])
                q = s.trace(np.array([0, 0, H * 0.3]), d, 2 * W)
                p.add(K.ball(q, W * rng.uniform(0.02, 0.06), 14, squash=(1, 1, 0.7)), mat, bone=bone_for(q[2], H))
            p.object(arm)
        if kind == "mouther":                                     # eyes and mouths all over it
            p = Part(f"{pre}_Eyes")
            eye = K.eye(f"{pre}_Eye", (0.5, 0.45, 0.1), size=1.5)
            teeth = K.flat(f"{pre}_Teeth", (0.75, 0.7, 0.55), 0.35)
            for k in range(40):
                a = rng.uniform(0, 6.28); el = rng.uniform(0.1, 1.2)
                d = np.array([math.cos(a) * math.cos(el), math.sin(a) * math.cos(el), math.sin(el)])
                q = s.trace(np.array([0, 0, H * 0.35]), d, 2 * W)
                if k % 3:
                    r = W * rng.uniform(0.02, 0.05)
                    c_ = q + d * r * 0.2
                    BV, BF = K.ball(c_, r, 14)
                    ang = np.arccos(np.clip(((BV - c_) / r) @ unit(d + np.array([0, -0.6, 0])), -1, 1))
                    p.add((BV, BF), eye, bone=bone_for(q[2], H), attrs={"eye": ang})
                else:
                    side = unit(np.cross(d, (0, 0, 1.0)) + 1e-6)
                    for j in range(6):
                        t0 = q + side * (j - 2.5) * 0.012 * W
                        p.add(K.tube(np.array([t0, t0 + d * 0.025 * W - np.array([0, 0, 0.01 * W])]), np.array([0.006, 0.001]) * W, 6), teeth, bone=bone_for(q[2], H))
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
