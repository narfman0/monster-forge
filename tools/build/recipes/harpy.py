"""Harpy (SRD 5.2.1, medium monstrosity), built in Blender.

Look: a gaunt woman about 1.7 m tall whose arms are a vulture's wings: long dark-brown primaries from the hands,
secondaries along the forearms, rows of coverts over them, a ragged ruff of feathers on the shoulders. Feathers
cover the chest and run from the waist to the knees; below them scaly grey bird legs end in hooked black talons.
Grey-green, sallow skin, a hollow-cheeked face with a hooked nose, pointed ears, sunken yellow eyes and a thin,
cruel mouth; long, matted black hair. Unarmed: she fights with talons (the clips' melee).
"""
import math
import numpy as np
import kit as K
from kit import A, Shape, Part, Offset, Union, sphere, ellipsoid, cone, chain, sstep, unit
from humanoid import Body, MIR

LOOK = __doc__
M = {}
part = lambda b: (b or "").split(".")[0]


def feather_mat(name, dark, light, rough=0.6):
    m, nt, b = K._new(name); N = K.Nodes(nt)
    col = N.ramp(N.attr("along"), [(0.0, tuple(c * 1.6 for c in dark)), (0.55, dark), (0.92, light), (1.0, tuple(c * 0.6 for c in light))])
    rach = N.ramp(N.attr("across"), [(0.0, (1, 1, 1)), (0.07, (0, 0, 0))])                  # the shaft
    col = N.mix(N.math("MULTIPLY", rach, 0.8), col, (0.55, 0.5, 0.42))
    vane = N.node("ShaderNodeTexWave"); vane.inputs["Scale"].default_value = 60.0; vane.inputs["Distortion"].default_value = 1.5
    N.link(N.rest(), vane.inputs["Vector"])
    v = K._o(vane, "Factor", "Fac")
    col = N.mix(N.math("MULTIPLY", v, 0.25), col, N.mix(1.0, col, (0.6, 0.6, 0.6), "MULTIPLY"))
    N.link(N.grime(col, 0.3), b.inputs["Base Color"])
    K._set(b, rough=rough, sheen=0.3)
    N.link(N.bump(N.math("ADD", v, N.math("MULTIPLY", rach, 1.5)), 0.35, 0.0015), b.inputs["Normal"])
    return m


def feather(root, d, side, L, w, curl=0.12, n=10, droop=None):
    """A tapered feather blade lying on the plane of d and side: (V, faces, along, across)."""
    t = np.linspace(0, 1, n)[:, None]; v = np.linspace(-1, 1, 5)[None, :]
    up = unit(np.cross(d, side))
    width = w * np.sqrt(np.clip(1 - t, 0, 1)) * (0.55 + 0.45 * np.sin(np.pi * np.clip(t * 1.25, 0, 1))) + 0.002
    asym = 0.35 * w * (1 - t)                                        # the leading vane is narrow
    G = (A(root)[None, None, :] + A(d)[None, None, :] * (t * L)[..., None] + A(side)[None, None, :] * ((v * width) + np.where(v < 0, asym * v * 0.6, 0))[..., None]
         + A(up)[None, None, :] * (curl * L * t ** 2 + 0.1 * w * (1 - v ** 2))[..., None])
    G = np.broadcast_to(G, (n, 5, 3)).copy()
    V, Fs = K.sheet(G, 0.0018)
    along = np.concatenate([np.repeat(np.linspace(0, 1, n), 5)] * 2)
    across = np.concatenate([np.tile(np.abs(np.linspace(-1, 1, 5)), n)] * 2)
    return V, Fs, along, across


def wings(B, arm):
    """Each arm carries a wing: primaries from the hand, secondaries along the forearm, tertials at the elbow,
    two rows of coverts, scapulars on the shoulder. Lengths are in the body's reference units."""
    p = Part("Hrp_Wings")
    UP, W, hs = B.UP, B.W, B.hands
    for S, sg in (("L", 1), ("R", -1)):
        R = B.arm_R(sg)
        m = MIR if sg < 0 else np.ones(3)

        def ap(x, y, z):
            return B.arm_pt((x, y, z), sg)

        def ad(x, y, z):
            v = R @ np.array([x, y, z], float)
            return unit(v * m)
        down = ad(0, 0, -1)
        rows = []
        # primaries: fan out from the hand
        for i in range(10):
            t = i / 9.0
            ang = math.radians(10 + 72 * t)                                   # fanned from along the arm to hanging down
            rows.append(("prim", ap(W + 0.06 - 0.05 * t, 0.012, -0.004), ad(math.cos(ang), 0.28, -math.sin(ang)), 0.62 - 0.2 * t, 0.055, f"hand.{S}"))
        for i in range(11):                                                    # secondaries along the forearm
            t = i / 10.0
            x = W - 0.01 - FORE_SPAN(B) * t
            rows.append(("sec", ap(x, 0.02, -0.006), ad(0.12 - 0.2 * t, 0.42, -1.0), 0.46 - 0.06 * t, 0.06, f"forearm.{S}" if t > 0.12 else f"hand.{S}"))
        for i in range(6):                                                     # tertials and the inner wing at the elbow
            t = i / 5.0
            x = UP + 0.02 - 0.18 * t
            rows.append(("ter", ap(x, 0.03, -0.004), ad(-0.2 - 0.25 * t, 0.5, -1.0), 0.36 - 0.1 * t, 0.06, f"upper_arm.{S}" if x < UP else f"forearm.{S}"))
        for i in range(16):                                                    # greater coverts over them
            t = i / 15.0
            x = W + 0.04 - (W + 0.04 - UP + 0.12) * t
            bone = f"hand.{S}" if x > W else f"forearm.{S}" if x > UP else f"upper_arm.{S}"
            rows.append(("cov", ap(x, 0.018, 0.006), ad(0.2 - 0.4 * t, 0.45, -1.0), 0.24, 0.05, bone))
        for i in range(14):                                                    # lesser coverts, short, on the leading edge
            t = i / 13.0
            x = W + 0.02 - (W - UP + 0.1) * t
            bone = f"hand.{S}" if x > W else f"forearm.{S}" if x > UP else f"upper_arm.{S}"
            rows.append(("les", ap(x, 0.012, 0.02), ad(0.1 - 0.3 * t, 0.5, -1.0), 0.12, 0.04, bone))
        for i in range(8):                                                     # scapulars on the shoulder and upper arm
            t = i / 7.0
            rows.append(("sca", ap(0.02 + 0.22 * t, 0.03, 0.03), ad(-0.3, 0.6, -1.0), 0.2 + 0.06 * t, 0.05, f"upper_arm.{S}" if t > 0.2 else f"shoulder.{S}"))
        rng = np.random.default_rng(11 if sg > 0 else 12)
        for kind, root, d, L, w, bone in rows:
            side = unit(np.cross(d, ad(0, 1, 0)))                          # the blade lies in the hanging wing's plane
            jitter = unit(d + rng.normal(0, 0.04, 3))
            V, Fs, along, across = feather(root, jitter, side, L * rng.uniform(0.92, 1.06), w, curl=0.08 if kind in ("prim", "sec") else 0.2)
            V = V / 1.0
            if sg < 0:
                Fs = [f[:, ::-1] for f in Fs]
            if kind in ("sec", "ter") and bone.startswith("forearm"):
                xs = (V - A(B.J * m)) @ ad(1, 0, 0)
                wa = sstep(UP - 0.02, UP + 0.08, xs)
                wts = {bone: wa, f"upper_arm.{S}": 1 - wa}
                p.add((V, Fs), M["feather"], weights=wts, attrs={"along": along, "across": across})
            else:
                p.add((V, Fs), M["feather"], bone=bone, attrs={"along": along, "across": across})
    p.object(arm)


def FORE_SPAN(B):
    return B.FORE + 0.05


def feathered(B, arm):
    """Feathers as geometry over the chest and from the waist to the knees (kit.Fur, feather locks)."""
    T, KZ = B.T, B.KNEE[2]
    h = 0.006 if B.fast else 0.0032
    keep = lambda b: part(b) in ("hips", "spine", "thigh")
    sub = B.S.only(keep)
    clips = [lambda P: (KZ + 0.04) - P[:, 2], lambda P: P[:, 2] - (T + 0.2)]
    base = Offset(sub, 0.006, clips)
    fur = K.Fur(base, 0.026, 0.03, 2.2, [((0, 0.3, -1.0), None)], None, feathers=lambda P: np.ones(len(P), K.F), feather_cell=0.032, soft=2.5)
    lo, hi = B.box()
    lo = np.array([lo[0], -0.3, KZ - 0.05]); hi = np.array([hi[0], 0.3, T + 0.26])
    V, Q = fur.mesh(lo, hi, h, band=8)
    Nn = K.vertex_normals(V, Q)
    groove = 1 - fur.clump(V.astype(K.F))
    w = B.weights(V, sub)
    Part("Hrp_Plumage").add((V, Q), M["plumage"], weights=w, attrs={"tone": np.full(len(V), 0.55), "groove": groove, "bare": np.zeros(len(V)),
                                                                    "accent": sstep(-0.2, -0.8, Nn[:, 2])}).object(arm)
    keep2 = lambda b: part(b) in ("chest", "spine", "shoulder")
    sub2 = B.S.only(keep2)
    clips2 = [lambda P: (T + 0.3) - P[:, 2], lambda P: P[:, 2] - (T + 0.6)]
    fur2 = K.Fur(Offset(sub2, 0.005, clips2), 0.022, 0.026, 2.0, [((0, 0.1, -1.0), None)], None, feathers=lambda P: np.ones(len(P), K.F), feather_cell=0.026)
    lo2 = np.array([-0.32, -0.3, T + 0.26]); hi2 = np.array([0.32, 0.3, T + 0.64])
    V, Q = fur2.mesh(lo2, hi2, h, band=8)
    Part("Hrp_Ruff").add((V, Q), M["plumage"], weights=B.weights(V, sub2), attrs={"tone": np.full(len(V), 0.7), "groove": 1 - fur2.clump(V.astype(K.F)),
                                                                                  "bare": np.zeros(len(V)), "accent": np.zeros(len(V))}).object(arm)


def talons(B, arm):
    p = Part("Hrp_Talons")
    for S, sg in (("L", 1), ("R", -1)):
        m = MIR if sg < 0 else np.ones(3)
        base = (B.BALL + np.array([0, 0.01, 0.015])) * m
        for ang, L in ((-25, 0.11), (0, 0.13), (25, 0.11), (180, 0.07)):          # three forward, one back
            d = np.array([math.sin(math.radians(ang)) * sg, -math.cos(math.radians(ang)), 0.0])
            toe0 = base + d * 0.01
            toe1 = toe0 + d * L + np.array([0, 0, -0.012])
            p.add(K.tube(K.smooth_path([toe0, (toe0 + toe1) / 2 + np.array([0, 0, 0.006]), toe1], 8), np.linspace(0.014, 0.01, 8), 10), M["scales"], bone=f"toe.{S}" if ang != 180 else f"foot.{S}")
            c0 = toe1; c1 = toe1 + d * 0.045 + np.array([0, 0, -0.03])
            p.add(K.tube(K.smooth_path([c0, c0 + d * 0.03 + np.array([0, 0, 0.004]), c1], 8), np.linspace(0.009, 0.001, 8), 10), M["talon"], bone=f"toe.{S}" if ang != 180 else f"foot.{S}")
    p.object(arm, sharp=50)


def hair(B, arm):
    hp, H, T = B.hp, B.head, B.T
    cap = Shape(); cap.add(ellipsoid(hp(0, 0.016, 0.02), np.array((0.088, 0.106, 0.104)) * H), bone="head", r=0.1)
    n = unit((0.0, 0.5, 0.86)); p0 = hp(0, -0.08, 0.05)
    locks = Shape()
    rng = np.random.default_rng(3)
    zs = np.linspace(B.N1[2] + 0.05, T + 0.28, 7)
    for x0 in np.linspace(-0.075, 0.075, 7):
        sway = rng.normal(0, 0.012, 7)
        pts = [hp(x0, 0.07, 0.06), hp(x0 * 1.1, 0.1, 0.0)] + [np.array([x0 * (1.3 + 0.4 * i / 6) + sway[i], 0.11 + 0.02 * i, zs[i]]) for i in range(7)]
        locks.add(chain(pts, [0.026 * H, 0.03 * H] + list(np.linspace(0.03, 0.012, 7))), 0.02, "head", 0.1)
    for sg in (1, -1):                                                                  # strands falling past the face
        pts = [hp(sg * 0.06, -0.06, 0.06), hp(sg * 0.085, -0.05, -0.03), hp(sg * 0.095, -0.04, -0.1), np.array([sg * 0.11, -0.03, B.N0[2]]),
               np.array([sg * 0.12, -0.06, T + 0.46])]
        locks.add(chain(pts, [0.016 * H, 0.02 * H, 0.018 * H, 0.014, 0.008]), 0.014, "head", 0.1)
    hairf = Union(Offset(cap, 0.0, [lambda P: -((P - A(p0)) @ A(n))]), locks)
    lo = np.array([-0.26, -0.2, T + 0.24]); hi = np.array([0.26, 0.34, B.top + 0.04])
    V, Q = hairf.mesh(lo, hi, 0.005 if B.fast else 0.0026, band=8)
    Nn = K.vertex_normals(V, Q)
    V = V + Nn * (0.003 * K.lumps(V * np.array([1.0, 1.0, 0.2]), 240, 3, 11) + 0.005 * K.lumps(V * np.array([1.0, 1.0, 0.3]), 45, 4, 7))[:, None]
    wh = sstep(B.N0[2] + 0.01, B.N1[2] + 0.03, V[:, 2])
    Part("Hrp_Hair").add((V, Q), M["hair"], weights={"head": wh, "chest": 1 - wh}).object(arm, sharp=40)


def build(fast):
    B = Body("Hrp", fast=fast, height=1.7, legs=1.04, arms=1.08, hands=1.15, feet=1.1, shoulders=0.92, hips=0.98, waist=0.78,
             neck=0.85, bulk=0.82, bust=0.5, jaw=0.95, chin=1.05, brow=1.15, nose=1.12, snub=0.0, lips=0.65, mouth=1.1,
             cheek=0.75, ears="point", ear=1.15, eyes=0.95, lid=8.0, lid_low=17.0)
    hp, H = B.hp, B.head
    for sg in (1, -1):
        B.S.cut(ellipsoid(hp(sg * 0.05, -0.05, -0.05), np.array((0.014, 0.02, 0.018)) * H), 0.012)          # hollow cheeks
    # bird shins: lean and scaly, the toes replaced by talons
    B.S.ops = [o for o in B.S.ops if not (o[0] == "u" and part(o[3]) == "toe")]
    M["skin"] = K.skin("Hrp_Skin", (0.2, 0.21, 0.15), lip=(0.12, 0.07, 0.07), scale=K.SCALE, wrinkles=0.8, blotch=0.5)
    M["eye"] = K.eye("Hrp_Eye", (0.75, 0.6, 0.05), white=(0.6, 0.55, 0.35), size=1.1)
    M["feather"] = feather_mat("Hrp_Feather", (0.04, 0.028, 0.02), (0.2, 0.16, 0.12))
    M["plumage"] = K.fur_mat("Hrp_Plumage", base=(0.045, 0.03, 0.022), dark=(0.02, 0.014, 0.01), pale=(0.3, 0.25, 0.2),
                             accent=(0.12, 0.1, 0.08), rough=0.65)
    M["scales"] = K.scales("Hrp_Scales", (0.18, 0.17, 0.15), (0.05, 0.05, 0.045), size=400.0, metal=0.0, rough=0.55)
    M["talon"] = K.flat("Hrp_Talon", (0.02, 0.018, 0.016), 0.25, coat=0.6)
    M["hair"] = K.hair("Hrp_Hair", (0.02, 0.02, 0.022), rough=0.55, sheen=0.05)
    arm = K.armature("Hrp_Rig", B.bones())
    objs = B.build(arm, M["skin"], M["eye"])
    # the lower legs and feet wear scales
    for o in objs:
        pass
    V, Q, w = B.wear(0.004, lambda b: part(b) in ("shin", "foot"), [lambda P: P[:, 2] - (B.KNEE[2] - 0.02)])
    Part("Hrp_LegScales").add((V, Q), M["scales"], weights=w).object(arm, sharp=40)
    wings(B, arm)
    feathered(B, arm)
    talons(B, arm)
    hair(B, arm)
    return arm
