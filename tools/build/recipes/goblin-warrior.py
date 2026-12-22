"""Goblin Warrior (SRD 5.2.1, small fey goblinoid), built in Blender.

Look: about 1 m tall, big head on a wiry body, long hands and feet. Green skin, long leaf-shaped ears standing out
sideways with red-pink insides, heavy brow, big bulbous nose, wide mouth with two lower tusks, red eyes, a few
dark spiky tufts on a bald scalp. Scrap leather: a sash over the left shoulder, iron-and-leather pauldrons, wrapped
bracers, a broad belt with a round iron buckle and a pouch, leather tassets at the sides and back over baggy dark
blue trousers, a ragged red loincloth in front, wrapped shins and bare clawed toes. Unarmed: the scimitar, shortbow
and shield are runtime props (data/registry/props.json).
"""
import math
import numpy as np
import kit as K
from kit import Part, Offset, Shape, sphere, ellipsoid, cone, chain, sstep, unit
from humanoid import Body, MIR

LOOK = __doc__
M = {}
part = lambda b: (b or "").split(".")[0]


def zclip(lo=None, hi=None):
    out = []
    if lo is not None:
        out.append(lambda P, lo=lo: lo - P[:, 2])
    if hi is not None:
        out.append(lambda P, hi=hi: P[:, 2] - hi)
    return out


def ring(field, c, n=64, far=0.4):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    D = np.stack([np.cos(a), np.sin(a), np.zeros(n)], 1)
    P = K.trace(field, np.tile(c, (n, 1)), D, far=far)
    return P, K.grad(field, P)


def addw(p, VF, mat, wf):
    """Add a chunk weighted by a function of its own vertices."""
    p.add(VF, mat, weights=wf(np.asarray(VF[0], float)))


def materials():
    M["skin"] = K.skin("Gob_Skin", (0.05, 0.12, 0.022), lip=(0.05, 0.06, 0.02), scale=K.SCALE)
    M["eye"] = K.eye("Gob_Eye", (0.75, 0.05, 0.015), white=(0.72, 0.6, 0.38), size=1.3)
    M["inner"] = K.skin("Gob_EarInner", (0.32, 0.06, 0.04), scale=K.SCALE)
    M["tooth"] = K.flat("Gob_Tooth", (0.62, 0.55, 0.38), 0.4)
    M["claw"] = K.flat("Gob_Claw", (0.11, 0.035, 0.025), 0.35, coat=0.3)
    M["hair"] = K.hair("Gob_Hair", (0.006, 0.01, 0.006), rough=0.55, sheen=0.05)
    M["leather"] = K.leather("Gob_Leather", (0.1, 0.048, 0.022))
    M["dark"] = K.leather("Gob_LeatherDark", (0.035, 0.022, 0.014))
    M["iron"] = K.metal("Gob_Iron", (0.22, 0.22, 0.24), 0.45, scratches=0.35)
    M["brass"] = K.metal("Gob_Brass", (0.55, 0.38, 0.14), 0.35, scratches=0.2)
    M["blue"] = K.cloth("Gob_Trousers", (0.025, 0.04, 0.075))
    M["red"] = K.cloth("Gob_Red", (0.26, 0.018, 0.012))
    M["wrap"] = K.cloth("Gob_Wrap", (0.07, 0.05, 0.03), rough=0.9)


def ear(B, sg, p):
    """A long leaf-shaped ear standing out sideways, cupped toward the front, tip curling up."""
    H = B.head
    root = B.hp(sg * 0.066, 0.012, 0.004)
    e1 = unit((sg * 1.0, 0.22, 0.30)); e2 = unit(np.cross((0, -1.0, 0), e1)) * sg
    e2 = unit(e2 - e1 * (e2 @ e1))
    nf = unit(np.cross(e1, e2)); nf = nf if nf[1] < 0 else -nf             # the front of the ear
    L = 0.29 * H; Wm = 0.075 * H
    u = np.linspace(0, 1, 30)[:, None]; v = np.linspace(-1, 1, 14)[None, :]
    hw = Wm * (1 - u) ** 1.05 * (0.62 + 0.38 * sstep(0.0, 0.35, u))
    cup = 0.018 * H * (1 - v ** 2) * np.sin(np.pi * np.clip(u * 1.1, 0, 1))
    G = (root + e1 * (u * L)[..., None] + e2 * (v * hw)[..., None] + e2 * (0.05 * L * u ** 2.2)[..., None]
         - nf * (cup - 0.004 * H * u)[..., None])
    G = np.broadcast_to(G, (30, 14, 3)).copy()
    n = K.grid_normals(G); flip = bool((n.reshape(-1, 3) @ nf).mean() < 0)
    p.add(K.sheet(G, 0.0075, flip=flip), M["skin"], bone="head")
    Gi = G[3:25, 3:11] + nf * 0.0016                                          # the red-pink inside
    p.add(K.sheet(Gi, 0.001, flip=flip), M["inner"], bone="head")


def head_bits(B, arm):
    H, hp = B.head, B.hp
    p = Part("Gob_HeadBits")
    for sg in (1, -1):
        ear(B, sg, p)
        a = hp(sg * 0.017, -0.091, -0.077); b = hp(sg * 0.021, -0.104, -0.052)  # lower tusks over the upper lip
        p.add(K.tube(K.smooth_path([a, (a + b) / 2 + np.array([0, -0.004, 0]), b], 8), np.linspace(0.0062, 0.0008, 8) * H, 8), M["tooth"], bone="head")
    for x in (-0.009, -0.003, 0.003, 0.009):                                   # little upper teeth over the lip line
        c = hp(x, -0.1, -0.0675)
        p.add(K.tube(np.array([c + np.array([0, 0.003, 0.003]), c + np.array([0, 0.0005, -0.006 * H])]), np.array([0.0032, 0.0006]) * H, 6), M["tooth"], bone="head")
    rng = np.random.default_rng(4)
    for k in range(16):                                                         # spiky tufts on the crown
        x = rng.uniform(-0.05, 0.05); y = rng.uniform(-0.03, 0.06)
        base = B.S.trace(hp(x, y, 0.0), (x * 2, y * 0.6, 1.0), 0.4)
        d = unit((x * 4 + rng.normal(0, 0.15), 0.35 + y * 4, 1.0))
        Lt = rng.uniform(0.05, 0.11) * H
        pts = [base - d * 0.006, base + d * Lt * 0.5, base + d * Lt + np.array([0, 0.25 * Lt, -0.1 * Lt])]
        p.add(K.tube(K.smooth_path(pts, 8), np.linspace(0.006, 0.0005, 8) * H, 7), M["hair"], bone="head")
    p.object(arm)


def claws(B, arm):
    p = Part("Gob_Claws")
    for S, sg in (("L", 1), ("R", -1)):
        R = B.arm_R(sg)
        for fg, pts in B.FINGERS.items():
            d = unit(pts[3] - pts[2]); d = unit(d + np.array([0, 0, -0.35]))
            tip = pts[3] - unit(pts[3] - pts[2]) * B.FRAD[fg][3] * 0.6
            a = B.arm_pt(tip, sg); b = B.arm_pt(tip + d * 0.028 * B.hands, sg)
            path = K.smooth_path([a, (a + b) / 2 + (R @ np.array([0, 0, -0.004])) * (MIR if sg < 0 else 1), b], 6)
            p.add(K.tube(path, np.linspace(B.FRAD[fg][3] * 0.95, 0.0006, 6), 8, up=R @ np.array([0, 0, 1.0])), M["claw"], bone=f"{fg}.03.{S}")
        m = MIR if sg < 0 else np.ones(3)
        for dx, ln in ((-0.028, 0.035), (0.0, 0.045), (0.028, 0.035)):              # toe claws
            a = (B.TOE + np.array([dx * B.feet, 0.024, 0.01])) * m
            b = (B.TOE + np.array([dx * 1.25 * B.feet, -ln * B.feet + 0.024, -0.018])) * m
            p.add(K.tube(K.smooth_path([a, (a + b) / 2 + np.array([0, 0, 0.008]), b], 6), np.linspace(0.011, 0.0008, 6), 8), M["claw"], bone=f"toe.{'L' if sg > 0 else 'R'}")
    p.object(arm)


def lower(B, arm):
    T, KZ = B.T, B.KNEE[2]
    h = 0.006 if B.fast else 0.0032
    keep = lambda b: part(b) in ("hips", "thigh", "shin")
    V, Q, w = B.wear(0.02, keep, zclip(KZ - 0.13, T + 0.08), lo=(-0.32, -0.28, KZ - 0.2), hi=(0.32, 0.28, T + 0.12), h=h)
    V = V + K.vertex_normals(V, Q) * (0.004 * K.lumps(V * np.array([1, 1, 0.35]), 60, 2, 6))[:, None]   # loose folds
    Part("Gob_Trousers").add((V, Q), M["blue"], weights=w).object(arm, sharp=40)
    trousers = Offset(B.S.only(keep), 0.02, zclip(KZ - 0.13, T + 0.08))
    # shin and foot wraps; the toes stay bare
    p = Part("Gob_Wraps")
    for S, sg in (("L", 1), ("R", -1)):
        k2 = lambda b, S=S: part(b) in ("shin", "foot") and b.endswith(S)
        V, Q, w = B.wear(0.009, k2, zclip(0.0, KZ - 0.09), lo=(-0.3, -0.3, -0.01), hi=(0.3, 0.2, KZ), h=h)
        p.add((V, Q), M["wrap"], weights=w)
        field = Offset(B.S.only(k2), 0.012)
        m = MIR if sg < 0 else np.ones(3)
        for z in np.linspace(0.12, KZ - 0.12, 6):
            cx = B.KNEE[0] + (B.ANK[0] - B.KNEE[0]) * (KZ - z) / (KZ - B.ANK[2])
            P, N = ring(field, np.array([cx, 0.012, z]) * m, 48, far=0.12)
            tilt = np.array([0, 0, 0.012]) * np.sin(np.linspace(0, 2 * np.pi, 48, endpoint=False))[:, None]
            p.add(K.ribbon(P + tilt + N * 0.001, N, 0.016, 0.003, closed=True), M["dark"], bone=f"shin.{S}")
    p.object(arm, sharp=40)
    return trousers


def belt_and_skirt(B, arm, trousers):
    T, KZ = B.T, B.KNEE[2]
    p = Part("Gob_Belt")
    keep = lambda b: part(b) in ("hips", "spine")
    sub = B.S.only(keep)
    field = lambda P: np.minimum(Offset(sub, 0.02)(P), trousers(P) - 0.004)
    P, N = ring(field, np.array([0, 0.012, T + 0.085]), 96, far=0.35)
    addw(p, K.ribbon(P + N * 0.002, N, 0.06, 0.01, closed=True), M["leather"], lambda V: B.weights(V, sub))
    f = int(np.argmin(P[:, 1]))
    Fm = K.frame(P[f] + np.array([0, -0.012, 0]), (0, -1, 0), (1, 0, 0))
    p.add(K.lathe([(0.042, -0.004), (0.046, 0.0), (0.046, 0.007), (0.034, 0.013), (0.032, 0.008), (0.012, 0.01), (0.001, 0.016)], 32, Fm), M["iron"], bone="hips")
    p.add(K.hoop(K.xf([(0, 0, 0.011)], Fm)[0], (0, -1, 0), 0.022, 0.0035, 28, 6), M["brass"], bone="hips")
    for a_i in range(0, 96, 8):                                                # rivets round the belt
        if abs(a_i - f) > 5:
            p.add(K.ball(P[a_i] + N[a_i] * 0.011, 0.0045, 8), M["iron"], bone="hips")
    k = int(np.argmin(np.abs(np.arctan2(P[:, 1], P[:, 0]) - np.radians(-25))))   # pouch on the right front
    c = P[k] * np.array([-1, 1, 1]) + N[k] * np.array([-1, 1, 1]) * 0.03 + np.array([0, 0, -0.05])
    Fp = K.frame(c, N[k] * np.array([-1, 1, 1]), (0, 0, 1))
    p.add(K.superbox((0.07, 0.085, 0.04), Fp, e=0.35, n=14), M["dark"], bone="hips")
    p.add(K.superbox((0.075, 0.05, 0.012), Fp @ K.move((0, 0.024, 0.02)), e=0.3, n=12), M["leather"], bone="hips")
    # tassets: sides and back, ragged hems; the front is open for the loincloth
    G, D, a = B.skirt(T + 0.08, KZ - 0.02, under=trousers, off=0.024, flare=0.06, ripple=0.008, folds=14, loose=0.78)
    rng = np.random.default_rng(7)
    for lo_i, hi_i in ((84, 108), (14, 35), (37, 60)):
        idx = np.arange(lo_i, hi_i) % 96
        Gs = G[idx].copy()
        cut = np.clip(rng.normal(0, 1.0, len(idx)).cumsum() * 0.3 + rng.uniform(-1, 1, len(idx)), -2.5, 2.5)
        nz = Gs.shape[1]
        for i in range(len(idx)):                                              # stretch or shorten each column a little
            s = 1.0 + 0.035 * cut[i]
            Gs[i] = Gs[i, 0] + (Gs[i] - Gs[i, 0]) * s
        V, Fs = K.sheet(Gs, 0.007)
        p.add((V, Fs), M["leather"], weights=B.skirt_weights(V))
        for j in (2, nz - 3):                                                  # stitched seams
            row = Gs[:, j] + D[idx] * 0.0075
            addw(p, K.tube(row, 0.0028, 6, caps=False), M["dark"], B.skirt_weights)
        for i in range(2, len(idx) - 2, 4):
            q = Gs[i, 4] + D[idx[i]] * 0.008
            addw(p, K.ball(q, 0.005, 8), M["iron"], B.skirt_weights)
    G2, D2, a2 = B.skirt(T + 0.07, B.KNEE[2] - 0.2, under=trousers, off=0.03, flare=0.02, ripple=0.004, folds=10, loose=0.75)
    idx = np.arange(64, 81)
    Gs = G2[idx].copy()
    nz = Gs.shape[1]
    hem = 0.06 * np.abs(np.sin(np.linspace(0, 5 * np.pi, len(idx)))) + rng.uniform(0, 0.03, len(idx))
    for i in range(len(idx)):                                                  # a torn hem
        z0 = Gs[i, 0, 2]; zb = Gs[i, -1, 2] + hem[i]
        Gs[i, :, 2] = z0 + (Gs[i, :, 2] - z0) * (z0 - zb) / max(1e-6, z0 - Gs[i, -1, 2])
    V, Fs = K.sheet(Gs, 0.004)
    p.add((V, Fs), M["red"], weights=B.skirt_weights(V))
    p.object(arm, sharp=40)


def upper(B, arm):
    T, J, b, W, UP = B.T, B.J, B.bulk, B.W, B.UP
    h = 0.006 if B.fast else 0.0032
    p = Part("Gob_Harness")
    keep = lambda bn: bn in ("spine", "chest", "shoulder.L", "shoulder.R")
    sub = B.S.only(keep)
    field = Offset(sub, 0.01)
    zt, zb = T + 0.6, T + 0.05
    c = np.array([-0.01, 0.012, (zt + zb) / 2])
    e1 = unit((0.25, 0.0, zt - zb)); e2 = np.array([0.0, 1.0, 0.0])
    th = np.linspace(0, 2 * np.pi, 120, endpoint=False)
    Dd = np.cos(th)[:, None] * e1 + np.sin(th)[:, None] * e2
    P = K.trace(field, np.tile(c, (120, 1)), Dd, far=0.6); N = K.grad(field, P)
    addw(p, K.ribbon(P + N * 0.002, N, 0.05, 0.008, closed=True), M["leather"], lambda V: B.weights(V, sub))
    k = int(np.argmin(np.abs(P[:, 2] - (T + 0.4)) + 10 * (P[:, 1] > 0)))       # a buckle on the chest
    Fb = K.frame(P[k] + N[k] * 0.009, N[k], e1)
    p.add(K.superbox((0.052, 0.045, 0.008), Fb, e=0.25, n=12), M["iron"], bone="chest")
    p.add(K.superbox((0.03, 0.026, 0.01), Fb, e=0.25, n=12), M["leather"], bone="chest")
    p.object(arm, sharp=40)
    # pauldrons: an iron cap and two leather lames each side
    p = Part("Gob_Pauldrons")
    ax = unit((0.55, 0.0, 0.84)); Fm = K.frame(J, ax, (1, 0, 0))
    for k, (rad, th0, th1) in enumerate(((0.1, 4, 48), (0.108, 38, 68), (0.116, 58, 84))):
        t_, az = np.meshgrid(np.radians(np.linspace(th0, th1, 10)), np.linspace(0, 2 * np.pi, 40, endpoint=False), indexing="ij")
        rr = rad * b ** 0.5
        G = np.stack([rr * np.sin(t_) * np.cos(az), rr * np.sin(t_) * np.sin(az), rr * np.cos(t_)], -1)
        V, Fs = K.sheet(np.transpose(G, (1, 0, 2)), 0.006, closed_u=True, flip=True)
        bone = "shoulder.L" if k < 2 else "upper_arm.L"
        mat = M["iron"] if k == 0 else M["leather"]
        for sg in (1, -1):
            mm = MIR if sg < 0 else np.ones(3)
            VV = K.xf(V, Fm) * mm
            p.add((VV, [f[:, ::-1] for f in Fs] if sg < 0 else Fs), mat, bone=bone if sg > 0 else bone.replace(".L", ".R"))
            rim = K.xf(G[-1], Fm) * mm
            p.add(K.tube(np.concatenate([rim, rim[:1]]), 0.005, 8, caps=False), M["dark"], bone=bone if sg > 0 else bone.replace(".L", ".R"))
        if k == 0:
            for sg in (1, -1):
                mm = MIR if sg < 0 else np.ones(3)
                for t0 in (-40, 0, 40):                                        # rivets on the cap
                    q = K.xf([(rr * 1.02 * math.sin(math.radians(28)) * math.cos(math.radians(t0 + 90)), rr * 1.02 * math.sin(math.radians(28)) * math.sin(math.radians(t0 + 90)), rr * 1.02 * math.cos(math.radians(28)))], Fm)[0] * mm
                    p.add(K.ball(q, 0.007, 8), M["brass"], bone="shoulder.L" if sg > 0 else "shoulder.R")
    p.object(arm, sharp=40)
    # wrapped leather bracers
    p = Part("Gob_Bracers")
    for S, sg in (("L", 1), ("R", -1)):
        axf = B.arm_x(sg)
        clips = [lambda P, axf=axf: (UP + 0.06) - axf(P), lambda P, axf=axf: axf(P) - (W - 0.004)]
        s2 = B.S.only(lambda bn, S=S: bn == f"forearm.{S}")
        e0, e1_ = B.arm_pt((UP, 0, 0), sg), B.arm_pt((W + 0.02, 0, 0), sg)
        V, Q = Offset(s2, 0.012, clips).mesh(np.minimum(e0, e1_) - 0.09, np.maximum(e0, e1_) + 0.09, h, band=8)
        p.add((V, Q), M["leather"], bone=f"forearm.{S}")
        axis = B.arm_pt((1, 0, 0), sg) - B.arm_pt((0, 0, 0), sg)
        for x in np.linspace(UP + 0.07, W - 0.015, 4):
            rr = 0.04 * b + (0.027 * math.sqrt(b) - 0.04 * b) * (x - UP) / (W - UP) + 0.017
            p.add(K.hoop(B.arm_pt((x, 0, 0.002), sg), axis, rr, 0.0045, 28, 6, squash=0.6), M["dark"], bone=f"forearm.{S}")
    p.object(arm, sharp=40)


VARIANTS = {"warrior": dict(height=1.0, bulk=0.95), "minion": dict(height=0.94, bulk=0.85), "boss": dict(height=1.08, bulk=1.1)}


def build(fast, variant="warrior"):
    V_ = VARIANTS[variant]
    B = Body("Gob", fast=fast, height=V_["height"], head=1.68, legs=0.8, arms=1.1, hands=1.3, feet=1.3, shoulders=0.9, hips=0.92,
             waist=0.82, neck=0.8, bulk=V_["bulk"], jaw=1.12, chin=0.85, brow=1.5, nose=1.65, snub=0.0, lips=0.8, mouth=1.4,
             cheek=1.35, ears="round", ear=0.5, eyes=1.32, lid=17.0, lid_low=20.0)
    hp, H = B.hp, B.head
    B.S.add(sphere(hp(0, -0.126, -0.04), 0.024 * H), 0.012, "head", 0.1)                       # bulb of the nose
    for sg in (1, -1):
        B.S.add(ellipsoid(hp(sg * 0.03, -0.072, 0.028), np.array((0.03, 0.02, 0.014)) * H), 0.02, "head", 0.1)   # heavy brow ridges
        B.S.add(ellipsoid(hp(sg * 0.045, -0.06, -0.058), np.array((0.022, 0.02, 0.016)) * H), 0.02, "head", 0.1)  # grinning cheeks
    materials()
    arm = K.armature("Gob_Rig", B.bones())
    B.build(arm, M["skin"], M["eye"])
    head_bits(B, arm); claws(B, arm)
    trousers = lower(B, arm)
    belt_and_skirt(B, arm, trousers)
    if variant != "minion":                                       # a minion goes without the harness, pauldrons and bracers
        upper(B, arm)
    if variant == "boss":                                         # a boss adds an iron breastplate and a cloak
        import outfit as O
        O.breastplate(B, arm, M["iron"], "Gob_Breastplate", off=0.04)
        O.cloak(B, arm, M["red"], "Gob_Cloak", z1=B.KNEE[2])
    return arm
