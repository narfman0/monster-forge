"""Wings and heads to graft onto a Quad beast (tools/build/quadruped.py): griffons, hippogriffs, pegasi, manticores, chimeras,
sphinxes. Wing bones use the dragon kit's names (wing_l/r_01 humerus, _02 forearm, _03 hand, _04/_05 the leading finger)
so the anim stage beats them with the dragon fly mocap.

    W = wing_points(Q, span=2.4, fold=0.5)       # before Q.bones()
    bones = Q.bones() + wing_bones(W)
    ... Q.build(...)
    feather_wings(Q, arm, W, feather_mat)  or  bat_wings(Q, arm, W, bone_mat, membrane_mat)
    eagle_head(Q) / human_head(Q, ...)          # with Quad(head_style="none"), before Q.build
"""
import math
import numpy as np
import kit as K
from kit import A, Part, sphere, ellipsoid, cone, torus, unit, sstep
from quadruped import MIR


def wing_points(Q, span=2.4, fold=0.5):
    """span: one wing's reach x shoulder height; fold 0 spread .. 1 folded along the back."""
    u, s_ = Q.u, span * Q.height
    f = fold
    root = np.array([0.08 * u, Q.Ys + 0.1 * u, Q.height - 0.02 * u])
    elbow = root + np.array([0.42 * (1 - 0.45 * f), 0.15 + 0.2 * f, 0.3 + 0.15 * f]) * s_ * 0.5
    wrist = elbow + np.array([0.3 * (1 - 0.55 * f), 0.55 * f + 0.1, 0.18 - 0.05 * f]) * s_ * 0.5
    hand = wrist + np.array([0.08 * (1 - 0.6 * f), 0.05 + 0.1 * f, 0.05]) * s_ * 0.5
    tip = hand + unit(np.array([0.9 * (1 - 0.75 * f), 0.35 + 1.0 * f, -0.1 - 0.15 * f])) * s_ * 0.5 * 0.9
    return {"root": root, "elbow": elbow, "wrist": wrist, "hand": hand, "tip": tip, "span": s_, "fold": f}


def wing_bones(W):
    B = []
    for sg, side in ((1, "l"), (-1, "r")):
        m = MIR if sg < 0 else np.ones(3)
        mid = W["hand"] + (W["tip"] - W["hand"]) * 0.5
        par = "chest"
        for k, (a, b) in enumerate(((W["root"], W["elbow"]), (W["elbow"], W["wrist"]), (W["wrist"], W["hand"]), (W["hand"], mid), (mid, W["tip"]))):
            nm = f"wing_{side}_{k + 1:02d}"
            B.append((nm, par, tuple(a * m), tuple(b * m), (0, 0, 1), True)); par = nm
    return B


def _arm_bones(Q, W, p, mat, sg, side, r0):
    m = MIR if sg < 0 else np.ones(3)
    seq = [(W["root"], W["elbow"], f"wing_{side}_01", 1.0, 0.75), (W["elbow"], W["wrist"], f"wing_{side}_02", 0.75, 0.55),
           (W["wrist"], W["hand"], f"wing_{side}_03", 0.55, 0.45)]
    for a, b, bn, ra, rb in seq:
        path = K.smooth_path([a * m, (a + b) / 2 * m + np.array([0, 0, 0.01 * W["span"]]), b * m], 10)
        p.add(K.tube(path, np.linspace(ra, rb, 10) * r0, 12), mat, bone=bn, attrs=_fur_attrs(10 * 12 + 2))


def _fur_attrs(n, tone=0.5):
    return {"tone": np.full(n, tone), "groove": np.full(n, 0.4), "bare": np.zeros(n), "accent": np.zeros(n)}


def feather_wings(Q, arm, W, mat, arm_mat=None, seed=3):
    """Flight feathers (bird.feather blades) in rows along the wing: primaries off the hand, secondaries along the forearm,
    tertials, and two rows of coverts. arm_mat: the skin/fur material the wing arm is covered in (default `mat`)."""
    from bird import feather
    rng = np.random.default_rng(seed)
    s_ = W["span"]
    p = Part(f"{Q.prefix}_Wings")
    for sg, side in ((1, "l"), (-1, "r")):
        m = MIR if sg < 0 else np.ones(3)
        root, el, wr, hd, tip = (W[k] * m for k in ("root", "elbow", "wrist", "hand", "tip"))
        _arm_bones(Q, W, p, arm_mat or mat, sg, side, 0.022 * s_)
        back = unit(np.array([0, 1.0, -0.35 - 0.6 * W["fold"]]))
        hand = tip - hd
        rows = []
        for i in range(11):                                          # primaries
            t = i / 10.0
            rt = hd + hand * (0.75 - 0.7 * t)
            d = unit(unit(hand) * (1.0 - 0.85 * t) + back * (0.1 + 0.9 * t))
            rows.append((rt, d, (0.62 - 0.22 * t) * s_ * 0.5, 0.06 * s_ * 0.5, f"wing_{side}_04" if t < 0.5 else f"wing_{side}_03", 0.03))
        for i in range(14):                                          # secondaries
            t = i / 13.0
            rt = wr + (el - wr) * t
            rows.append((rt, unit(back + unit(hand) * (0.2 - 0.35 * t)), (0.42 - 0.08 * t) * s_ * 0.5, 0.065 * s_ * 0.5, f"wing_{side}_02", 0.04))
        for i in range(7):                                           # tertials
            t = i / 6.0
            rt = el + (root - el) * t * 0.8
            rows.append((rt, unit(back - unit(hand) * 0.25), (0.34 - 0.1 * t) * s_ * 0.5, 0.06 * s_ * 0.5, f"wing_{side}_01", 0.05))
        for row, (L, zoff) in enumerate(((0.2, 0.015), (0.11, 0.03))):    # coverts
            for i in range(20):
                t = i / 19.0
                rt = (hd + hand * 0.3) + (root - hd - hand * 0.3) * t
                bn = f"wing_{side}_03" if t < 0.15 else f"wing_{side}_02" if t < 0.6 else f"wing_{side}_01"
                rows.append((rt + np.array([0, -0.01, zoff]) * s_ * 0.5, unit(back + unit(hand) * 0.2), L * s_ * 0.5, 0.045 * s_ * 0.5, bn, 0.15 + 0.1 * row))
        for rt, d, L, w, bn, curl in rows:
            d = unit(d + rng.normal(0, 0.02, 3))
            sd = unit(np.cross((0, 0, 1.0), d)) * (1 if d[1] > 0 else -1)
            V, Fs, al, ac = feather(rt, d, sd, L * rng.uniform(0.95, 1.05), w, curl=curl)
            # feather() already winds outward on both sides (its up is forced to +z); reversing for sg<0 turned every -x feather inside out
            p.add((V, Fs), mat, bone=bn, attrs={"along": al, "across": ac})
    return p.object(arm)


def bat_wings(Q, arm, W, bone_mat, membrane, fingers=4, three=False, finger_len=None):
    """Bony arm, fingers fanning from the hand, a membrane panel between each pair and back to the flank."""
    s_ = W["span"]
    p = Part(f"{Q.prefix}_Wings")
    for sg, side in ((1, "l"), (-1, "r")):
        m = MIR if sg < 0 else np.ones(3)
        root, el, wr, hd, tip = (W[k] * m for k in ("root", "elbow", "wrist", "hand", "tip"))
        _arm_bones(Q, W, p, bone_mat, sg, side, 0.02 * s_)
        lead = unit(tip - hd)
        back = unit(np.array([0, 1.0, -0.6]))
        tips = []
        for j in range(fingers):
            t = j / max(1, fingers - 1)
            d = unit(lead * (1 - t) + back * t * 1.3 + np.array([0, 0, -0.2 * t]))
            tips.append(hd + d * (finger_len or np.linalg.norm(tip - hd)) * (1.0 - 0.3 * t))
        for j, ft in enumerate(tips):
            path = K.smooth_path([hd, (hd + ft) / 2 + np.array([0, 0, 0.01 * s_]), ft], 12)
            p.add(K.tube(path, np.linspace(0.016, 0.004, 12) * s_, 8), bone_mat, bone=f"wing_{side}_05" if j == 0 and not three else f"wing_{side}_03",
                  attrs=_fur_attrs(12 * 8 + 2, 0.7))
        flank = np.array([sg * 0.11 * Q.u, Q.Yh - 0.05 * Q.u, Q.height - 0.12 * Q.u])
        rays = [root + (el - root) * 0.3, el, wr] + tips + [flank]
        # panels: between neighbouring rays, all fanning from the hand except the arm-to-flank skin
        for a_, b_ in zip(rays[2:-1], rays[3:]):
            nu, nv = 10, 8
            G = np.zeros((nu, nv, 3))
            for i, t in enumerate(np.linspace(0, 1, nu)):
                for j, v in enumerate(np.linspace(0, 1, nv)):
                    q = hd + (a_ - hd) * t * (1 - v) + (b_ - hd) * t * v
                    G[i, j] = q - (q - hd) * 0.2 * math.sin(math.pi * v) * t ** 2 - np.array([0, 0, 0.02 * s_]) * math.sin(math.pi * v) * t
            V, Fs = K.sheet(G, 0.004 * s_, flip=sg < 0)
            n = len(V)
            bn = f"wing_{side}_03"
            p.add((V, Fs), membrane, bone=bn, attrs={"along": np.full(n, 0.5)})
        # the skin from the body side out along the arm to the last finger
        nu, nv = 12, 8
        G = np.zeros((nu, nv, 3))
        arm_path = K.smooth_path([root, el, wr, hd], nu)
        for i, t in enumerate(np.linspace(0, 1, nu)):
            edge = flank + (tips[-1] - flank) * t
            for j, v in enumerate(np.linspace(0, 1, nv)):
                G[i, j] = arm_path[i] + (edge - arm_path[i]) * v - np.array([0, 0, 0.02 * s_]) * math.sin(math.pi * v)
        V, Fs = K.sheet(G, 0.004 * s_, flip=sg < 0)
        nwt = len(V)
        p.add((V, Fs), membrane, weights={f"wing_{side}_01": np.full(nwt, 0.5), f"wing_{side}_02": np.full(nwt, 0.3), "chest": np.full(nwt, 0.2)},
              attrs={"along": np.full(nwt, 0.5)})
    return p.object(arm, sharp=50)


def eagle_head(Q, size=1.0):
    """An eagle's head on a Quad made with head_style="none": round skull, flat brow ridge over side-set eyes, a hooked beak
    (returned path; build it with beak_part after Q.build)."""
    s, hp, H = Q.S, Q.hp, Q.HS * size
    Rh = np.stack([np.array([1.0, 0, 0]), Q.HF, Q.HU], 1)
    s.add(ellipsoid(hp(0.7, 0, 0.1), np.array((0.72, 1.0, 0.8)) * H, Rh), 0.2 * H, "head", 0.5 * H)
    s.add(ellipsoid(hp(0.3, 0, -0.25), np.array((0.65, 0.8, 0.7)) * H, Rh), 0.25 * H, "head", 0.5 * H)
    Q.EYES = []
    for sg in (1, -1):
        s.add(ellipsoid(hp(1.15, sg * 0.42, 0.42), np.array((0.22, 0.45, 0.12)) * H, Rh), 0.12 * H, "head", 0.3 * H)      # brow shelf
        look = unit(np.array([sg * 0.85, 0, 0]) + Q.HF * 0.55)
        er = 0.2 * H
        c = s.trace(hp(1.0, sg * 0.3, 0.18), look, 1.5 * H) - look * er * 0.55
        s.cut(sphere(c, er * 1.05), 0.03 * H)
        Q.EYES.append((c, look, er))
        Q.bare_regions.append((lambda P, c=c, er=er: 1.0 - (np.linalg.norm(P - A(c), axis=1) - er * 1.2) / (er * 0.4), 1.0))
    s.add(ellipsoid(hp(1.3, 0, 0.0), np.array((0.4, 0.5, 0.45)) * H, Rh), 0.15 * H, "head", 0.4 * H)          # the cere, where the beak roots
    beak = [hp(0.95, 0, 0.1), hp(1.85, 0, 0.12), hp(2.2, 0, -0.08), hp(2.28, 0, -0.45), hp(2.12, 0, -0.62)]
    Q.NOSE = beak[2]
    return beak


def beak_part(Q, arm, beak, mat, size=1.0):
    H = Q.HS * size
    p = K.Part(f"{Q.prefix}_Beak")
    path = K.smooth_path(beak, 20)
    rr = np.array([0.36, 0.34, 0.28, 0.2, 0.12, 0.05, 0.015]) * H
    p.add(K.tube(path, np.interp(np.linspace(0, 1, 20), np.linspace(0, 1, len(rr)), rr), 14, up=Q.HU, squash=0.7), mat, bone="head")
    p.add(K.tube(K.smooth_path([beak[0] - Q.HU * 0.3 * H, beak[1] - Q.HU * 0.35 * H, beak[2] - Q.HU * 0.32 * H], 10),
                 np.linspace(0.22, 0.05, 10) * H, 12, up=Q.HU, squash=0.6), mat, bone="head")        # lower mandible
    return p.object(arm, sharp=60)


def human_head(Q, size=1.0, beard=0.0, crown=0.0):
    """A human face on a beast's neck (sphinx, manticore, lamia): skull, brow, nose, lips, jaw, deep-set eyes.
    The fur system treats it as bare (Q.bare_regions); hair / mane comes from the beast's ruff."""
    s, hp, H = Q.S, Q.hp, Q.HS * size
    Rh = np.stack([np.array([1.0, 0, 0]), Q.HF, Q.HU], 1)
    e = lambda f, x, up, r, k=0.12: s.add(ellipsoid(hp(f, x, up), np.array(r) * H, Rh), k * H, "head", 0.5 * H)
    e(0.6, 0, 0.25, (0.75, 0.85, 0.85), 0.2)                     # cranium
    e(1.05, 0, -0.15, (0.6, 0.55, 0.7), 0.2)                      # the face
    e(1.05, 0, -0.62, (0.5, 0.5, 0.3), 0.15)                      # jaw
    e(1.35, 0, -0.75, (0.22, 0.2, 0.2), 0.1)                      # chin
    s.add(cone(hp(1.55, 0, 0.15), hp(1.75, 0, -0.25), 0.1 * H, 0.16 * H), 0.06 * H, "head", 0.3 * H)       # nose
    e(1.5, 0, -0.45, (0.3, 0.1, 0.07), 0.05)                      # lips
    Q.EYES = []
    for sg in (1, -1):
        s.add(cone(hp(1.5, sg * 0.05, 0.38), hp(1.4, sg * 0.5, 0.38), 0.09 * H, 0.08 * H), 0.08 * H, "head", 0.3 * H)   # brow
        e(1.3, sg * 0.42, -0.1, (0.18, 0.2, 0.15), 0.12)                                                            # cheekbone
        look = unit(Q.HF + np.array([sg * 0.08, 0, 0]))
        er = 0.095 * H
        c = hp(1.38, sg * 0.26, 0.18)
        s.cut(sphere(c + Q.HF * er * 0.5, er * 1.2), 0.03 * H)
        s.add(torus(c + Q.HF * er * 0.75, Q.HF, er * 1.0, er * 0.22), 0.02 * H, "head", 0.3 * H)              # lids
        Q.EYES.append((c, look, er))
    fc, HFv = A(hp(1.0, 0, -0.15)), A(Q.HF)
    face = lambda P: np.minimum(1.0 - (np.linalg.norm(P - fc, axis=1) - 0.8 * H) / (0.15 * H), ((P - fc) @ HFv) / (0.12 * H) - 0.6)
    Q.bare_regions.append((face, 1.0))
    Q.NOSE = hp(1.75, 0, -0.25)
    return face
