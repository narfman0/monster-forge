"""A human torso, arms and head to graft onto a non-human body (centaur, lamia, drider): shapes added to the body's
Shape and bones parented to one of its bones, in metres.

    bones = add_torso(S, base, scale, parent="chest", female=False)    # base: the waist point on the creature's body
    # ... build the body as usual (with the torso's region marked bare if it is furred), then:
    torso_eyes(arm, info, eye_mat)

The torso faces -Y. scale 1.0 is a man-sized torso (waist to crown about 0.85 m). Bone names follow the humanoid kit
(torso_01, torso_02, neck, head, shoulder/upper_arm/forearm/hand .L/.R) so the anim stage finds the arms and the head.
"""
import numpy as np
import kit as K
from kit import A, Part, sphere, ellipsoid, cone, chain, unit


def add_torso(S, base, scale=1.0, parent="chest", female=False, bulk=1.0):
    s, b = scale, A(base)
    P = lambda x, y, z: b + np.array([x, y, z]) * s
    add = lambda f, k, bone, r: S.add(f, k * s, bone, r * s)
    add(ellipsoid(P(0, 0.01, 0.0), np.array((0.17, 0.13, 0.12)) * s * bulk), 0.08, "torso_01", 0.15)                # hips into the body
    add(cone(P(0, 0.01, 0.04), P(0, 0.0, 0.3), 0.14 * s * bulk, 0.17 * s * bulk), 0.1, "torso_01", 0.15)          # waist up to the ribs
    add(ellipsoid(P(0, 0.0, 0.32), np.array((0.19, 0.12, 0.16)) * s * bulk), 0.1, "torso_02", 0.15)                 # ribcage
    add(ellipsoid(P(0, -0.035, 0.37), np.array((0.17, 0.08, 0.1)) * s * bulk), 0.06, "torso_02", 0.12)              # chest
    if female:
        for sg in (1, -1):
            add(sphere(P(sg * 0.07, -0.1, 0.33), 0.065 * s), 0.03, "torso_02", 0.08)
    add(cone(P(0, 0.01, 0.48), P(0, 0.0, 0.6), 0.055 * s, 0.05 * s), 0.03, "neck", 0.06)
    hc = P(0, -0.01, 0.7)
    add(ellipsoid(hc, (0.08 * s, 0.095 * s, 0.105 * s)), 0.02, "head", 0.1)                                   # skull
    add(ellipsoid(hc + np.array([0, -0.035, -0.04]) * s, (0.065 * s, 0.065 * s, 0.08 * s)), 0.03, "head", 0.1)   # face
    add(ellipsoid(hc + np.array([0, -0.03, -0.085]) * s, (0.05 * s, 0.055 * s, 0.035 * s)), 0.02, "head", 0.1)  # jaw
    add(cone(hc + np.array([0, -0.085, 0.0]) * s, hc + np.array([0, -0.108, -0.035]) * s, 0.012 * s, 0.017 * s), 0.008, "head", 0.05)
    eyes = []
    for sg in (1, -1):
        add(cone(hc + np.array([sg * 0.012, -0.085, 0.022]) * s, hc + np.array([sg * 0.05, -0.07, 0.022]) * s, 0.009 * s, 0.009 * s), 0.014, "head", 0.05)
        ec = hc + np.array([sg * 0.031, -0.068, 0.004]) * s
        S.cut(sphere(ec, 0.0135 * s), 0.003 * s)
        eyes.append((ec, unit(np.array([sg * 0.07, -1.0, 0.0])), 0.0122 * s))
    B = [("torso_01", parent, tuple(P(0, 0.01, -0.02)), tuple(P(0, 0.01, 0.2)), (0, -1, 0), True),
         ("torso_02", "torso_01", tuple(P(0, 0.01, 0.2)), tuple(P(0, 0.01, 0.48)), (0, -1, 0), True),
         ("neck", "torso_02", tuple(P(0, 0.01, 0.48)), tuple(P(0, 0.0, 0.6)), (0, -1, 0), True),
         ("head", "neck", tuple(P(0, 0.0, 0.6)), tuple(P(0, 0.0, 0.82)), (0, -1, 0), True)]
    for sg, side in ((1, "L"), (-1, "R")):
        sh0, sh = P(sg * 0.05, 0.01, 0.45), P(sg * 0.19, 0.01, 0.44)
        el, wr, hd = P(sg * 0.33, 0.03, 0.24), P(sg * 0.4, -0.06, 0.04), P(sg * 0.42, -0.1, -0.05)
        add(sphere(sh, 0.055 * s), 0.04, f"upper_arm.{side}", 0.06)
        add(cone(sh, el, 0.045 * s * bulk, 0.035 * s), 0.025, f"upper_arm.{side}", 0.05)
        add(cone(el, wr, 0.035 * s, 0.026 * s), 0.02, f"forearm.{side}", 0.04)
        add(ellipsoid((wr + hd) / 2, (0.022 * s, 0.04 * s, 0.05 * s)), 0.015, f"hand.{side}", 0.03)
        for k in range(4):
            f0 = hd + np.array([sg * (0.012 * (k - 1.5)) * 0.8, -0.01, -0.02]) * s
            add(cone(f0, f0 + np.array([sg * 0.005, -0.02, -0.06]) * s, 0.008 * s, 0.006 * s), 0.004, f"hand.{side}", 0.02)
        B += [(f"shoulder.{side}", "torso_02", tuple(sh0), tuple(sh), (0, 0, 1), True),
              (f"upper_arm.{side}", f"shoulder.{side}", tuple(sh), tuple(el), (0, -1, 0), True),
              (f"forearm.{side}", f"upper_arm.{side}", tuple(el), tuple(wr), (0, -1, 0), True),
              (f"hand.{side}", f"forearm.{side}", tuple(wr), tuple(hd), (0, -1, 0), True)]
    info = {"head": hc, "eyes": eyes, "base": b, "scale": s, "top": P(0, 0, 0.82)}
    return B, info


def torso_region(info):
    """0..1 how much a point is on the torso (above the waist): mark it bare skin on a furred body."""
    b, s = info["base"], info["scale"]
    def f(P):
        up = np.clip((P[:, 2] - (b[2] - 0.02 * s)) / (0.05 * s), 0, 1)
        near = np.clip((0.3 * s - np.linalg.norm(P[:, :2] - b[:2], axis=1)) / (0.08 * s), 0, 1)
        return up * near
    return f


def torso_eyes(arm, info, eye_mat, name):
    p = Part(name)
    for c, look, er in info["eyes"]:
        tt = np.linspace(0, np.pi, 18)[1:-1]
        EV, EF = K.lathe(np.stack([np.sin(tt) * er, np.cos(tt) * er], 1)[::-1], 22)
        EV[-2] = (0, 0, -er); EV[-1] = (0, 0, er)
        p.add((K.xf(EV, K.frame(c, look, (0, 0, 1))), EF), eye_mat, bone="head", attrs={"eye": np.arccos(np.clip(EV[:, 2] / er, -1, 1))})
    return p.object(arm)


def hair(arm, info, mat, name, length=1.0, seed=5):
    """Long locks falling from the crown down the back."""
    rng = np.random.default_rng(seed)
    hc, s = info["head"], info["scale"]
    p = Part(name)
    for k in range(40):
        a = rng.uniform(-1.8, 1.8)
        root = hc + np.array([np.sin(a) * 0.075, np.cos(a) * 0.07 + 0.02, 0.07]) * s
        tip = root + np.array([np.sin(a) * 0.04, 0.06, -0.32 * length]) * s + rng.normal(0, 0.01, 3) * s
        mid = (root + tip) / 2 + np.array([np.sin(a) * 0.04, 0.04, 0.03]) * s
        p.add(K.tube(K.smooth_path([root, mid, tip], 10), np.linspace(0.012, 0.004, 10) * s, 6), mat, bone="head")
    return p.object(arm)
