"""Owlbear (SRD 5.2.1, large monstrosity), built in Blender.

Look: a bear's massive, round-shouldered body on thick plantigrade legs, about 1.5 m at the shoulder, with the head
of a great horned owl sunk into a feathered ruff. Feathers cover the head, neck, chest and shoulders (ochre and
tawny, barred darker) and blend into shaggy dark-brown fur over the back, haunches and legs. A tawny facial disc
rimmed in black, white brows over huge yellow eyes, a hooked dark-grey beak, two dark ear tufts, a short fan of
barred tail feathers, long dark claws.
"""
import math
import numpy as np
import kit as K
from kit import sstep, ellipsoid, sphere, cone, chain, torus, unit, A
from quadruped import Quad

LOOK = __doc__


def build(fast):
    Q = Quad("Owb", fast=fast, height=1.5, length=0.95, bulk=1.75, chest=1.2, waist=0.95, hips=1.1, belly=0.4,
             neck=0.18, neck_up=42.0, neck_r=1.55, head=1.8, head_down=4.0, head_style="none",
             legs="plantigrade", leg_r=1.65, paws=1.4, stance=1.15,
             tail=0.36, tail_r=1.2, tail_droop=30.0, tail_lift=10.0, tail_bones=3,
             fur=0.034, fur_cell=0.04, fur_stretch=2.6, ruff=1.5, tail_fur=1.3, leg_fur=0.85, face_fur=0.7)
    s, hp, H, u = Q.S, Q.hp, Q.HS, Q.u
    Rh = np.stack([np.array([1.0, 0, 0]), Q.HF, Q.HU], 1)
    # ------------------------------------------------------------ the owl head
    C = hp(0.75, 0, 0.15)
    s.add(ellipsoid(C, np.array((1.0, 0.9, 0.95)) * H, Rh), 0.2 * H, "head", 0.5 * H)                       # round skull
    s.add(ellipsoid(hp(0.4, 0, -0.45), np.array((0.95, 0.8, 0.7)) * H, Rh), 0.3 * H, "head", 0.5 * H)       # jowl ruff
    for sg in (1, -1):                                                                                     # facial discs
        dc = hp(1.55, sg * 0.42, 0.12)
        s.cut(sphere(dc + Q.HF * 0.55 * H, 0.62 * H), 0.12 * H)
    s.add(cone(hp(1.45, 0, 0.35), hp(1.62, 0, -0.1), 0.2 * H, 0.16 * H), 0.12 * H, "head", 0.5 * H)       # the ridge between the discs
    Q.EYES = []
    for sg in (1, -1):
        look = unit(Q.HF + np.array([sg * 0.22, 0, 0]) + Q.HU * 0.04)
        er = 0.3 * H
        surf = s.trace(hp(1.0, sg * 0.42, 0.18), look, 1.5 * H)
        c = surf - look * er * 0.62
        s.cut(sphere(c, er * 1.05), 0.03 * H)
        s.add(torus(c + look * er * 0.55, look, er * 0.95, er * 0.14), 0.03 * H, "head", 0.5 * H)          # lids
        Q.EYES.append((c, look, er))
        Q.bare_regions.append((lambda P, c=c, er=er: 1.0 - (np.linalg.norm(P - A(c), axis=1) - er * 1.15) / (er * 0.35), 1.0))
    beak = [hp(1.55, 0, 0.05), hp(1.95, 0, -0.12), hp(2.12, 0, -0.42), hp(2.02, 0, -0.68)]
    Q.BEAK = beak
    Q.bare_regions.append((lambda P: 1.0 - (np.linalg.norm(P - A(beak[1]), axis=1) - 0.25 * H) / (0.12 * H), 1.0))
    Q.NOSE = beak[2]
    tufts = []
    for sg in (1, -1):                                                                                     # ear tufts
        base = s.trace(hp(0.7, sg * 0.45, 0.4), unit(Q.HU + np.array([sg * 0.7, 0, 0])), 2.0 * H)
        d = unit(Q.HU * 1.0 + np.array([sg * 0.55, 0, 0]) - Q.HF * 0.25)
        nf = -unit(Q.HF - (Q.HF @ d) * d)
        s.add(Q._flat_cone(base - d * 0.1 * H, base + d * 0.75 * H, 0.32 * H, 0.04 * H, -nf, 0.35), 0.08 * H, "head", 0.5 * H)
        tufts.append(base + d * 0.4 * H)
    # bear muscle: a shoulder hump and heavy forearms
    s.add(ellipsoid((0, Q.Ys + 0.05 * u, Q.height - 0.03 * u), (0.16 * u, 0.2 * u, 0.12 * u)), 0.08 * u, "chest", 0.15 * u)
    for sg in (1, -1):
        m = np.array([sg, 1.0, 1.0])
        e, w_ = Q.F["elbow"] * m, Q.F["wrist"] * m
        s.add(ellipsoid(e + (w_ - e) * 0.35, (0.06 * u, 0.065 * u, 0.13 * u)), 0.05 * u, f"front_{'l' if sg > 0 else 'r'}_lower", 0.06 * u)

    def feathers(P):
        y, z = P[:, 1], P[:, 2]
        front = sstep(Q.Ys + 0.18 * u, Q.Ys - 0.02 * u, y) * sstep(Q.height * 0.35, Q.height * 0.5, z)
        head = sstep(1.9 * H, 1.2 * H, np.linalg.norm(P - A(C), axis=1))
        tail = sstep(0.18 * u, 0.08 * u, np.min([np.linalg.norm(P - A(t), axis=1) for t in Q.TAIL[1:]], axis=0))
        return np.clip(np.maximum.reduce([front, head * 1.0, tail]), 0, 1)

    def tone(V, N):
        fw = feathers(V)
        rel = V - A(C)
        bars = 0.5 + 0.5 * np.sin(V[:, 2] / u * 60.0 + 3 * np.sin(V[:, 0] / u * 14.0))
        dark_bars = sstep(0.7, 0.95, bars) * fw * 0.55
        rim = np.zeros(len(V))
        brow = np.zeros(len(V))
        for sg in (1, -1):
            dcen = np.linalg.norm(V - A(hp(1.45, sg * 0.42, 0.12)), axis=1) / H
            rim = np.maximum(rim, sstep(0.55, 0.68, dcen) * sstep(0.85, 0.72, dcen) * sstep(-0.2, 0.2, (rel @ A(Q.HF)) / H))
            brow = np.maximum(brow, sstep(0.18, 0.08, np.linalg.norm(V - A(hp(1.55, sg * 0.3, 0.42)), axis=1) / u))
        throat = sstep(0.2, 0.08, np.linalg.norm(V - A(hp(1.6, 0, -0.55)), axis=1) / u)
        back = sstep(0.3, 0.9, N[:, 2]) * (1 - fw)
        tuft = np.zeros(len(V))
        for t in tufts:
            tuft = np.maximum(tuft, sstep(0.55 * H, 0.25 * H, np.linalg.norm(V - A(t), axis=1)))
        t_ = 0.55 + 0.3 * back + dark_bars + 0.45 * rim + 0.45 * tuft - 0.6 * np.clip(brow + throat, 0, 1)
        return np.clip(t_, 0, 1)

    def accent(V, N):                                                          # ochre feathers on the face and chest
        fw = feathers(V)
        disc = np.zeros(len(V))
        for sg in (1, -1):
            disc = np.maximum(disc, sstep(0.7, 0.4, np.linalg.norm(V - A(hp(1.5, sg * 0.42, 0.12)), axis=1) / H))
        return np.clip(0.8 * fw * sstep(Q.height * 0.4, Q.height * 0.7, V[:, 2]) + 0.6 * disc, 0, 1)

    skin = K.fur_mat("Owb_Fur", base=(0.085, 0.055, 0.03), dark=(0.02, 0.015, 0.012), pale=(0.62, 0.56, 0.45),
                     accent=(0.42, 0.26, 0.07), bare=(0.06, 0.055, 0.05), scale=u)
    eye = K.eye("Owb_Eye", (0.85, 0.62, 0.04), pupil=(0.005, 0.005, 0.005), white=(0.7, 0.5, 0.05), size=1.7)
    claw = K.flat("Owb_Claw", (0.035, 0.032, 0.03), 0.3, coat=0.5)
    arm = K.armature("Owb_Rig", Q.bones())
    Q.build(arm, skin, eye, claw, tone=tone, accent=accent, feathers=feathers, feather_cell=0.05)
    # the beak, its own glossy part
    p = K.Part("Owb_Beak")
    path = K.smooth_path(beak, 18)
    rr = np.array([0.3, 0.32, 0.3, 0.26, 0.2, 0.15, 0.1, 0.05, 0.015]) * H
    p.add(K.tube(path, np.interp(np.linspace(0, 1, 18), np.linspace(0, 1, len(rr)), rr), 14, up=Q.HU, squash=0.75), claw, bone="head")
    p.object(arm, sharp=60)
    return arm
