"""The SRD's birds as settings of tools/build/bird.py.

A recipe is two lines:   from birds import make;  build, LOOK = make("giant-eagle")
"""
import numpy as np
import kit as K
from kit import sstep, A
from bird import Bird, feather_mat

BIRDS = {
    "eagle": dict(look="a golden eagle: dark brown plumage with a golden nape, feathered legs, yellow feet with black talons, "
                       "a hooked yellow-and-black beak, fierce amber eyes",
                  b=dict(height=0.75, span=2.6, neck=0.6), col=((0.09, 0.055, 0.03), (0.025, 0.016, 0.01), (0.55, 0.38, 0.14)), nape=(0.45, 0.3, 0.1),
                  beak=(0.6, 0.5, 0.1), eye=(0.7, 0.45, 0.05)),
    "giant-eagle": dict(look="an eagle big enough to carry a rider: 6 m wings, deep brown plumage, a white head and tail like a "
                             "sea eagle, a massive hooked yellow beak, golden eyes, yellow feet with black talons",
                        b=dict(height=2.4, span=2.6, bulk=1.1, neck=0.6), col=((0.08, 0.05, 0.03), (0.02, 0.014, 0.01), (0.7, 0.68, 0.62)), white_head=True,
                        beak=(0.7, 0.55, 0.08), eye=(0.8, 0.6, 0.08)),
    "roc": dict(look="a gargantuan bird of prey 10 m tall with a 30 m wingspan: storm-grey and dun plumage, a pale breast, "
                     "a beak like a ship's prow, huge talons",
                b=dict(height=10.0, span=3.0, bulk=1.1, neck=0.6), col=((0.15, 0.13, 0.1), (0.04, 0.035, 0.03), (0.55, 0.5, 0.42)), pale_breast=True,
                beak=(0.55, 0.48, 0.3), eye=(0.8, 0.55, 0.08)),
    "hawk": dict(look="a red-tailed hawk: brown back, pale streaked breast, rufous tail, hooked dark beak, yellow feet",
                 b=dict(height=0.5, span=2.4), col=((0.14, 0.08, 0.04), (0.03, 0.02, 0.012), (0.65, 0.58, 0.45)), pale_breast=True,
                 beak=(0.15, 0.13, 0.1), eye=(0.55, 0.3, 0.05)),
    "blood-hawk": dict(look="a fierce hawk with blood-red plumage on its back and wings, a black-streaked crimson breast, "
                            "a black hooked beak and red eyes",
                       b=dict(height=0.55, span=2.4, crest=0.7), col=((0.25, 0.025, 0.02), (0.05, 0.008, 0.006), (0.45, 0.1, 0.06)),
                       beak=(0.04, 0.035, 0.03), eye=(0.8, 0.05, 0.02)),
    "owl": dict(look="a tawny barn-and-brown owl: a round head with a pale facial disc, huge dark forward-facing eyes, mottled "
                     "brown and buff plumage, feathered legs",
                b=dict(height=0.35, span=2.4, tilt=65.0, bulk=1.3, head=1.45, neck=0.25, facing=1.0, beak="owl", ear_tufts=0.6),
                col=((0.2, 0.13, 0.07), (0.05, 0.035, 0.02), (0.7, 0.62, 0.48)), disc=True, beak=(0.35, 0.32, 0.25), eye=(0.9, 0.6, 0.05)),
    "giant-owl": dict(look="a great horned owl the size of a man: grey-brown barred plumage, tall ear tufts, a rust-rimmed "
                           "facial disc, huge yellow eyes, feathered feet",
                      b=dict(height=1.7, span=2.4, tilt=65.0, bulk=1.3, head=1.45, neck=0.25, facing=1.0, beak="owl", ear_tufts=1.0),
                      col=((0.17, 0.13, 0.09), (0.04, 0.03, 0.022), (0.6, 0.55, 0.45)), disc=True, beak=(0.15, 0.13, 0.1), eye=(0.9, 0.62, 0.04)),
    "raven": dict(look="a raven: glossy blue-black plumage, a heavy straight black beak, shaggy throat feathers, dark eyes",
                  b=dict(height=0.4, span=2.3, beak="raven", tilt=25.0), col=((0.02, 0.02, 0.028), (0.005, 0.005, 0.008), (0.08, 0.09, 0.13)),
                  beak=(0.02, 0.02, 0.02), eye=(0.05, 0.03, 0.02)),
    "vulture": dict(look="a vulture: dull black-brown plumage, a bare wrinkled red head and neck above a ruff of pale "
                         "feathers, a long hooked pale beak",
                    b=dict(height=0.75, span=2.6, beak="vulture", bare_head=1.0, tilt=40.0, neck=1.2),
                    col=((0.06, 0.045, 0.035), (0.015, 0.012, 0.01), (0.55, 0.5, 0.42)), beak=(0.65, 0.6, 0.48), eye=(0.4, 0.15, 0.05), head_skin=(0.35, 0.08, 0.06)),
    "giant-vulture": dict(look="a vulture big as a horse: ragged black-brown plumage, a bare grey-pink wrinkled head and neck, "
                               "a pale ruff, a long hooked beak, red eyes",
                          b=dict(height=2.0, span=2.6, beak="vulture", bare_head=1.0, tilt=40.0, neck=1.2, bulk=1.05),
                          col=((0.05, 0.04, 0.03), (0.012, 0.01, 0.008), (0.5, 0.45, 0.38)), beak=(0.6, 0.55, 0.45), eye=(0.7, 0.08, 0.03), head_skin=(0.3, 0.16, 0.15)),
    "axe-beak": dict(look="a tall flightless bird 2 m high: shaggy brown-grey feathers, stubby wings, long powerful scaly legs, "
                          "a huge axe-shaped hooked beak, small fierce eyes",
                     b=dict(height=2.1, span=0.9, beak="axe", tilt=30.0, legs=1.5, neck=1.6, bulk=1.15, feet=1.3, trousers=0.3, tail=0.7, wing_fold=0.9),
                     col=((0.13, 0.1, 0.07), (0.04, 0.03, 0.02), (0.45, 0.4, 0.32)), beak=(0.45, 0.38, 0.22), eye=(0.8, 0.3, 0.05)),
}


def make(mid):
    E = BIRDS[mid]
    look = f"{mid.replace('-', ' ').capitalize()} (SRD 5.2.1), built in Blender: {E['look']}."

    def build(fast):
        pre = "".join(w[0].upper() for w in mid.split("-"))[:3]
        kw = dict(E["b"])
        Bd = Bird(pre, fast=fast, **kw)
        u = Bd.u

        def tone(V, N):
            t = 0.5 + 0.2 * sstep(0.2, 0.8, N[:, 2]) - 0.25 * sstep(-0.1, -0.6, N[:, 2])
            dh = np.linalg.norm(V - A(Bd.HC), axis=1) / Bd.HR
            if E.get("white_head"):
                t = np.where((dh < 1.6) | ((V[:, 2] > Bd.N2[2]) & (V[:, 1] < Bd.N1[1] + 0.1 * u)), 0.0, t)
            if E.get("pale_breast"):
                br = sstep(-0.3, -0.8, N[:, 1]) * sstep(Bd.C[2] - 0.1 * u, Bd.CHEST[2], V[:, 2])
                t = t - 0.45 * br
            if E.get("disc"):                                     # a pale disc rimmed dark
                fy = sstep(0.1, -0.4, N[:, 1])
                t = t - 0.5 * sstep(1.5, 1.1, dh) * fy + 0.45 * sstep(1.35, 1.5, dh) * sstep(1.75, 1.55, dh) * fy
            return np.clip(t, 0, 1)

        def accent(V, N):
            if E.get("nape"):
                return sstep(Bd.N0[2], Bd.N2[2], V[:, 2]) * sstep(-0.2, 0.4, N[:, 1])
            return np.zeros(len(V))

        base, dark, pale = E["col"]
        M = {"body": K.fur_mat(f"{pre}_Plumage", base=base, dark=dark, pale=pale, accent=E.get("nape"), bare=E.get("head_skin", (0.3, 0.25, 0.12)), rough=0.65),
             "feather": feather_mat(f"{pre}_Feather", dark, base if not E.get("white_head") else tuple(c * 1.6 for c in base), bars=0.25 if mid in ("owl", "giant-owl", "hawk") else 0.0),
             "beak": K.flat(f"{pre}_Beak", E["beak"], 0.3, coat=0.4),
             "eye": K.eye(f"{pre}_Eye", E["eye"], white=tuple(c * 0.6 for c in E["eye"]), size=2.0),
             "scale": K.scales(f"{pre}_Scales", (0.5, 0.42, 0.12) if mid not in ("raven", "vulture", "giant-vulture", "axe-beak", "roc") else (0.12, 0.11, 0.1),
                               (0.15, 0.12, 0.05), size=300.0 / max(u, 0.2), metal=0.0, rough=0.5),
             "talon": K.flat(f"{pre}_Talon", (0.02, 0.018, 0.016), 0.25, coat=0.6)}
        arm = K.armature(f"{pre}_Rig", Bd.bones())
        Bd.build(arm, M, tone=tone, accent=accent)
        return arm
    return build, look
