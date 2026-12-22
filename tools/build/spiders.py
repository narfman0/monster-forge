"""The SRD's spiders as settings of tools/build/arthropod.py (giant-spider has its own recipe; same look family).

A recipe is two lines:   from spiders import make;  build, LOOK = make("phase-spider")
"""
import numpy as np
import kit as K
from kit import sstep, A
from arthropod import Arthropod

SPIDERS = {
    "spider": dict(look="a common house spider the size of a hand: brown-grey, hairy, banded legs, a mottled abdomen",
                   a=dict(size=0.06, body_h=0.5, leg_len=1.15, knee_up=0.45, hair=0.0008, hair_cell=0.0012, abdomen=1.0),
                   col=((0.06, 0.045, 0.032), (0.015, 0.012, 0.01), (0.18, 0.15, 0.11), (0.04, 0.03, 0.022)), eye=(0.02, 0.02, 0.02), glow=0.0,
                   pattern="bands"),
    "giant-wolf-spider": dict(look="a pony-sized wolf spider: grey-brown and hairy, a pale stripe down the carapace, banded legs, "
                                   "two big forward eyes shining green",
                              a=dict(size=0.6, body_h=0.48, leg_len=0.95, leg_r=1.1, knee_up=0.4, hair=0.008, hair_cell=0.012, abdomen=0.9),
                              col=((0.07, 0.055, 0.04), (0.018, 0.015, 0.012), (0.2, 0.17, 0.13), (0.035, 0.03, 0.026)), eye=(0.1, 0.6, 0.15), glow=1.5,
                              pattern="wolf"),
    "phase-spider": dict(look="a huge sleek blue-black spider shimmering at the edges as if half out of the world: glossy "
                              "violet-black chitin, faint glowing blue markings on the abdomen, pale violet eyes",
                         a=dict(size=1.0, body_h=0.52, leg_len=1.1, knee_up=0.55, hair=0.003, hair_cell=0.012, abdomen=0.95, abdomen_len=1.1, bristles=0.3),
                         col=((0.014, 0.011, 0.024), (0.005, 0.004, 0.009), (0.05, 0.04, 0.09), (0.012, 0.014, 0.035)), eye=(0.6, 0.4, 1.0), glow=3.0,
                         pattern="runes"),
}


def make(mid):
    E = SPIDERS[mid]
    look = f"{mid.replace('-', ' ').capitalize()} (SRD 5.2.1), built in Blender: {E['look']}."

    def build(fast):
        pre = "".join(w[0].upper() for w in mid.split("-"))[:3]
        S = Arthropod(pre, fast=fast, **E["a"])
        u = S.u

        def tone(V, N):
            rel = V - A(S.ABD); x = rel[:, 0] / u; y = rel[:, 1] / u
            t = np.full(len(V), 0.55)
            legs = sstep(0.15 * u, 0.05 * u, S.leg_dist(V.astype(K.F)))
            if E["pattern"] in ("bands", "wolf"):
                band = sstep(0.4, 0.8, np.sin(np.linalg.norm(V[:, :2] - A(S.PRO[:2]), axis=1) / u * 18.0))
                t = t + 0.35 * band * legs - 0.3 * (1 - band) * legs
            if E["pattern"] == "wolf":
                pr = V - A(S.PRO)
                t = t - 0.45 * sstep(0.06, 0.03, np.abs(pr[:, 0] / u)) * sstep(0.0, 0.05, pr[:, 2] / u) * sstep(0.4, 0.2, np.linalg.norm(pr / u, axis=1))
            if E["pattern"] in ("bands", "wolf"):
                chev = 0.5 + 0.5 * np.cos((y + 1.6 * np.abs(x)) * 22.0)
                t = t - 0.35 * sstep(0.6, 0.9, chev) * sstep(0.2, 0.1, np.abs(x)) * sstep(0.0, 0.2, N[:, 2]) * (1 - legs)
            return np.clip(t, 0, 1)

        base, dark, pale, bare = E["col"]
        skin = K.fur_mat(f"{pre}_Skin", base=base, dark=dark, pale=pale, bare=bare, rough=0.6, scale=1.0)
        eye = K.glow(f"{pre}_Eye", E["eye"], E["glow"], base=tuple(c * 0.3 for c in E["eye"])) if E["glow"] else K.flat(f"{pre}_Eye", (0.01, 0.01, 0.01), 0.1, coat=1.0)
        fang = K.flat(f"{pre}_Fang", (0.012, 0.01, 0.01), 0.22, coat=0.6)
        arm = K.armature(f"{pre}_Rig", S.bones())
        S.build(arm, skin, eye, fang, tone=tone)
        if E["pattern"] == "runes":                                       # glowing marks on the abdomen
            p = K.Part(f"{pre}_Marks")
            g = K.glow(f"{pre}_Glow", (0.25, 0.45, 1.0), 4.0, base=(0.02, 0.03, 0.08))
            rng = np.random.default_rng(2)
            for k in range(9):
                a0 = rng.uniform(-0.5, 0.5); b0 = rng.uniform(-0.7, 0.7)
                c = S.ABD + np.array([a0 * S.ABD_R[0], b0 * S.ABD_R[1], 0.0])
                ang = rng.uniform(0, np.pi)
                d = np.array([np.cos(ang), np.sin(ang), 0.0]) * 0.06 * u
                pts = np.array([S.S.trace(c + o, (0, 0, 1.0), u) + np.array([0, 0, 0.002 * u]) for o in (-d, d * 0.2, d)])   # on the top surface
                p.add(K.tube(K.smooth_path(pts, 8), 0.006 * u, 6), g, bone="abdomen")
            p.object(arm)
        return arm
    return build, look
