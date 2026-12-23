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

SPIDERS["drider"] = dict(look="a drider: the lower body of a giant black spider and, rising from where its head would be, the torso, arms and "
                               "head of a drow with dark grey-violet skin, white hair and red eyes",
                         a=dict(size=1.0, body_h=0.5, legs=4, leg_len=1.0, eyes=0, fangs=0.15, palps=0.15, hair=0.0),
                         col=((0.03, 0.025, 0.03), (0.008, 0.007, 0.009), (0.12, 0.1, 0.13), (0.1, 0.08, 0.12)), eye=(0.9, 0.1, 0.05), glow=0.0,
                         pattern="plain", torso=dict(scale=1.0, bulk=0.95, clear=True))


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
        skin = K.fur_mat(f"{pre}_Skin", base=base, dark=dark, pale=pale, bare=bare, rough=E.get("rough", 0.78), scale=1.0, spec=E.get("spec", 0.22))
        eye = K.glow(f"{pre}_Eye", E["eye"], E["glow"], base=tuple(c * 0.3 for c in E["eye"])) if E["glow"] else K.flat(f"{pre}_Eye", (0.01, 0.01, 0.01), 0.1, coat=1.0)
        fang = K.flat(f"{pre}_Fang", (0.012, 0.01, 0.01), 0.22, coat=0.6)
        TI = None
        bones = S.bones()
        if E.get("torso"):                                          # a drider: a drow's torso rising from the front of the spider
            import torso as TS
            tw = E["torso"]
            base = S.PRO + np.array([0, -S.PRO_R[1] * 0.55, S.PRO_R[2] * 0.55])
            clear = S.S.only(lambda bn: bool(bn) and bn.startswith("leg_")) if tw.get("clear") else None   # arms clear of the legs
            TB, TI = TS.add_torso(S.S, base, tw.get("scale", 1.0), parent="body", female=tw.get("female", False), bulk=tw.get("bulk", 1.0),
                                  clear=clear)
            bones = bones + TB
            S.box = (lambda box0, top: (lambda pad=None: (lambda lh: (np.minimum(lh[0], top - 0.6), np.maximum(lh[1], top + 0.1)))(box0())))(S.box, TI["top"])
            tone0 = tone
            tone = lambda V, N: np.where((V[:, 2] > base[2] + 0.02) & (V[:, 1] < S.WAIST[1]) & (S.leg_dist(V.astype(K.F)) > 0.11 * u), 0.0, tone0(V, N))   # the torso (not knees or abdomen) takes the pale (skin) end
        arm = K.armature(f"{pre}_Rig", bones)
        S.build(arm, skin, eye, fang, tone=tone)
        if TI:
            TS.torso_eyes(arm, TI, K.glow(f"{pre}_TEye", (0.9, 0.1, 0.05), 3.0), f"{pre}_TorsoEyes")
            TS.hair(arm, TI, K.hair(f"{pre}_Hair", (0.75, 0.75, 0.78)), f"{pre}_Hair", length=1.3)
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
