"""Sprawling and crouching four-legged bodies for creatures built in code: crocodiles, lizards, frogs and toads.

    Sp = Sprawler("Cro", length=4.0, path=..., width=..., depth=..., legs="sprawl", ...)   # see DEFAULTS
    arm = K.armature("Cro_Rig", Sp.bones())
    Sp.build(arm, M)          # M: skin (dragon.scale_mat: tone/belly attrs), eye, teeth, claw

The trunk, neck, head and tail are one body lofted along a spine curve like tools/build/swimmer.py (tail tip first, in
units of length); four legs stick out of its sides, sprawled (reptiles: elbows and knees out, feet planted wide) or
folded (frogs). The skeleton uses the quadruped kit's names (pelvis, spine_01..02, chest, neck_01..02, head, tail_NN,
front/hind_l/r_shoulder|hip, upper, lower, ankle, foot) so the forge rigs and animates it as a quadruped.
"""
import math
import numpy as np
import kit as K
from kit import A, Shape, Part, sphere, ellipsoid, cone, chain, sstep, unit
from swimmer import Swimmer, prof

LEGS = ("front_l", "front_r", "hind_l", "hind_r")
# leg joints from the root on the body side, in units of leg length: (out, forward(-y), up); z of the last three is
# measured from the floor instead (feet planted)
PRESETS = {
    "sprawl": {"front": [(0.5, 0.05, -0.05), (0.62, 0.0, 0.1), (0.64, 0.12, 0.035), (0.68, 0.3, 0.01)],
               "hind": [(0.5, -0.12, -0.04), (0.64, -0.05, 0.11), (0.68, 0.1, 0.035), (0.74, 0.34, 0.01)]},
    "frog": {"front": [(0.18, 0.12, -0.3), (0.24, 0.22, 0.12), (0.26, 0.3, 0.035), (0.3, 0.45, 0.01)],
             "hind": [(0.55, 0.3, -0.05), (0.62, -0.32, 0.12), (0.62, -0.1, 0.035), (0.68, 0.45, 0.01)]},
}
DEFAULTS = dict(
    length=3.0, path=((0, 1, 0.1), (0, 0, 0.1)),
    width=((0, 0.01), (0.3, 0.05), (0.5, 0.08), (0.7, 0.07), (0.8, 0.04), (1, 0.01)),
    depth=((0, 0.01), (0.3, 0.04), (0.5, 0.06), (0.7, 0.05), (0.8, 0.03), (1, 0.008)),
    s_hip=0.38, s_sh=0.62, s_neck=0.72, s_head=0.8, tail_bones=6,
    legs="sprawl", leg_len=0.3, leg_r=0.03, feet=1.0, toes=5,              # leg_len, leg_r x length
    eyes_at=0.86, eye_size=1.0, eye_side=0.7, mouth=1.0, mouth_at=0.92, teeth=0, ridges=0.0,
    pairs=2,                        # leg pairs (a basilisk: 4), evenly spaced from the hips (s_hip) to the shoulders (s_sh)
    fan=0.0,                        # with pairs > 2: the front feet reach forward and the hind ones back by this x leg length
    spines=0.0,                     # a row of dorsal spines from the tail root to the head (height x length / 30)
    brows=0.0,                      # heavy scaly brow ridges over the eyes
    fangs=0.0,                      # > 0: `teeth` single conical fangs per jaw instead of the swimmer's pegs, rooted in the
                                    # gum, curved back, varied in size, the lower row set between the upper (x tooth size)
)


class Sprawler(Swimmer):
    def __init__(self, prefix, fast=False, **kw):
        bad = set(kw) - set(DEFAULTS)
        assert not bad, f"unknown sprawler settings {bad}"
        sw = {k: kw.pop(k) for k in list(kw) if k in ("length", "path", "width", "depth", "eyes_at", "eye_size", "eye_side", "mouth", "mouth_at", "teeth")}
        own = dict(DEFAULTS); own.update(kw); own.update(sw)
        self.__dict__.update({k: v for k, v in own.items()})
        Swimmer.__init__(self, prefix, fast=fast, **{k: own[k] for k in ("length", "path", "width", "depth", "eyes_at", "eye_size",
                                                                          "eye_side", "mouth", "mouth_at", "teeth")}, fins=(), segments=4)

    # the Swimmer builds the loft, mouth and eyes in _shape; legs and ridges added after
    def _shape(self):
        self._legs_points()
        Swimmer._shape(self)
        s, L = self.S, self.length
        if self.brows:                                           # a ridge over each eye, overhanging it a little
            for c, look, er in self.EYES:
                f, sd, up = self.frame(self.eyes_at)
                b = c + up * er * 0.95 + f * er * 0.15 - look * er * 0.1
                R = np.stack([unit(np.cross(up, f)), f, up], 1)
                s.add(ellipsoid(b, np.array([er * 1.0, er * 1.5, er * 0.5]) * self.brows, R), 0.006 * L, "head", er)
        if self.spines:                                          # a crest of backswept dorsal spines
            for t in np.linspace(max(0.06, self.s_hip - 0.22), self.s_head + 0.02, 26):
                f, sd, up = self.frame(t)
                d = prof(self.depth, t) * L
                hgt = self.spines * L / 30 * (0.45 + 0.55 * math.sin(math.pi * np.clip((t - 0.05) / (self.s_head - 0.02), 0, 1)))
                a = self.at(t) + up * d * 0.82
                s.add(cone(a, a + up * hgt - f * hgt * 0.45, hgt * 0.32, 0.0025 * L), 0.004 * L, self.bone_at(t), 0.02 * L)
        for leg, P in self.LEG.items():
            pts = [P["root"], P["j1"], P["j2"], P["j3"], P["j4"], P["j5"]]
            r = self.leg_r * L
            names = self.leg_names(leg)
            radii = [(1.4, 1.1), (1.1, 0.8), (0.8, 0.6), (0.6, 0.45), (0.45, 0.25)]
            for (a, b), nm, (ra, rb) in zip(zip(pts[:-1], pts[1:]), names, radii):
                s.add(cone(a, b, r * ra, r * rb), 0.02 * L, nm, r * 2)
            if self.legs == "frog" and leg.startswith("hind"):       # a frog's thigh is a big drumstick
                s.add(ellipsoid((pts[1] + pts[2]) / 2, (r * 1.6, np.linalg.norm(pts[2] - pts[1]) * 0.55, r * 1.6),
                                K.frame(np.zeros(3), pts[2] - pts[1], (0, 0, 1))[:3, :3][:, [0, 2, 1]]), 0.02 * L, names[1], r * 2)
            # toes splayed from the paw
            sg = 1 if leg.endswith("_l") else -1
            fwd = unit(P["j5"] - P["j4"])
            for k in range(self.toes):
                a = math.radians(-40 + 80 * k / max(1, self.toes - 1))
                d = unit(np.array([sg * math.sin(a), 0, 0]) + fwd * math.cos(a))
                tl = r * 2.6 * self.feet * (1 - 0.25 * abs(k - (self.toes - 1) / 2) / max(1, self.toes / 2))
                s.add(cone(P["j4"], P["j4"] + d * tl + np.array([0, 0, -0.2 * r]), r * 0.35, r * 0.18), 0.01 * L, names[-1], r)
        if self.ridges:                                          # a crocodile's back: rows of raised scutes
            for t in np.linspace(0.05, self.s_neck, 48):
                f, sd, up = self.frame(t)
                for sg in (-1, 1):
                    c = self.at(t) + sd * sg * prof(self.width, t) * L * 0.35 + up * prof(self.depth, t) * L * 0.9
                    s.add(ellipsoid(c, (0.008 * L, 0.012 * L, 0.008 * L * self.ridges)), 0.004 * L, self.bone_at(t), 0.02 * L)

    def build(self, arm, M, pattern=None):
        if not (self.fangs and self.teeth and self.mouth):
            return Swimmer.build(self, arm, M, pattern)
        n = self.teeth
        self.teeth = 0                                           # the swimmer's upper and lower pegs overlap tip to tip
        try:
            Swimmer.build(self, arm, M, pattern)
        finally:
            self.teeth = n
        self._fangs(arm, M)

    def _fangs(self, arm, M):
        """Two interleaved rows of conical fangs along the gape: each rooted in its gum, splayed a little out of the lip line,
        curved back toward the throat; the third and fourth from the front on each side are the longest."""
        L, n = self.length, self.teeth
        f, sd, up = self.frame(self.mouth_at)
        c = self.at(self.mouth_at) - up * prof(self.depth, self.mouth_at) * L * 0.35 + f * 0.02 * L
        hw = prof(self.width, self.mouth_at) * L * 0.8 * self.mouth
        hf = 0.045 * L * self.mouth
        gum = 0.0075 * L                                         # the gape is 0.008 L high each side of c
        rng = np.random.default_rng(7)
        p = Part(f"{self.prefix}_Teeth")
        for jaw, m in ((1, n), (-1, n - 1)):
            for k in range(m):
                a = math.pi * ((k + 0.5) if jaw > 0 else (k + 1.0)) / n
                rim = sd * math.cos(a) * hw + f * math.sin(a) * hf
                out = unit(sd * math.cos(a) / hw + f * math.sin(a) / hf)
                front = min(k, m - 1 - k)                        # 0 at the corners of the mouth .. most at the snout tip
                big = 1.4 if front == (m - 1) // 2 - 2 and jaw > 0 else 1.0
                sz = self.fangs * big * (0.75 + 0.25 * math.sin(a)) * rng.uniform(0.85, 1.15)
                tl = (0.013 if jaw > 0 else 0.0095) * L * sz
                r = 0.0034 * L * sz ** 0.7
                root = c + rim - out * 0.15 * r + up * jaw * gum
                down = -up * jaw
                back = -f * (1.0 if abs(math.cos(a)) > 0.3 else 0.5)
                pts = [root + up * jaw * r * 1.2, root]
                for t in (0.35, 0.7, 1.0):                       # bend back and out along the length
                    pts.append(root + down * tl * t + back * tl * 0.28 * t * t + out * tl * 0.12 * t)
                p.add(K.tube(np.array(pts), np.array([r * 0.9, r, r * 0.72, r * 0.38, r * 0.04]), 7), M["teeth"], bone="head")
        p.object(arm)

    def leg_list(self):
        """[(leg name, s along the body, t: 0 hind .. 1 front)]. Two pairs: the quadruped's front_l/r and hind_l/r; more:
        mid1_l/r (behind the front pair), mid2_l/r ... between them."""
        if self.pairs <= 2:
            return [(leg, self.s_sh if leg.startswith("front") else self.s_hip, 1.0 if leg.startswith("front") else 0.0) for leg in LEGS]
        out = []
        n = self.pairs
        for k in range(n - 1, -1, -1):
            t = k / (n - 1)
            nm = "front" if k == n - 1 else "hind" if k == 0 else f"mid{n - 1 - k}"
            for side in ("l", "r"):
                out.append((f"{nm}_{side}", self.s_hip + (self.s_sh - self.s_hip) * t, t))
        return out

    def _legs_points(self):
        L = self.length
        self.curve = K.smooth_path(np.array(self.path, float) * L, 200)
        seg = np.linalg.norm(np.diff(self.curve, axis=0), axis=1)
        self.arc = np.concatenate([[0], np.cumsum(seg)]) / max(seg.sum(), 1e-9)
        self.LEG = {}
        self.LEG_S = {}
        ll = self.leg_len * L
        for leg, s_, tt in self.leg_list():
            sg = 1 if leg.endswith("_l") else -1
            c = self.at(s_)
            w, d = prof(self.width, s_) * L, prof(self.depth, s_) * L
            root = c + np.array([sg * w * 0.55, 0, -d * 0.25])
            if self.pairs <= 2:
                J = PRESETS[self.legs]["front" if leg.startswith("front") else "hind"]
            else:                                                # blend hind -> front joints along the body, fanned out
                Jh, Jf = PRESETS[self.legs]["hind"], PRESETS[self.legs]["front"]
                J = [tuple(a + (b - a) * tt for a, b in zip(h, f)) for h, f in zip(Jh, Jf)]
                J = [(ox, oy + self.fan * (2 * tt - 1) * reach, oz) for (ox, oy, oz), reach in zip(J, (0.2, 0.5, 0.8, 1.0))]
            pts = {"root": root, "j1": root + np.array([sg * w * 0.35, 0, -d * 0.1])}
            for k, (ox, oy, oz) in enumerate(J):
                p = root + np.array([sg * ox * ll, -oy * ll, 0])
                p[2] = (root[2] + oz * ll) if k == 0 else oz * ll
                pts[f"j{k + 2}"] = p
            self.LEG[leg] = pts
            self.LEG_S[leg] = s_

    def leg_names(self, leg):
        first = "hip" if leg.startswith("hind") else "shoulder"
        return [f"{leg}_{n}" for n in (first, "upper", "lower", "ankle", "foot")]

    def bone_at(self, s):
        if s < self.s_hip - 0.06:
            k = int(np.clip((self.s_hip - 0.06 - s) / (self.s_hip - 0.06) * self.tail_bones, 0, self.tail_bones - 1))
            return f"tail_{k + 1:02d}"
        if s < self.s_hip + 0.06:
            return "pelvis"
        if s < (self.s_hip + self.s_sh) / 2:
            return "spine_01"
        if s < self.s_sh - 0.04:
            return "spine_02"
        if s < self.s_neck:
            return "chest"
        if s < self.s_head:
            return "neck_01" if s < (self.s_neck + self.s_head) / 2 else "neck_02"
        return "head"

    def bones(self):
        at = self.at
        sp = self.s_hip; tb = self.tail_bones
        B = [("root", None, (0, 0, 0), (0, -0.1 * self.length, 0), (0, 0, 1), False),
             ("pelvis", "root", tuple(at(sp - 0.06)), tuple(at(sp + 0.06)), (0, 0, 1), True),
             ("spine_01", "pelvis", tuple(at(sp + 0.06)), tuple(at((sp + self.s_sh) / 2)), (0, 0, 1), True),
             ("spine_02", "spine_01", tuple(at((sp + self.s_sh) / 2)), tuple(at(self.s_sh - 0.04)), (0, 0, 1), True),
             ("chest", "spine_02", tuple(at(self.s_sh - 0.04)), tuple(at(self.s_neck)), (0, 0, 1), True),
             ("neck_01", "chest", tuple(at(self.s_neck)), tuple(at((self.s_neck + self.s_head) / 2)), (0, 0, 1), True),
             ("neck_02", "neck_01", tuple(at((self.s_neck + self.s_head) / 2)), tuple(at(self.s_head)), (0, 0, 1), True),
             ("head", "neck_02", tuple(at(self.s_head)), tuple(at(1.0)), (0, 0, 1), True)]
        ts = np.linspace(sp - 0.06, 0.0, tb + 1)
        for i in range(tb):
            B.append((f"tail_{i + 1:02d}", "pelvis" if i == 0 else f"tail_{i:02d}", tuple(at(ts[i])), tuple(at(ts[i + 1])), (0, 0, 1), True))
        for leg, P in self.LEG.items():
            sg = 1 if leg.endswith("_l") else -1
            names = self.leg_names(leg)
            pts = [P["root"], P["j1"], P["j2"], P["j3"], P["j4"], P["j5"]]
            par = "chest" if leg.startswith("front") else "pelvis" if leg.startswith("hind") else self.bone_at(self.LEG_S[leg])
            for nm, a, b in zip(names, pts[:-1], pts[1:]):
                B.append((nm, par, tuple(a), tuple(b), (1.0 * sg, 0, 0), True)); par = nm
        return B

    def box(self):
        lo, hi = Swimmer.box(self)
        P = np.array([p for leg in self.LEG.values() for p in leg.values()])
        pad = 0.06 * self.length
        lo = np.minimum(lo, P.min(0) - pad); hi = np.maximum(hi, P.max(0) + pad); lo[2] = -0.01
        return lo, hi

    def tone_attrs(self, V, Nn, pattern=None):
        """dragon.scale_mat convention: tone 0 pale .. 0.5 base .. 1 dark; belly 0..1 (pale plates underneath)."""
        belly = sstep(-0.1, -0.6, Nn[:, 2])
        tone = 0.62 - 0.45 * belly
        if pattern is not None:
            tone = tone + 0.35 * pattern(V, Nn)
        return {"tone": np.clip(tone, 0, 1), "belly": belly, "bare": np.zeros(len(V)), "accent": np.zeros(len(V))}
