"""Birds for creatures built in code: a feathered body (kit.Fur feather locks), feather-blade wings, a tail fan, scaly
legs with talons, and a beak (hooked, owl, vulture, raven, axe).

    Bd = Bird("Eag", height=0.9, span=2.2, beak="hooked", ...)      # see DEFAULTS
    arm = K.armature("Eag_Rig", Bd.bones())
    Bd.build(arm, M)          # M: body (fur_mat), feather (feather_mat), beak, eye, scale (legs), talon[, skin (bare head)]

Real size in metres (height = standing, top of the head), Z up, facing -Y, left +X. Wings are half spread and drooped
(the rest pose for skinning; the fly clip beats them). Skeleton: root, pelvis, spine, chest, neck_01..02, head,
tail_01, wing_l/r_01..03 (humerus, forearm, hand: named so the anim stage takes them as wings), thigh/shin/foot/toe
_l/r (found as legs because they reach the floor).
"""
import math
import numpy as np
import kit as K
from kit import A, Shape, Part, sphere, ellipsoid, cone, chain, torus, sstep, unit

MIR = np.array([-1.0, 1.0, 1.0])
DEFAULTS = dict(
    chord=1.45,                  # flight-feather length against the span (wing depth front to back)
    stout=1.0,                   # scaly mode: thickness of the shin and tarsus (a tarrasque's pillar legs: 2)
    height=1.0, span=2.4, tilt=35.0,          # standing height (m), wingspan (x height), body pitch (deg, chest up)
    bulk=1.0, neck=1.0, head=1.0, legs=1.0, feet=1.0, tail=1.0, wing_fold=0.35,
    beak="hooked", beak_size=1.0, eyes=1.0, facing=0.0,          # facing 1: owl eyes forward in a facial disc
    feather=0.02, feather_cell=0.025,          # body feather length and width (x height)
    bare_head=0.0, ear_tufts=0.0, crest=0.0, trousers=1.0,
    scaly=False, jaw=0.0, tail_len=0.0, tail_bones=1, teeth=0,   # theropods: bare scaly skin, a long toothy head (jaw x head), a long tail
    membrane=False, furry=False, bat_ears=0.0,                    # bats, pteranodons, stirges: membrane wings; fur instead of feather locks
    titan=0.0,                   # scaly kaiju (the tarrasque): forward-reaching neck, pillar legs on broad clawed feet, short clawed
                                 # arms hanging forward (on the wing bones), a heavy tail sagging to the ground. Off for the rest.
    bat=0.0,                     # a bat's face (size of the muzzle): a short furred muzzle with a bare snout, a nose pad, fangs and
                                 # big membranous ears (own mesh); with membrane wings the forearm and hand are bare wing bones
    insect_legs=0,               # a stirge's legs: N pairs of thin jointed chitin legs (own meshes); the first pair is rigged (thigh..toe,
                                 # knees up and out, hooked claws on the floor), the rest fold under the chest riding the trunk
    proboscis=0.0,               # a long needle proboscis instead of a beak (length x head radius)
)


class Bird:
    def __init__(self, prefix, fast=False, **kw):
        bad = set(kw) - set(DEFAULTS)
        assert not bad, f"unknown bird settings {bad}"
        self.__dict__.update(DEFAULTS); self.__dict__.update(kw)
        self.prefix, self.fast = prefix, fast
        self.S = Shape()
        self._points(); self._shape()

    # ------------------------------------------------------------ joints (in metres; u = standing height)
    def _points(self):
        u = self.u = self.height
        b, lg = self.bulk, self.legs
        hip_z = 0.38 * u * lg
        self.C = np.array([0, 0.02 * u, hip_z + 0.16 * u])                       # body centre
        tl = math.radians(self.tilt)
        self.AX = np.array([0, -math.cos(tl), math.sin(tl)])                     # body axis, toward the chest
        self.BODY_R = np.array([0.15 * b, 0.27 * b, 0.17 * b]) * u
        self.PELVIS = self.C - self.AX * 0.17 * u
        self.CHEST = self.C + self.AX * 0.14 * u
        self.N0 = self.C + self.AX * 0.25 * u + np.array([0, 0, 0.04 * u])
        nk = self.neck
        self.N1 = self.N0 + np.array([0, -0.03, 0.09]) * u * nk
        self.N2 = self.N1 + np.array([0, -0.04, 0.07]) * u * nk
        self.HR = 0.085 * u * self.head
        self.HC = self.N2 + np.array([0, -0.02 * u, self.HR * 0.6])
        self.HF = np.array([0, -1.0, -0.12]); self.HF = unit(self.HF)
        self.TAIL0 = self.C - self.AX * 0.27 * u
        self.TAIL1 = self.TAIL0 + unit(-self.AX + np.array([0, 0, -0.25])) * 0.28 * u * self.tail
        if self.tail_len:                                          # a long counterweight tail, nearly level, drooping at the tip
            tp = [self.TAIL0]
            for i in range(self.tail_bones):
                t = (i + 1) / self.tail_bones
                tp.append(self.TAIL0 + np.array([0, self.tail_len * u * t, -0.12 * u * t ** 2 - 0.05 * u * t]))
            self.TAILS = np.array(tp); self.TAIL1 = self.TAILS[-1]
        # legs: knee hidden in the body, the drumstick back down to the ankle, the tarsus to the foot
        self.LEG = {}
        for sg in (1, -1):
            hip = np.array([sg * 0.07 * u * b, self.PELVIS[1] + 0.02 * u, hip_z + 0.03 * u])
            knee = np.array([sg * 0.09 * u * b, self.C[1] - 0.06 * u, hip_z - 0.04 * u])
            ankle = np.array([sg * 0.085 * u, self.C[1] + 0.05 * u, 0.16 * u * lg])
            foot = np.array([sg * 0.085 * u, self.C[1] - 0.0 * u, 0.025 * u])
            self.LEG[sg] = (hip, knee, ankle, foot)
        if self.insect_legs:                                       # spindly legs: knees up and out beside the body, a hooked claw down
            for sg in (1, -1):
                hip = np.array([sg * 0.05 * u * b, self.C[1] + 0.02 * u, self.C[2] - 0.6 * self.BODY_R[2]])
                knee = np.array([sg * 0.2 * u, self.C[1] - 0.01 * u, self.C[2] + 0.06 * u])
                ankle = np.array([sg * 0.27 * u, self.C[1] + 0.02 * u, 0.07 * u])
                foot = np.array([sg * 0.28 * u, self.C[1] - 0.01 * u, 0.02 * u])
                self.LEG[sg] = (hip, knee, ankle, foot)
        # wings: half spread and drooped
        f = self.wing_fold; sp = self.span * u
        sh = self.C + self.AX * 0.12 * u + np.array([0.11 * u * b, 0, 0.08 * u])
        el = sh + np.array([0.16 * sp * (1 - 0.3 * f), 0.05 * sp * (0.6 + f), 0.01 * sp])
        wr = el + np.array([0.16 * sp * (1 - 0.55 * f), -0.03 * sp + 0.12 * sp * f, -0.015 * sp])
        tip = wr + np.array([0.16 * sp * (1 - 0.6 * f), 0.03 * sp + 0.14 * sp * f, -0.03 * sp])
        self.WING = (sh, el, wr, tip)
        if self.titan:
            self._titan_points()

    def _titan_points(self):
        """A kaiju on the theropod skeleton: the neck reaches forward, not up; pillar legs set wide under the body; short arms
        (the wing chain) hang down and forward from the shoulders; the tail sags to the ground."""
        u, b = self.u, self.bulk
        hip_z = 0.38 * u * self.legs
        nk = self.neck
        self.N1 = self.N0 + np.array([0, -0.07, 0.05]) * u * nk
        self.N2 = self.N1 + np.array([0, -0.06, 0.02]) * u * nk
        self.HF = unit(np.array([0, -1.0, -0.18]))
        self.HC = self.N2 + np.array([0, -0.03 * u, self.HR * 0.35])
        if self.tail_len:
            tp = [self.TAIL0]
            drop = self.TAIL0[2] - 0.1 * u
            for i in range(self.tail_bones):
                t = (i + 1) / self.tail_bones
                tp.append(self.TAIL0 + np.array([0, self.tail_len * u * t, -drop * (0.55 * t + 0.45 * t * t)]))
            self.TAILS = np.array(tp); self.TAIL1 = self.TAILS[-1]
        self.LEG = {}
        for sg in (1, -1):
            x = sg * 0.11 * u * b
            hip = np.array([x * 0.8, self.PELVIS[1], hip_z + 0.02 * u])
            knee = np.array([x, self.C[1] - 0.06 * u, hip_z * 0.55])
            ankle = np.array([x, self.C[1] + 0.03 * u, 0.08 * u])
            foot = np.array([x, self.C[1] - 0.05 * u, 0.03 * u])
            self.LEG[sg] = (hip, knee, ankle, foot)
        sh = self.C + self.AX * 0.26 * u + np.array([0.09 * u * b, 0, -0.04 * u])
        el = sh + np.array([0.06, -0.05, -0.17]) * u
        wr = el + np.array([-0.015, -0.15, -0.01]) * u
        tip = wr + np.array([-0.01, -0.07, -0.04]) * u
        self.WING = (sh, el, wr, tip)

    def _titan_limbs(self, sg, side):
        """Pillar legs (a massive thigh, a thick column shin, a broad sole and three fat toes) and a short heavy arm."""
        s, u, st = self.S, self.u, self.stout
        hip, knee, ankle, foot = self.LEG[sg]
        s.add(ellipsoid((hip + knee) / 2 + np.array([sg * 0.02 * u, 0, 0]), np.array([0.12, 0.15, 0.19]) * u * st), 0.06 * u, f"thigh_{side}", 0.14 * u)
        s.add(cone(knee, ankle, 0.1 * u * st, 0.082 * u * st), 0.05 * u, f"shin_{side}", 0.1 * u)
        s.add(ellipsoid(foot + np.array([0, -0.01 * u, 0.012 * u]), np.array([0.1, 0.13, 0.045]) * u * st), 0.04 * u, f"foot_{side}", 0.08 * u)
        for ang in (-30, 0, 30):
            d = np.array([math.sin(math.radians(ang)) * sg, -math.cos(math.radians(ang)), 0.0])
            t0 = foot + d * 0.05 * u + np.array([0, 0, 0.008 * u])
            t1 = foot + d * 0.15 * u * self.feet + np.array([0, 0, 0.0])
            s.add(cone(t0, t1, 0.042 * u * st, 0.03 * u * st), 0.03 * u, f"toe_{side}", 0.04 * u)
        m = MIR if sg < 0 else np.ones(3)
        sh, el, wr, tip = [w * m for w in self.WING]
        s.add(cone(sh, el, 0.09 * u, 0.068 * u), 0.04 * u, f"wing_{side}_01", 0.08 * u)
        s.add(cone(el, wr, 0.068 * u, 0.052 * u), 0.03 * u, f"wing_{side}_02", 0.06 * u)
        s.add(cone(wr, tip, 0.052 * u, 0.04 * u), 0.02 * u, f"wing_{side}_03", 0.045 * u)

    def _titan_claws(self, arm, talon):
        """Hooked claws on each toe and three on each hand."""
        u = self.u
        p = Part(f"{self.prefix}_Claws")
        for sg, side in ((1, "l"), (-1, "r")):
            hip, knee, ankle, foot = self.LEG[sg]
            for ang in (-30, 0, 30):
                d = np.array([math.sin(math.radians(ang)) * sg, -math.cos(math.radians(ang)), 0.0])
                a = foot + d * (0.15 * u * self.feet + 0.01 * u) + np.array([0, 0, 0.012 * u])
                path = K.smooth_path([a, a + d * 0.045 * u + np.array([0, 0, 0.004 * u]), a + d * 0.075 * u - np.array([0, 0, 0.028 * u])], 10)
                p.add(K.tube(path, np.linspace(0.026, 0.002, 10) * u, 10), talon, bone=f"toe_{side}")
            m = MIR if sg < 0 else np.ones(3)
            sh, el, wr, tip = [w * m for w in self.WING]
            fw = unit(tip - wr)
            sd = unit(np.cross(fw, np.array([0, 0, 1.0])))
            for k in (-1, 0, 1):
                d = unit(fw + sd * 0.35 * k)
                a = tip + d * 0.02 * u
                path = K.smooth_path([a, a + d * 0.04 * u, a + d * 0.07 * u - np.array([0, 0, 0.035 * u])], 10)
                p.add(K.tube(path, np.linspace(0.018, 0.0015, 10) * u, 10), talon, bone=f"wing_{side}_03")
        p.object(arm, sharp=50)

    def bones(self):
        u = self.u
        B = [("root", None, (0, 0, 0), (0, -0.2 * u, 0), (0, 0, 1), False),
             ("pelvis", "root", tuple(self.PELVIS - self.AX * 0.05 * u), tuple(self.C), (0, 0, 1), True),
             ("spine", "pelvis", tuple(self.C), tuple(self.CHEST), (0, 0, 1), True),
             ("chest", "spine", tuple(self.CHEST), tuple(self.N0), (0, 0, 1), True),
             ("neck_01", "chest", tuple(self.N0), tuple(self.N1), (0, -1, 0), True),
             ("neck_02", "neck_01", tuple(self.N1), tuple(self.N2), (0, -1, 0), True),
             ("head", "neck_02", tuple(self.N2), tuple(self.HC + self.HF * self.HR * 1.6), (0, 0, 1), True),
             ] + ([("tail_01", "pelvis", tuple(self.TAIL0), tuple(self.TAIL1), (0, 0, 1), True)] if not self.tail_len else
                  [(f"tail_{i + 1:02d}", "pelvis" if i == 0 else f"tail_{i:02d}", tuple(self.TAILS[i]), tuple(self.TAILS[i + 1]), (0, 0, 1), True)
                   for i in range(self.tail_bones)])
        for sg, side in ((1, "l"), (-1, "r")):
            m = MIR if sg < 0 else np.ones(3)
            sh, el, wr, tip = self.WING
            par = "chest"
            for k, (a, b) in enumerate(((sh, el), (el, wr), (wr, tip))):
                nm = f"wing_{side}_{k + 1:02d}"
                B.append((nm, par, tuple(a * m), tuple(b * m), (0, 0, 1), True)); par = nm
            hip, knee, ankle, foot = self.LEG[sg]
            toe = foot + np.array([0, -0.09 * u * self.feet, -0.01 * u])
            B += [(f"thigh_{side}", "pelvis", tuple(hip), tuple(knee), (0, -1, 0), True),
                  (f"shin_{side}", f"thigh_{side}", tuple(knee), tuple(ankle), (0, -1, 0), True),
                  (f"foot_{side}", f"shin_{side}", tuple(ankle), tuple(foot), (0, -1, 0), True),
                  (f"toe_{side}", f"foot_{side}", tuple(foot), tuple(toe), (0, 0, 1), True)]
        return B

    def _shape(self):
        s, u = self.S, self.u
        Rb = np.stack([np.array([1.0, 0, 0]), -self.AX, unit(np.cross(np.array([1.0, 0, 0]), -self.AX))], 1)
        s.add(ellipsoid(self.C, self.BODY_R, Rb), 0.04 * u, "spine", 0.15 * u)
        s.add(ellipsoid(self.CHEST + np.array([0, -0.02, -0.02]) * u, self.BODY_R * np.array([1.05, 0.6, 0.95]), Rb), 0.06 * u, "chest", 0.15 * u)   # breast
        s.add(ellipsoid(self.PELVIS, self.BODY_R * np.array([0.85, 0.55, 0.8]), Rb), 0.05 * u, "pelvis", 0.12 * u)
        nr = 0.06 * u * self.bulk
        s.add(cone(self.N0, self.N1, nr * 1.15, nr * 0.95), 0.03 * u, "neck_01", nr)
        s.add(cone(self.N1, self.N2, nr * 0.95, nr * 0.85), 0.03 * u, "neck_02", nr)
        s.add(sphere(self.HC, self.HR), 0.03 * u, "head", self.HR)
        if self.bat:                                            # a short muzzle pushed forward and down, a mouth line
            Hd, f = self.HR * self.bat, self.HF
            Rj = np.stack([np.array([1.0, 0, 0]), f, unit(np.cross(np.array([1.0, 0, 0]), f))], 1)
            self.MUZ = self.HC + f * self.HR * 0.72 + np.array([0, 0, -0.16 * self.HR])
            s.add(ellipsoid(self.MUZ, np.array((0.52, 0.62, 0.46)) * Hd, Rj), 0.25 * self.HR, "head", self.HR)
            s.cut(ellipsoid(self.MUZ + f * 0.3 * Hd + np.array([0, 0, -0.2 * Hd]), np.array((0.42, 0.45, 0.035)) * Hd, Rj), 0.02 * self.HR)
            self.MUZ_TIP = self.MUZ + f * 0.6 * Hd
        if self.bat_ears and not self.bat:                      # tall thin bat ears
            for sg in (1, -1):
                b0 = self.HC + np.array([sg * 0.5, 0.1, 0.6]) * self.HR
                s.add(cone(b0, b0 + np.array([sg * 0.6, 0.1, 1.6]) * self.HR * self.bat_ears, 0.4 * self.HR, 0.06 * self.HR), 0.1 * self.HR, "head", self.HR)
        if self.facing:                                         # an owl's broad flat face
            s.add(ellipsoid(self.HC + np.array([0, -0.2, -0.05]) * self.HR, np.array((1.25, 0.8, 1.05)) * self.HR), 0.04 * u, "head", self.HR)
            for sg in (1, -1):
                s.cut(sphere(self.HC + np.array([sg * 0.45, -1.35, 0.05]) * self.HR, 0.62 * self.HR), 0.12 * self.HR)
        if self.tail_len:
            r0 = self.BODY_R[0] * 0.75
            for i in range(self.tail_bones):
                t0, t1 = i / self.tail_bones, (i + 1) / self.tail_bones
                s.add(cone(self.TAILS[i], self.TAILS[i + 1], r0 * (1 - 0.85 * t0) + 0.01 * u, r0 * (1 - 0.85 * t1) + 0.008 * u), 0.04 * u, f"tail_{i + 1:02d}", 0.08 * u)
        else:
            s.add(cone(self.TAIL0, self.TAIL0 - (self.TAIL0 - self.TAIL1) * 0.3, 0.06 * u, 0.04 * u), 0.03 * u, "tail_01", 0.05 * u)
        if self.jaw:                                               # a long deep skull and a lower jaw, the mouth line cut between
            Hd = self.HR
            f = self.HF; up = np.array([0, 0, 1.0])
            Rj = np.stack([np.array([1.0, 0, 0]), f, unit(np.cross(np.array([1.0, 0, 0]), f))], 1)
            s.add(ellipsoid(self.HC + f * Hd * 0.9 * self.jaw, np.array((0.75, 1.6 * self.jaw, 0.85)) * Hd, Rj), 0.1 * Hd, "head", Hd)
            s.add(ellipsoid(self.HC + f * Hd * 0.8 * self.jaw - up * Hd * 0.75, np.array((0.65, 1.45 * self.jaw, 0.4)) * Hd, Rj), 0.1 * Hd, "head", Hd)
            s.cut(ellipsoid(self.HC + f * Hd * 1.3 * self.jaw - up * Hd * 0.42, np.array((0.8, 1.5 * self.jaw, 0.05)) * Hd, Rj), 0.02 * Hd)
            self.JAW_TIP = self.HC + f * Hd * 2.45 * self.jaw
        for sg, side in ((1, "l"), (-1, "r")):
            if self.titan:
                self._titan_limbs(sg, side)
                continue
            hip, knee, ankle, foot = self.LEG[sg]
            bare_arms = self.membrane and (self.bat or self.insect_legs)
            if self.insect_legs:                                    # the legs are their own meshes (_insect_legs): only the wing root here
                m = MIR if sg < 0 else np.ones(3)
                sh, el, wr, tip = [w * m for w in self.WING]
                s.add(cone(sh, sh + (el - sh) * 0.35, 0.03 * u, 0.022 * u), 0.02 * u, f"wing_{side}_01", 0.03 * u)
                continue
            s.add(cone(knee, ankle, 0.05 * u * self.bulk * (1 + 0.4 * self.trousers), 0.025 * u), 0.03 * u, f"shin_{side}", 0.04 * u)    # drumstick
            if self.scaly:                                          # a theropod's drumstick thigh, a muscled shin, a stout tarsus
                s.add(ellipsoid((hip + knee) / 2 + np.array([sg * 0.02 * u, 0, 0]), (0.07 * u * self.bulk, 0.11 * u, 0.13 * u)), 0.05 * u, f"thigh_{side}", 0.1 * u)
                st = self.stout
                s.add(cone(knee, ankle, 0.065 * u * self.bulk * st, 0.035 * u * st), 0.04 * u, f"shin_{side}", 0.06 * u)
                s.add(cone(ankle, foot, 0.032 * u * st, 0.026 * u * st), 0.02 * u, f"foot_{side}", 0.04 * u)
            s.add(cone(ankle, foot, 0.017 * u, 0.016 * u), 0.008 * u, f"foot_{side}", 0.02 * u)
            m = MIR if sg < 0 else np.ones(3)
            sh, el, wr, tip = [w * m for w in self.WING]
            r0 = 0.035 * u
            if bare_arms:                                           # a furred shoulder; the bat_wings arm bones carry on bare
                s.add(cone(sh, sh + (el - sh) * 0.4, r0, r0 * 0.75), 0.02 * u, f"wing_{side}_01", r0)
                continue
            s.add(cone(sh, el, r0, r0 * 0.75), 0.02 * u, f"wing_{side}_01", r0)
            s.add(cone(el, wr, r0 * 0.7, r0 * 0.5), 0.015 * u, f"wing_{side}_02", r0)
            s.add(cone(wr, tip, r0 * 0.5, r0 * 0.2), 0.01 * u, f"wing_{side}_03", r0)
            if not self.scaly:
                s.add(ellipsoid((sh + el) / 2 + np.array([0, 0.03, -0.01]) * u, ((el - sh)[0] * 0.5 + 0.03 * u, 0.07 * u, 0.03 * u)), 0.03 * u, f"wing_{side}_01", r0)   # the patagium
        self.EYES = []
        for sg in (1, -1):
            look = unit(np.array([sg * (0.9 - 0.75 * self.facing), -0.4 - 0.9 * self.facing, 0.05]))
            er = 0.28 * self.HR * self.eyes * (1 + 0.35 * self.facing)
            c = s.trace(self.HC + np.array([sg * 0.3, -0.3, 0.12]) * self.HR, look, 2 * self.HR) - look * er * 0.5
            s.cut(sphere(c, er * 1.05), 0.01 * u)
            self.EYES.append((c, look, er))

    # ------------------------------------------------------------ regions
    def bare(self, P):
        """Bare skin: the legs below the trousers, a vulture's head and neck."""
        legs = np.zeros(len(P), K.F)
        for sg in (1, -1):
            hip, knee, ankle, foot = self.LEG[sg]
            legs = np.maximum(legs, sstep(ankle[2] + 0.03 * self.u, ankle[2] - 0.01 * self.u, P[:, 2]) * sstep(0.08 * self.u, 0.03 * self.u, np.abs(np.abs(P[:, 0]) - abs(foot[0]))))
        head = sstep(self.N0[2] + 0.02 * self.u, self.N1[2], P[:, 2]) * self.bare_head
        return np.clip(np.maximum(legs, head), 0, 1)

    def feather_len(self, P):
        L = (1.0 - self.bare(P)) * (1.0 - 0.5 * sstep(self.HR * 1.4, self.HR * 0.6, np.linalg.norm(P - A(self.HC), axis=1)))
        if self.bat or self.proboscis:                          # a short-furred face so the eyes, snout and needle show
            dP = P - A(self.HC)
            front = sstep(-0.15 * self.HR, 0.45 * self.HR, dP @ A(self.HF)) * sstep(2.2 * self.HR, 1.3 * self.HR, np.linalg.norm(dP, axis=1))
            L = L * (1.0 - 0.85 * front)
        return L

    def weights(self, V):
        w = self.S.weights(V.astype(K.F), 0.12)
        for bn in w:
            if bn.endswith("_l"):
                w[bn][V[:, 0] < -0.01 * self.u] = 0.0
            elif bn.endswith("_r"):
                w[bn][V[:, 0] > 0.01 * self.u] = 0.0
        tot = sum(w.values()) + 1e-12
        return {b: v / tot for b, v in w.items()}

    def box(self):
        sh, el, wr, tip = self.WING
        P = np.array([tip, tip * MIR, self.HC + self.HR * 2, self.HC - self.HR * 2, self.TAIL1, self.C + self.BODY_R, self.C - self.BODY_R,
                      getattr(self, "JAW_TIP", self.HC) + self.HR * 2, getattr(self, "JAW_TIP", self.HC) - self.HR * 2])
        pad = 0.08 * self.u
        lo = P.min(0) - pad; hi = P.max(0) + pad; lo[2] = -0.02 * self.u
        if self.titan:                                             # the pillar legs and feet reach wider than the body
            reach = max(abs(self.LEG[1][3][0]), abs(self.WING[1][0])) + 0.22 * self.u
            lo[0] = min(lo[0], -reach); hi[0] = max(hi[0], reach)
            lo[1] = min(lo[1], self.LEG[1][3][1] - 0.35 * self.u)
        return lo, hi

    # ------------------------------------------------------------ making it
    def build(self, arm, M, tone=None, accent=None):
        import time
        t0 = time.time()
        u = self.u
        if self.scaly:
            return self._build_scaly(arm, M, tone, t0)
        fl = [((0, 1.0, -0.35), None)]
        fur = K.Fur(self.S, self.feather * u, self.feather_cell * u, 2.0, fl, self.feather_len, soft=2.0,
                    feathers=None if self.furry else (lambda P: np.ones(len(P), K.F)), feather_cell=self.feather_cell * u)
        lo, hi = self.box()
        h = u * (0.01 if self.fast else 0.0042)
        V, Q = fur.mesh(lo, hi, h, band=8)
        Nn = K.vertex_normals(V, Q)
        Vf = V.astype(K.F)
        attrs = {"tone": np.clip(tone(V, Nn) if tone else np.full(len(V), 0.5), 0, 1), "groove": (1 - fur.clump(Vf)) * self.feather_len(Vf),
                 "bare": self.bare(Vf), "accent": np.clip(accent(V, Nn), 0, 1) if accent else np.zeros(len(V))}
        body = Part(f"{self.prefix}_Body").add((V, Q), M["body"], weights=self.weights(V), attrs=attrs).object(arm)
        env = K.Fur(self.S, self.feather * u, self.feather_cell * u, 2.0, fl, self.feather_len, soft=2.0, envelope=True)
        EV, EQ = env.mesh(lo, hi, h * 1.6, band=8)
        K.game_proxy(body, Part(f"{self.prefix}_Body_GameProxy").add((EV, EQ), M["body"], weights=self.weights(EV)).object(arm))
        print("  body", len(V), "verts", round(time.time() - t0, 1), "s", flush=True)
        if self.membrane:
            self._membrane_wings(arm, M)
        else:
            self._wings(arm, M["feather"])
        if not self.tail_len and not self.membrane:
            self._tail(arm, M["feather"])
        if self.beak != "none" and not self.proboscis:
            self._beak(arm, M["beak"])
        if self.proboscis:
            self._proboscis(arm, M["beak"])
        if self.bat:
            self._bat_face(arm, M)
        if self.insect_legs:
            self._insect_legs(arm, M.get("leg", M["scale"]), M["talon"])
        else:
            self._feet(arm, M["scale"], M["talon"])
        p = Part(f"{self.prefix}_Eyes")
        for c, look, er in self.EYES:
            tt = np.linspace(0, np.pi, 18)[1:-1]
            EV, EF = K.lathe(np.stack([np.sin(tt) * er, np.cos(tt) * er], 1)[::-1], 22)
            EV[-2] = (0, 0, -er); EV[-1] = (0, 0, er)
            p.add((K.xf(EV, K.frame(c, look, (0, 0, 1))), EF), M["eye"], bone="head", attrs={"eye": np.arccos(np.clip(EV[:, 2] / er, -1, 1))})
        p.object(arm)
        if self.ear_tufts or self.crest:
            p = Part(f"{self.prefix}_Tufts")
            for sg in (1, -1):
                if self.ear_tufts:
                    for k in range(3):
                        root = self.HC + np.array([sg * (0.45 + 0.1 * k), -0.2 + 0.15 * k, 0.75]) * self.HR
                        d = unit(np.array([sg * 0.35, 0.2, 1.0]))
                        V2, F2, al, ac = feather(root, d, unit(np.cross(d, (0, 1.0, 0))), 0.9 * self.HR * self.ear_tufts * (1 - 0.15 * k), 0.12 * self.HR)
                        p.add((V2, F2), M["feather"], bone="head", attrs={"along": al, "across": ac})
            if self.crest:
                for k in range(5):
                    root = self.HC + np.array([0, 0.1 + 0.2 * k, 0.85 - 0.1 * k]) * self.HR
                    d = unit(np.array([0, 1.0, 0.5]))
                    V2, F2, al, ac = feather(root, d, np.array([1.0, 0, 0]), self.HR * self.crest * (1.1 - 0.12 * k), 0.15 * self.HR)
                    p.add((V2, F2), M["feather"], bone="head", attrs={"along": al, "across": ac})
            p.object(arm)
        print("  wings, tail, beak, feet", round(time.time() - t0, 1), "s", flush=True)

    def _proboscis(self, arm, mat):
        """A stirge's needle: a fleshy base out of the face, a long straight shaft drooping a little, a sharp tip."""
        H, f = self.HR, self.HF
        base = self.HC + f * H * 0.7 + np.array([0, 0, -0.12 * H])
        L = self.proboscis * H
        pts = [base, base + f * 0.25 * L, base + f * 0.7 * L + np.array([0, 0, -0.04 * L]), base + f * L + np.array([0, 0, -0.1 * L])]
        path = K.smooth_path(pts, 24)
        rr = np.interp(np.linspace(0, 1, 24), [0, 0.12, 0.3, 0.85, 1.0], np.array([0.3, 0.13, 0.075, 0.05, 0.006]) * H)
        Part(f"{self.prefix}_Proboscis").add(K.tube(path, rr, 10), mat, bone="head").object(arm, sharp=50)

    def _bat_face(self, arm, M):
        """Membranous ears (cupped sheets opening forward), a bare nose pad and two fangs below the muzzle."""
        H, f, u = self.HR, self.HF, self.u
        p = Part(f"{self.prefix}_Face")
        ear = M.get("membrane", M["body"])
        for sg in (1, -1):
            b0 = self.HC + np.array([sg * 0.5, 0.12, 0.55]) * H
            d = unit(np.array([sg * 0.42, 0.12, 1.0]))
            wd = unit(np.cross(d, np.array([0, 1.0, 0]))) * sg
            Hh = 1.75 * H * max(self.bat_ears, 0.3)
            nu, nv = 12, 9
            G = np.zeros((nu, nv, 3))
            for i, t in enumerate(np.linspace(0, 1, nu)):
                w = 0.62 * H * max(self.bat_ears, 0.3) * (1 - t) ** 0.65 * (0.75 + 0.25 * math.sin(math.pi * min(1, t * 1.6)))
                for j, v in enumerate(np.linspace(-1, 1, nv)):
                    G[i, j] = b0 + d * t * Hh + wd * v * w + np.array([0, 1.0, 0]) * 0.28 * H * (1 - v * v) * (1 - 0.6 * t) - d * 0.1 * H * v * v
            V, Fs = K.sheet(G, 0.035 * H, flip=sg < 0)
            p.add((V, Fs), ear, bone="head", attrs={"along": np.full(len(V), 0.5)})
        tip = self.MUZ_TIP
        p.add(K.ball(tip - f * 0.04 * H + np.array([0, 0, 0.04 * H]), 0.17 * H * self.bat, 14, squash=(1.25, 0.8, 0.85)), M["beak"], bone="head")
        teeth = M.get("teeth", M["talon"])
        for sg in (1, -1):
            r0 = tip - f * 0.28 * H * self.bat + np.array([sg * 0.17 * H * self.bat, 0, -0.18 * H * self.bat])
            p.add(K.tube(np.array([r0 + np.array([0, 0, 0.05 * H]), r0, r0 + np.array([0, 0, -0.28 * H]) + f * 0.04 * H]), np.array([0.07, 0.06, 0.006]) * H, 8),
                  teeth, bone="head")
        p.object(arm, sharp=50)

    def _insect_legs(self, arm, mat, claw):
        """Thin jointed legs: the rigged pair on thigh/shin/foot/toe ending in a hooked claw on the floor, and the other pairs
        folded under the chest and belly (knees up beside the body, claws tucked forward), riding chest and spine."""
        u = self.u
        p = Part(f"{self.prefix}_Legs")
        r = 0.016 * u
        for sg, side in ((1, "l"), (-1, "r")):
            hip, knee, ankle, foot = self.LEG[sg]
            toe = foot + np.array([0, -0.09 * u * self.feet, -0.01 * u])
            segs = [(hip, knee, f"thigh_{side}", 1.0, 0.8), (knee, ankle, f"shin_{side}", 0.8, 0.55), (ankle, foot, f"foot_{side}", 0.55, 0.45),
                    (foot, toe, f"toe_{side}", 0.45, 0.3)]
            for a, b, bn, ra, rb in segs:
                p.add(K.tube(np.array([a, (a + b) / 2, b]), np.array([ra, (ra + rb) / 2 * 1.15, rb]) * r, 8), mat, bone=bn)
                p.add(K.ball(b, rb * r * 1.25, 10), mat, bone=bn)
            c0 = toe
            p.add(K.tube(K.smooth_path([c0, c0 + np.array([0, -0.025, 0.005]) * u, c0 + np.array([0, -0.04, -0.012]) * u], 8),
                         np.linspace(0.3, 0.03, 8) * r, 8), claw, bone=f"toe_{side}")
            for k in range(1, self.insect_legs):                       # folded pairs, forward ones on the chest
                y = self.C[1] - (0.08 * k - 0.04) * u
                bn = "chest" if k == self.insect_legs - 1 else "spine"
                h0 = np.array([sg * 0.05 * u, y, self.C[2] - 0.7 * self.BODY_R[2] + 0.01 * u * k])
                kn = h0 + np.array([sg * 0.12, -0.02, 0.09]) * u
                an = kn + np.array([sg * 0.05, -0.06 * k, -0.2]) * u
                ft = an + np.array([-sg * 0.01, -0.04, -0.03]) * u
                path = K.smooth_path([h0, kn, an, ft], 20)
                p.add(K.tube(path, np.interp(np.linspace(0, 1, 20), [0, 0.33, 0.66, 1], np.array([0.85, 0.7, 0.5, 0.15]) * r), 8), mat, bone=bn)
                p.add(K.ball(kn, 0.8 * r, 10), mat, bone=bn)
        p.object(arm, sharp=50)

    def _membrane_wings(self, arm, M):
        """Bat-style wings on the bird skeleton via tools/build/wings.bat_wings (an adapter for its Quad-shaped arguments)."""
        import wings as WG
        sh, el, wr, tip = self.WING
        W = {"root": sh, "elbow": el, "wrist": wr, "hand": wr + (tip - wr) * 0.12, "tip": wr + unit(np.array([1.0, -0.12, 0.1])) * 0.42 * self.span * self.u,
             "span": self.span * self.u, "fold": self.wing_fold}

        class _Q:
            pass
        q = _Q(); q.prefix = self.prefix; q.u = self.u; q.Yh = self.PELVIS[1]; q.height = self.C[2] + 0.12 * self.u
        WG.bat_wings(q, arm, W, M.get("wingbone", M["body"]), M["membrane"], three=True, finger_len=0.42 * self.span * self.u)

    def _build_scaly(self, arm, M, tone, t0):
        import time
        u = self.u
        lo, hi = self.box()
        V, Q = self.S.mesh(lo, hi, u * (0.008 if self.fast else 0.0032), band=8)
        Nn = K.vertex_normals(V, Q)
        belly = sstep(-0.1, -0.6, Nn[:, 2])
        tn = np.clip(tone(V, Nn), 0, 1) if tone else np.clip(0.62 - 0.45 * belly, 0, 1)
        Part(f"{self.prefix}_Body").add((V, Q), M["body"], weights=self.weights(V),
                                        attrs={"tone": tn, "belly": belly, "bare": np.zeros(len(V)), "accent": np.zeros(len(V))}).object(arm)
        print("  body", len(V), "verts", round(time.time() - t0, 1), "s", flush=True)
        self._feet(arm, M["scale"], M["talon"])
        if self.membrane:
            self._membrane_wings(arm, M)
        if self.beak != "none" and not self.jaw:
            self._beak(arm, M["beak"])
        p = Part(f"{self.prefix}_Eyes")
        for c, look, er in self.EYES:
            tt = np.linspace(0, np.pi, 18)[1:-1]
            EV, EF = K.lathe(np.stack([np.sin(tt) * er, np.cos(tt) * er], 1)[::-1], 22)
            EV[-2] = (0, 0, -er); EV[-1] = (0, 0, er)
            p.add((K.xf(EV, K.frame(c, look, (0, 0, 1))), EF), M["eye"], bone="head", attrs={"eye": np.arccos(np.clip(EV[:, 2] / er, -1, 1))})
        p.object(arm)
        if self.teeth and self.jaw:
            p = Part(f"{self.prefix}_Teeth")
            Hd, f = self.HR, self.HF
            up = np.array([0, 0, 1.0])
            for jw in (1, -1):
                for sg in (1, -1):
                    for k in range(self.teeth):
                        t = (k + 0.5) / self.teeth
                        q = self.HC + f * Hd * (0.3 + 1.95 * t) * self.jaw - up * Hd * 0.42 + np.array([sg * Hd * (0.62 - 0.3 * t), 0, 0])
                        tl = Hd * (0.22 - 0.08 * t) * (1.0 if jw > 0 else 0.8)
                        p.add(K.tube(np.array([q + up * jw * 0.05 * Hd, q, q - up * jw * tl]), np.array([0.07, 0.055, 0.005]) * Hd, 6), M["teeth"], bone="head")
            p.object(arm)

    def _wings(self, arm, mat):
        u, sp = self.u, self.span * self.u
        p = Part(f"{self.prefix}_Wings")
        rng = np.random.default_rng(3)
        for sg, side in ((1, "l"), (-1, "r")):
            m = MIR if sg < 0 else np.ones(3)
            sh, el, wr, tip = [w * m for w in self.WING]
            back = np.array([0, 1.0, -0.12])
            rows = []
            hand = tip - wr
            for i in range(10):                                         # primaries fan from the hand
                t = i / 9.0
                root = wr + hand * (1.0 - 0.75 * t)
                d = unit(unit(hand) * (1.0 - 0.85 * t) + back * (0.15 + 0.9 * t) + np.array([0, 0, -0.06]))
                rows.append((root, d, (0.3 - 0.08 * t) * sp * 0.5 * self.chord, 0.07 * sp * 0.5, f"wing_{side}_03", 0.0))
            for i in range(12):                                         # secondaries along the forearm
                t = i / 11.0
                root = wr + (el - wr) * t
                d = unit(back + unit(hand) * (0.25 - 0.3 * t))
                rows.append((root, d, (0.24 - 0.03 * t) * sp * 0.5 * self.chord, 0.075 * sp * 0.5, f"wing_{side}_02", 0.0))
            for i in range(6):                                          # tertials at the elbow
                t = i / 5.0
                root = el + (sh - el) * t * 0.6
                rows.append((root, unit(back - unit(hand) * 0.3), (0.2 - 0.05 * t) * sp * 0.5 * self.chord, 0.075 * sp * 0.5, f"wing_{side}_01", 0.0))
            for i in range(18):                                         # greater coverts over them
                t = i / 17.0
                root = wr + hand * 0.45 + (sh - wr - hand * 0.45) * t
                d = unit(back + unit(hand) * (0.4 - 0.5 * t))
                bone = f"wing_{side}_03" if t < 0.15 else f"wing_{side}_02" if t < 0.65 else f"wing_{side}_01"
                rows.append((root + np.array([0, 0, 0.012 * u]), d, 0.11 * sp * 0.5 * self.chord, 0.06 * sp * 0.5, bone, 0.15))
            for i in range(16):                                         # lesser coverts on the leading edge
                t = i / 15.0
                root = (wr + hand * 0.2) + (sh - wr - hand * 0.2) * t
                bone = f"wing_{side}_03" if t < 0.1 else f"wing_{side}_02" if t < 0.6 else f"wing_{side}_01"
                rows.append((root + np.array([0, -0.01 * u, 0.02 * u]), unit(back + unit(hand) * 0.2), 0.06 * sp * 0.5, 0.03 * sp * 0.5, bone, 0.25))
            for kind_i, (root, d, L, w, bone, curl) in enumerate(rows):
                d = unit(d + rng.normal(0, 0.025, 3))
                sd = unit(np.cross((0, 0, 1.0), d)) * (1 if d[1] > 0 else -1)
                V, Fs, al, ac = feather(root, d, sd, L * rng.uniform(0.95, 1.05), w, curl=0.05 + curl)
                # feather() already winds outward on both sides (its up is forced to +z); reversing for sg<0 turned every -x feather inside out
                p.add((V, Fs), mat, bone=bone, attrs={"along": al, "across": ac})
        p.object(arm)

    def _tail(self, arm, mat):
        u = self.u
        p = Part(f"{self.prefix}_TailFan")
        d0 = unit(self.TAIL1 - self.TAIL0)
        for i in range(12):
            a = math.radians(-34 + 68 * i / 11)
            d = unit(K.rotz(math.degrees(a))[:3, :3] @ d0)
            root = self.TAIL0 + d0 * 0.03 * u + np.array([0, 0, 0.004 * u * (i % 2)])
            V, Fs, al, ac = feather(root, d, unit(np.cross((0, 0, 1.0), d)), 0.33 * u * self.tail * (1 - 0.15 * abs(i - 5.5) / 5.5), 0.045 * u, curl=0.04)
            p.add((V, Fs), mat, bone="tail_01", attrs={"along": al, "across": ac})
        p.object(arm)

    def _beak(self, arm, mat):
        H, hc, hf = self.HR, self.HC, self.HF
        p = Part(f"{self.prefix}_Beak")
        bs = self.beak_size
        base = hc + hf * H * (0.75 if not self.facing else 0.6) + np.array([0, 0, -0.05 * H])
        if self.beak == "hooked":
            pts = [base, base + hf * 0.5 * H * bs, base + hf * 0.85 * H * bs + np.array([0, 0, -0.15 * H * bs]), base + hf * 0.88 * H * bs + np.array([0, 0, -0.45 * H * bs])]
            r = [0.42, 0.3, 0.16, 0.03]
        elif self.beak == "owl":
            pts = [base, base + hf * 0.25 * H * bs + np.array([0, 0, -0.1 * H]), base + hf * 0.3 * H * bs + np.array([0, 0, -0.35 * H * bs])]
            r = [0.18, 0.12, 0.03]
        elif self.beak == "vulture":
            pts = [base, base + hf * 0.7 * H * bs, base + hf * 1.1 * H * bs + np.array([0, 0, -0.12 * H * bs]), base + hf * 1.12 * H * bs + np.array([0, 0, -0.38 * H * bs])]
            r = [0.3, 0.24, 0.14, 0.03]
        elif self.beak == "axe":
            pts = [base, base + hf * 0.8 * H * bs, base + hf * 1.4 * H * bs + np.array([0, 0, -0.2 * H * bs]), base + hf * 1.45 * H * bs + np.array([0, 0, -0.7 * H * bs])]
            r = [0.7, 0.6, 0.35, 0.05]
        elif self.beak == "needle":                                     # a stirge's proboscis
            pts = [base, base + hf * 0.8 * H * bs, base + hf * 1.8 * H * bs + np.array([0, 0, -0.15 * H])]
            r = [0.2, 0.08, 0.015]
        elif self.beak == "long":                                       # a pteranodon's long toothless bill
            pts = [base, base + hf * 1.2 * H * bs, base + hf * 2.6 * H * bs + np.array([0, 0, -0.1 * H])]
            r = [0.45, 0.25, 0.02]
        elif self.beak == "snout":                                      # a bat's short muzzle
            pts = [base, base + hf * 0.35 * H * bs, base + hf * 0.5 * H * bs]
            r = [0.4, 0.3, 0.18]
        else:                                                           # raven: straight and strong
            pts = [base, base + hf * 0.6 * H * bs, base + hf * 1.15 * H * bs + np.array([0, 0, -0.12 * H * bs])]
            r = [0.34, 0.22, 0.03]
        n = 20
        path = K.smooth_path(pts, n)
        rr = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(r)), np.array(r) * H)
        p.add(K.tube(path, rr, 14, up=(0, 0, 1), squash=0.75), mat, bone="head")
        p.object(arm, sharp=50)

    def _feet(self, arm, scale, talon):
        if self.titan:
            return self._titan_claws(arm, talon)
        u, ft = self.u, self.feet
        p = Part(f"{self.prefix}_Feet")
        for sg, side in ((1, "l"), (-1, "r")):
            hip, knee, ankle, foot = self.LEG[sg]
            for ang, L in ((-22, 0.09), (0, 0.11), (22, 0.09), (180, 0.06)):
                d = np.array([math.sin(math.radians(ang)) * sg, -math.cos(math.radians(ang)), 0.0])
                t0 = foot + d * 0.01 * u
                t1 = t0 + d * L * u * ft + np.array([0, 0, -0.012 * u])
                bone = f"toe_{side}" if ang != 180 else f"foot_{side}"
                p.add(K.tube(K.smooth_path([t0, (t0 + t1) / 2 + np.array([0, 0, 0.006 * u]), t1], 8), np.linspace(0.014, 0.009, 8) * u * ft, 10), scale, bone=bone)
                c1 = t1 + d * 0.045 * u * ft + np.array([0, 0, -0.012 * u])
                p.add(K.tube(K.smooth_path([t1, t1 + d * 0.035 * u * ft + np.array([0, 0, 0.006 * u]), c1], 8), np.linspace(0.009, 0.001, 8) * u * ft, 10), talon, bone=bone)
        p.object(arm, sharp=50)


def feather(root, d, side, L, w, curl=0.1, n=10):
    """A tapered feather blade on the plane of d and side: (V, faces, along, across)."""
    t = np.linspace(0, 1, n)[:, None]; v = np.linspace(-1, 1, 5)[None, :]
    up = unit(np.cross(d, side))
    if up[2] < 0:
        up = -up
    width = w * np.sqrt(np.clip(1 - t, 0, 1)) * (0.55 + 0.45 * np.sin(np.pi * np.clip(t * 1.25, 0, 1))) + 0.0015 * L
    G = (A(root)[None, None, :] + A(d)[None, None, :] * (t * L)[..., None] + A(side)[None, None, :] * (v * width)[..., None]
         + A(up)[None, None, :] * (-curl * L * t ** 2 + 0.08 * w * (1 - v ** 2))[..., None])
    G = np.broadcast_to(G, (n, 5, 3)).copy()
    V, Fs = K.sheet(G, max(0.0015, 0.04 * w))
    along = np.concatenate([np.repeat(np.linspace(0, 1, n), 5)] * 2)
    across = np.concatenate([np.tile(np.abs(np.linspace(-1, 1, 5)), n)] * 2)
    return V, Fs, along, across


def feather_mat(name, dark, light, rough=0.6, bars=0.0):
    """Flight feathers: `along` 0 root .. 1 tip ramps dark to light, a pale shaft (`across` near 0), vanes, optional bars."""
    m, nt, b = K._new(name); N = K.Nodes(nt)
    col = N.ramp(N.attr("along"), [(0.0, tuple(c * 1.3 for c in dark)), (0.6, dark), (0.95, light), (1.0, tuple(c * 0.7 for c in light))])
    rach = N.ramp(N.attr("across"), [(0.0, (1, 1, 1)), (0.07, (0, 0, 0))])
    col = N.mix(N.math("MULTIPLY", rach, 0.7), col, (0.5, 0.46, 0.4))
    if bars:
        bar = N.ramp(N.math("SINE", N.math("MULTIPLY", N.attr("along"), 40.0)), [(0.3, (0, 0, 0)), (0.6, (1, 1, 1))])
        col = N.mix(N.math("MULTIPLY", bar, bars), col, N.mix(1.0, col, (0.4, 0.4, 0.4), "MULTIPLY"))
    vane = N.node("ShaderNodeTexWave"); vane.inputs["Scale"].default_value = 60.0; vane.inputs["Distortion"].default_value = 1.5
    N.link(N.rest(), vane.inputs["Vector"])
    v = K._o(vane, "Factor", "Fac")
    col = N.mix(N.math("MULTIPLY", v, 0.2), col, N.mix(1.0, col, (0.6, 0.6, 0.6), "MULTIPLY"))
    N.link(N.grime(col, 0.25), b.inputs["Base Color"])
    K._set(b, rough=rough, sheen=0.12)
    b.inputs["Specular IOR Level"].default_value = 0.25           # matte plumage: full specular reads grey
    N.link(N.bump(N.math("ADD", v, N.math("MULTIPLY", rach, 1.5)), 0.35, 0.0015), b.inputs["Normal"])
    return m
