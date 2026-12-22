"""A human-shaped body for creatures built in code: one skin, one skeleton, any size and build.

    B = Body("Dra", height=2.3, bulk=1.3, shoulders=1.2, ...)     # see DEFAULTS
    arm = K.armature("Dra_Rig", B.bones() + extra)
    B.build(arm, skin_material, eye_material)                     # Dra_Body, Dra_Head, Dra_Hand_L/R

Everything is modelled at a reference size (about 1.8 m; metres, Z up, facing -Y, left is +X, A-pose) and scaled by
kit.SCALE when made, so gear is written against the same landmarks (B.J, B.HIP, B.arm_pt ...) whatever the height.
The whole body is one distance field (B.S); every piece is tagged with its bone, so skin weights come from the same
shapes, and clothing is the same field grown a little and clipped to a region (B.wear), so it moves with the skin.
Bone names (tools/ext_rig.py map_bones reads them): hips spine chest neck head, shoulder/upper_arm/forearm/hand,
five fingers x 3, thigh/shin/foot/toe, grip.L/R.
"""
import math
import numpy as np
import kit as K
from kit import A, Shape, Part, Offset, sphere, ellipsoid, cone, chain, torus, below, sstep, unit

MIR = np.array([-1.0, 1.0, 1.0])
ARM_DOWN = 40.0
RA = K.roty(ARM_DOWN)[:3, :3]                          # arm frame (x out along a level left arm, y back, z up) -> world
RAR = np.diag(MIR) @ RA
FINGER_NAMES = ("index", "middle", "ring", "pinky", "thumb")
DEFAULTS = dict(
    height=1.80,       # metres to the top of the skull, as finally made
    legs=1.0, arms=1.0, head=1.0, hands=1.0, feet=1.0,            # lengths / sizes against the reference
    shoulders=1.0, hips=1.0, waist=1.0, neck=1.0, bulk=1.0,       # widths; bulk thickens limbs and the trunk's depth
    belly=0.0, bust=0.0,
    jaw=1.0, chin=1.0, brow=1.0, nose=1.0, lips=1.0, mouth=1.0, cheek=1.0, ears="round", ear=1.0, eyes=1.0, snub=0.0,   # ears: round | point; snub 0..1 shortens and turns up the nose
    lid=12.0, lid_low=21.0,                                       # eyelids: degrees above / below the line of sight
    snout="", snout_len=1.0,     # an animal muzzle on the face: canine | bull | boar | cat | toad | beak | ape | reptile
    skeleton=0,                  # 1: bare bones (ribcage, pelvis, limb bones, a skull) instead of flesh
    legless=0,                   # 1: no legs; the body tapers from the hips into a whirling column (spirits, elementals, genies)
                                 # 2: a snake / fish tail instead of legs (nagas, merfolk): leg bones dropped, tail_01..N from the hips
    tail_len=2.4, tail_r=0.13, tail_segments=10, flukes=0.0,
    heads=(),                    # x offsets (reference m) of extra copies of the head and neck (an ettin: (-0.13, 0.13))
)


def finger_pts(base, direction, lengths, droop=8.0):
    pts = [np.asarray(base, float)]; d = unit(direction)
    for L in lengths:
        d = K.roty(droop)[:3, :3] @ d
        pts.append(pts[-1] + d * L)
    return pts


class Body:
    def __init__(self, prefix, fast=False, **kw):
        bad = set(kw) - set(DEFAULTS)
        assert not bad, f"unknown body settings {bad}"
        self.__dict__.update(DEFAULTS); self.__dict__.update(kw)
        self.prefix = prefix; self.fast = fast
        T = self.T = 0.93 * self.legs                              # height of the hip joints
        self.HIP = np.array([0.092 * self.hips, 0.005, T]); self.ANK = np.array([0.105, 0.025, 0.085])
        self.KNEE = np.array([0.10, -0.012, 0.085 + (T - 0.085) * 0.5])
        self.BALL = np.array([0.112, -0.12 * self.feet, 0.025]); self.TOE = np.array([0.116, -0.2 * self.feet, 0.022])
        self.J = np.array([0.182 * self.shoulders, 0.012, T + 0.505])          # left shoulder joint
        self.N0 = np.array([0, 0.018, T + 0.565]); self.N1 = np.array([0, -0.002, T + 0.655])
        self.HC = self.N1 + np.array([0, -0.022, 0.095 * self.head])           # middle of the skull
        self.UP = 0.285 * self.arms; self.FORE = 0.255 * self.arms; self.W = self.UP + self.FORE
        self.top = self.HC[2] + 0.112 * self.head
        K.SCALE = self.height / self.top
        W, hs = self.W, self.hands
        self.FINGERS = {
            "index": finger_pts((W + 0.092 * hs, -0.030 * hs, -0.002), (1, -0.10, 0), np.array((0.040, 0.025, 0.021)) * hs),
            "middle": finger_pts((W + 0.097 * hs, -0.010 * hs, 0.0), (1, -0.02, 0), np.array((0.044, 0.028, 0.022)) * hs),
            "ring": finger_pts((W + 0.093 * hs, 0.010 * hs, -0.002), (1, 0.06, 0), np.array((0.040, 0.026, 0.021)) * hs),
            "pinky": finger_pts((W + 0.084 * hs, 0.029 * hs, -0.005), (1, 0.14, 0), np.array((0.031, 0.020, 0.019)) * hs),
            "thumb": finger_pts((W + 0.030 * hs, -0.037 * hs, -0.008), (0.62, -0.78, -0.05), np.array((0.036, 0.030, 0.026)) * hs, droop=5.0)}
        self.FRAD = {k: np.array(v) * hs for k, v in {"index": (0.0092, 0.0086, 0.0080, 0.0066), "middle": (0.0094, 0.0088, 0.0082, 0.0068),
                     "ring": (0.0090, 0.0084, 0.0078, 0.0064), "pinky": (0.0082, 0.0076, 0.0070, 0.0058), "thumb": (0.0115, 0.0105, 0.0095, 0.0076)}.items()}
        self.S = Shape(); self.lipf = None
        self._torso(); self._legs(); self._arms(); self._head(); self._snout()
        if self.heads:
            self._more_heads()
        if self.skeleton:
            self._bones_only()
        if self.legless == 1:
            self._column()
        elif self.legless == 2:
            self._snake_tail()

    # ------------------------------------------------------------ places
    def arm_pt(self, p, side=1):
        """A point given along a level left arm (x from the shoulder, y back, z up) -> world, either side."""
        w = self.J + RA @ np.asarray(p, float)
        return w * (MIR if side < 0 else 1.0)

    def arm_R(self, side=1):
        return RA if side > 0 else RAR

    def hp(self, x, y, z):
        """A point in the head: x to his left, y back (the face is -y), z up, from the middle of the skull, unscaled."""
        return self.HC + np.array([x, y, z]) * self.head

    def surface(self, origin, direction, far=0.5, shape=None):
        return (shape or self.S).trace(origin, direction, far)

    def bones(self):
        B = self._bones()
        if self.legless == 2:
            B = [b for b in B if b[0].split(".")[0] not in ("thigh", "shin", "foot", "toe")]
            J = self.tail_points()[2]
            for i in range(self.tail_segments):
                B.append((f"tail_{i + 1:02d}", "hips" if i == 0 else f"tail_{i:02d}", tuple(J[i]), tuple(J[i + 1]), (0, 0, 1), True))
        return B

    def _bones(self):
        T, N0, N1 = self.T, self.N0, self.N1
        B = [("root", None, (0, 0, 0), (0, 0.3, 0), (0, 0, 1), False),
             ("hips", "root", (0, 0.01, T + 0.03), (0, 0.01, T + 0.15), (0, -1, 0), True),
             ("spine", "hips", (0, 0.01, T + 0.15), (0, 0.01, T + 0.29), (0, -1, 0), True),
             ("chest", "spine", (0, 0.01, T + 0.29), (0, 0.015, T + 0.56), (0, -1, 0), True),
             ("neck", "chest", N0, N1, (0, -1, 0), True),
             ("head", "neck", N1, N1 + (0, 0, 0.2 * self.head), (0, -1, 0), True)]
        W = self.W
        for S, sg in (("L", 1), ("R", -1)):
            m = MIR if sg < 0 else np.ones(3)
            up = (RA @ np.array([0, 0, 1.0])) * m
            B.append((f"shoulder.{S}", "chest", np.array([0.035, 0.005, T + 0.53]) * m, self.J * m, (0, 0, 1), True))
            pts = [self.arm_pt((x, 0, 0), sg) for x in (0, self.UP, W, W + 0.09 * self.hands)]
            for nm, par, a, b in ((f"upper_arm.{S}", f"shoulder.{S}", pts[0], pts[1]), (f"forearm.{S}", f"upper_arm.{S}", pts[1], pts[2]),
                                  (f"hand.{S}", f"forearm.{S}", pts[2], pts[3])):
                B.append((nm, par, a, b, up, True))
            for fg, fp in self.FINGERS.items():
                par = f"hand.{S}"
                for i in range(3):
                    B.append((f"{fg}.0{i + 1}.{S}", par, self.arm_pt(fp[i], sg), self.arm_pt(fp[i + 1], sg), up, True)); par = f"{fg}.0{i + 1}.{S}"
            g = self.arm_pt((W + 0.062 * self.hands, 0.0, -0.03 * self.hands), sg)   # palm; Y to the thumb, X along the arm (S.hold)
            B.append((f"grip.{S}", f"hand.{S}", g, g + np.array([0, -0.12, 0]), (RA @ np.array([0, 0, -1.0])) * m, False))
            B.append((f"thigh.{S}", "hips", self.HIP * m, self.KNEE * m, (0, -1, 0), True))
            B.append((f"shin.{S}", f"thigh.{S}", self.KNEE * m, self.ANK * m, (0, -1, 0), True))
            B.append((f"foot.{S}", f"shin.{S}", self.ANK * m, self.BALL * m, (0, 0, 1), True))
            B.append((f"toe.{S}", f"foot.{S}", self.BALL * m, self.TOE * m, (0, 0, 1), True))
        return B

    # ------------------------------------------------------------ the shape
    def _torso(self):
        s, T, b = self.S, self.T, self.bulk
        sh, hp, wa = self.shoulders, self.hips, self.waist
        bb = math.sqrt(b)
        s.add(ellipsoid((0, 0.015, T + 0.03), (0.142 * hp * bb, 0.105 * b, 0.115)), bone="hips", r=0.1)
        for sg in (1, -1):
            s.add(ellipsoid((sg * 0.068 * hp, 0.06, T - 0.005), (0.08 * bb, 0.084 * b, 0.097)), 0.03, "hips", 0.1)          # seat
        s.add(ellipsoid((0, 0.008, T + 0.17), (0.130 * wa * bb, 0.09 * wa * b, 0.125)), 0.05, "spine", 0.1)
        if self.belly:
            s.add(ellipsoid((0, -0.03 - 0.05 * self.belly, T + 0.15), (0.13 * wa * bb, 0.07 + 0.07 * self.belly, 0.13)), 0.05, "spine", 0.1)
        s.add(ellipsoid((0, 0.012, T + 0.36), (0.156 * sh * bb, 0.108 * b, 0.168)), 0.05, "chest", 0.1)                         # ribs
        for sg in (1, -1):
            s.add(ellipsoid((sg * 0.074 * sh, -0.062 * b, T + 0.43), (0.09 * sh, 0.036 * b, 0.056)), 0.035, "chest", 0.1)      # breast muscle
            s.add(ellipsoid((sg * 0.115 * sh, 0.03, T + 0.40), (0.058 * sh, 0.075 * b, 0.13)), 0.04, "chest", 0.1)             # the sides of the back, under the arms
            if self.bust:
                s.add(ellipsoid((sg * 0.068, -0.085 * b - 0.02 * self.bust, T + 0.385), np.array([0.058, 0.052, 0.056]) * (0.75 + 0.25 * self.bust)), 0.02, "chest", 0.1)
            s.add(ellipsoid((sg * 0.085 * sh, 0.072 * b, T + 0.39), (0.08 * sh, 0.05 * b, 0.125)), 0.04, "chest", 0.1)          # back
            s.add(cone((sg * 0.03, 0.03, T + 0.615), (sg * 0.125 * sh, 0.025, T + 0.535), 0.03 * bb, 0.036 * b), 0.035, "chest", 0.08)   # slope to the neck
            s.add(cone((sg * 0.05, 0.012, T + 0.525), (sg * (self.J[0] - 0.02), 0.012, T + 0.502), 0.05 * bb, 0.05 * b), 0.035, f"shoulder.{'L' if sg > 0 else 'R'}", 0.08)
        s.add(cone(self.N0 - (0, 0, 0.04), self.N1 + (0, 0, 0.025), 0.06 * self.neck, 0.054 * self.neck), 0.03, "neck", 0.06)

    def _legs(self):
        s, lg, ft = self.S, self.legs, self.feet
        b = 1 + (self.bulk - 1) * 0.6                                          # legs take less of the bulk than the trunk and arms
        bq = math.sqrt(b)
        for S, sg in (("L", 1), ("R", -1)):
            m = MIR if sg < 0 else np.ones(3)
            HIP, KNEE, ANK = self.HIP, self.KNEE, self.ANK
            s.add(cone(HIP * m, KNEE * m, 0.08 * b, 0.058 * b), 0.04, f"thigh.{S}", 0.08)
            s.add(ellipsoid(((HIP + KNEE) / 2 + (0.0, -0.02, 0.05 * lg)) * m, (0.064 * b, 0.078 * b, 0.17 * lg)), 0.04, f"thigh.{S}", 0.08)
            s.add(sphere((KNEE + (0, -0.02, 0.0)) * m, 0.05 * bq), 0.025, f"shin.{S}", 0.05)                                  # kneecap
            s.add(cone(KNEE * m, ANK * m, 0.054 * b, 0.036 * bq), 0.03, f"shin.{S}", 0.05)
            s.add(ellipsoid((KNEE + (0.002, 0.03, -0.12 * lg)) * m, (0.05 * b, 0.053 * b, 0.115 * lg)), 0.03, f"shin.{S}", 0.05)   # calf
            s.add(sphere(ANK * m, 0.04 * bq), 0.02, f"foot.{S}", 0.04)
            s.add(ellipsoid(np.array([0.108, -0.04 * ft, 0.045]) * m, (0.047 * ft, 0.105 * ft, 0.042)), 0.03, f"foot.{S}", 0.05)
            s.add(sphere(np.array([0.105, 0.045, 0.042]) * m, 0.04 * bq), 0.03, f"foot.{S}", 0.05)                             # heel
            s.add(ellipsoid(np.array([0.113, -0.155 * ft, 0.03]) * m, (0.049 * ft, 0.06 * ft, 0.028)), 0.025, f"toe.{S}", 0.04)
        s.cut(below(0.003), 0.006)

    def _arms(self):
        s, b, UP, FORE, W, hs = self.S, self.bulk, self.UP, self.FORE, self.W, self.hands
        bq = math.sqrt(b)
        for S, sg in (("L", 1), ("R", -1)):
            R = self.arm_R(sg)

            def ae(c, r, k, bone, rr, R=R, sg=sg, S=S):
                s.add(ellipsoid(self.arm_pt(c, sg), r, R), k, f"{bone}.{S}", rr)

            def ac(a, b_, ra, rb, k, bone, rr, sg=sg, S=S):
                s.add(cone(self.arm_pt(a, sg), self.arm_pt(b_, sg), ra, rb), k, f"{bone}.{S}", rr)
            ae((0.0, 0, 0.014), (0.078 * b, 0.062 * b, 0.066 * b), 0.04, "upper_arm", 0.07)                 # the cap of the shoulder
            ac((0, 0, 0), (UP, 0, 0), 0.05 * b, 0.04 * b, 0.02, "upper_arm", 0.06)
            ae((UP * 0.45, -0.006, 0.012), (UP * 0.33, 0.04 * b, 0.046 * b), 0.03, "upper_arm", 0.06)
            ae((UP * 0.5, 0.008, -0.014), (UP * 0.36, 0.038 * b, 0.04 * b), 0.03, "upper_arm", 0.06)
            s.add(sphere(self.arm_pt((UP, 0.008, 0), sg), 0.039 * b), 0.02, f"upper_arm.{S}", 0.05)             # elbow
            ac((UP, 0, 0), (W, 0, 0), 0.04 * b, 0.027 * bq, 0.02, "forearm", 0.045)
            ae((UP + FORE * 0.32, 0, 0.004), (FORE * 0.34, 0.039 * b, 0.044 * b), 0.03, "forearm", 0.045)
            ae((W + 0.05 * hs, 0, -0.002), (0.054 * hs, 0.044 * hs, 0.0165 * hs), 0.02, "hand", 0.03)           # palm, flat, facing down
            ae((W + 0.04 * hs, -0.027 * hs, -0.012 * hs), (0.033 * hs, 0.02 * hs, 0.017 * hs), 0.012, "hand", 0.03)   # ball of the thumb
            for fg, pts in self.FINGERS.items():
                rr = self.FRAD[fg]
                for i in range(3):
                    ac(pts[i], pts[i + 1], rr[i], rr[i + 1], 0.005 if i == 0 else 0.0025, f"{fg}.0{i + 1}", rr[i])
                    if i < 2:
                        s.add(sphere(self.arm_pt(pts[i + 1] + (0, 0, 0.0015), sg), rr[i + 1] * 1.06), 0.003, f"{fg}.0{i + 1}.{S}", rr[i])

    def _snout(self):
        """An animal muzzle grown forward out of the lower face (in head units; the face is -y)."""
        if not self.snout:
            return
        s, H, hp, L = self.S, self.head, self.hp, self.snout_len
        k = self.snout

        def e(c, r, kk=0.025):
            s.add(ellipsoid(hp(*c), np.array(r) * H), kk, "head", 0.1)

        def cn(a, b, ra, rb, kk=0.025):
            s.add(cone(hp(*a), hp(*b), ra * H, rb * H), kk, "head", 0.1)
        if k in ("canine", "reptile"):
            flat = 0.75 if k == "reptile" else 1.0
            e((0, -0.065, -0.035), (0.066, 0.055, 0.048 * flat), 0.03)                                             # cheeks into the muzzle
            cn((0, -0.05, -0.03), (0, -0.07 - 0.12 * L, -0.045 - 0.01 * L), 0.06 * flat, 0.03 * flat, 0.03)         # upper muzzle
            cn((0, -0.04, -0.075), (0, -0.06 - 0.1 * L, -0.068), 0.038 * flat, 0.02 * flat, 0.025)                  # lower jaw
            e((0, -0.075 - 0.12 * L, -0.04 - 0.01 * L), (0.022, 0.018, 0.017), 0.01)                               # nose pad
            if k == "canine":
                for sg in (1, -1):
                    s.cut(sphere(hp(sg * 0.012, -0.093 - 0.12 * L, -0.038 - 0.01 * L), 0.006 * H), 0.004)            # nostrils
        elif k == "bull":
            e((0, -0.1 - 0.02 * L, -0.055), (0.058, 0.07 * L, 0.055), 0.035)
            e((0, -0.15 - 0.04 * L, -0.06), (0.052, 0.03, 0.045), 0.02)
            for sg in (1, -1):
                s.cut(sphere(hp(sg * 0.022, -0.18 - 0.04 * L, -0.055), 0.011 * H), 0.006)
        elif k == "boar":
            cn((0, -0.05, -0.04), (0, -0.07 - 0.1 * L, -0.05), 0.055, 0.038, 0.03)
            s.add(cone(hp(0, -0.07 - 0.1 * L, -0.05), hp(0, -0.085 - 0.1 * L, -0.05), 0.04 * H, 0.04 * H), 0.006, "head", 0.1)   # snout disc
            for sg in (1, -1):
                s.cut(sphere(hp(sg * 0.014, -0.09 - 0.1 * L, -0.05), 0.008 * H), 0.004)
        elif k == "cat":
            e((0, -0.085, -0.05), (0.052, 0.04 * L, 0.035), 0.03)
            for sg in (1, -1):
                e((sg * 0.02, -0.105 - 0.02 * L, -0.055), (0.022, 0.018, 0.018), 0.015)                           # whisker pads
            e((0, -0.108 - 0.02 * L, -0.035), (0.016, 0.012, 0.011), 0.01)
        elif k == "toad":
            e((0, -0.06, -0.06), (0.1, 0.075 * L, 0.045), 0.04)
        elif k == "ape":
            e((0, -0.085, -0.065), (0.058, 0.045 * L, 0.045), 0.03)
            s.add(cone(hp(-0.05, -0.088, 0.02), hp(0.05, -0.088, 0.02), 0.016 * H, 0.016 * H), 0.02, "head", 0.1)  # heavy brow ridge
        elif k == "beak":
            cn((0, -0.07, -0.02), (0, -0.12 - 0.08 * L, -0.06), 0.04, 0.012, 0.02)
            cn((0, -0.12 - 0.08 * L, -0.06), (0, -0.115 - 0.08 * L, -0.1), 0.012, 0.003, 0.01)                     # the hook

    def _bones_only(self):
        """Strip the flesh: keep the head (hollowed into a skull) and the hands, and build the rest from bones."""
        s, T, H = self.S, self.T, self.head
        fingers = set(self.FINGERS)
        keep, seen = [], False
        for o in s.ops:                                            # a cut only counts after something it can cut
            if o[0] == "u" and (o[3] == "head" or (o[3] or "").startswith("hand") or (o[3] or "").split(".")[0] in fingers):
                keep.append(o); seen = True
            elif o[0] == "c" and seen:
                keep.append(o)
        s.ops = keep
        for sg in (1, -1):                                         # the skull: deep sockets, hollow cheeks
            s.cut(sphere(self.hp(sg * self.EYE[0], self.EYE[1] + 0.004, self.EYE[2]), self.EYE_R * 1.9 * H), 0.006)
            s.cut(ellipsoid(self.hp(sg * 0.042, -0.06, -0.05), np.array((0.018, 0.02, 0.018)) * H), 0.01)
        s.cut(ellipsoid(self.hp(0, -0.098, -0.03), np.array((0.012, 0.02, 0.016)) * H), 0.004)       # the nose hole
        b = lambda f, bone, k=0.006: s.add(f, k, bone, 0.03)
        spine = [np.array([0, 0.06, T + 0.04]), np.array([0, 0.075, T + 0.2]), np.array([0, 0.07, T + 0.38]), np.array([0, 0.06, T + 0.52]), self.N0 + np.array([0, 0.02, 0]), self.N1]
        path = K.smooth_path(spine, 24)
        for i, q in enumerate(path):                               # vertebrae
            z = q[2]
            bone = "hips" if z < T + 0.15 else "spine" if z < T + 0.29 else "chest" if z < self.N0[2] else "neck"
            b(ellipsoid(q, (0.022, 0.018, 0.01)), bone, 0.004)
            b(cone(q, q + np.array([0, 0.025, -0.008]), 0.008, 0.004), bone, 0.004)
        b(chain(path, np.full(len(path), 0.011)), "spine", 0.004)
        for i in range(10):                                        # ribs: from the spine round to the breastbone
            t = i / 9.0
            z = T + 0.5 - 0.2 * t
            w = (0.105 + 0.035 * math.sin(math.pi * min(1.0, t * 1.4))) * self.shoulders ** 0.5
            d = (0.085 + 0.02 * t)
            for sg in (1, -1):
                pts = [np.array([0, 0.065, z + 0.01]), np.array([sg * w * 0.7, 0.07, z]), np.array([sg * w, 0.0, z - 0.03]),
                       np.array([sg * w * 0.75, -d, z - 0.06]), np.array([sg * 0.02, -d - 0.012, z - 0.07 + 0.02 * t])]
                pp = K.smooth_path(pts, 12)
                b(chain(pp, np.full(len(pp), 0.0085)), "chest" if t < 0.75 else "spine", 0.003)
        b(cone(np.array([0, -0.1, T + 0.5]), np.array([0, -0.095, T + 0.33]), 0.014, 0.01), "chest")                  # breastbone
        for sg in (1, -1):
            b(cone(np.array([sg * 0.02, -0.07, T + 0.535]), self.J * np.array([sg, 1, 1]) + np.array([0, -0.02, 0]), 0.009, 0.009), f"shoulder.{'L' if sg > 0 else 'R'}")
            S_ = "L" if sg > 0 else "R"; m = np.array([sg, 1.0, 1.0])
            # pelvis: iliac blades, the pubic arch
            b(ellipsoid(np.array([sg * 0.085, 0.02, T + 0.09]), (0.04, 0.03, 0.065), K.frame(np.zeros(3), (sg * 0.5, 0, 1.0), (0, 1.0, 0))[:3, :3]), "hips")
            b(cone(np.array([sg * 0.09, 0.0, T + 0.04]), np.array([sg * 0.02, -0.05, T - 0.02]), 0.014, 0.012), "hips")
            b(sphere(self.HIP * m, 0.026), "hips")
            # legs
            b(cone(self.HIP * m, self.KNEE * m, 0.02, 0.017), f"thigh.{S_}")
            b(sphere(self.KNEE * m + np.array([0, 0, 0.012]), 0.026), f"thigh.{S_}")
            b(sphere(self.KNEE * m + np.array([0, -0.022, -0.005]), 0.014), f"shin.{S_}")                              # kneecap
            b(cone(self.KNEE * m, self.ANK * m, 0.018, 0.014), f"shin.{S_}")
            b(cone(self.KNEE * m + np.array([sg * 0.022, 0.01, -0.02]), self.ANK * m + np.array([sg * 0.02, 0.008, 0.01]), 0.008, 0.008), f"shin.{S_}")   # fibula
            b(ellipsoid(self.ANK * m + np.array([0, 0.01, -0.04]), (0.024, 0.04, 0.022)), f"foot.{S_}")
            for j in range(5):
                a_ = self.ANK * m + np.array([sg * (0.01 * (j - 2)), -0.03, -0.05])
                tip = self.TOE * m + np.array([sg * 0.012 * (j - 2), 0.01 * abs(j - 2), 0])
                b(cone(a_, self.BALL * m + np.array([sg * 0.011 * (j - 2), 0, 0]), 0.006, 0.005), f"foot.{S_}", 0.002)
                b(cone(self.BALL * m + np.array([sg * 0.011 * (j - 2), 0, 0]), tip, 0.005, 0.003), f"toe.{S_}", 0.002)
            # arms
            p0, p1, p2 = self.arm_pt((0, 0, 0), sg), self.arm_pt((self.UP, 0, 0), sg), self.arm_pt((self.W, 0, 0), sg)
            b(sphere(p0, 0.024), f"upper_arm.{S_}")
            b(cone(p0, p1, 0.016, 0.014), f"upper_arm.{S_}")
            b(sphere(p1, 0.02), f"upper_arm.{S_}")
            for off in (-0.011, 0.011):
                o_ = self.arm_R(sg) @ np.array([0, off, 0])
                b(cone(p1 + o_, p2 + o_ * 1.2, 0.009, 0.008), f"forearm.{S_}", 0.003)

    def _more_heads(self):
        """Copies of the head and neck shapes (and the cuts that shape the face) at x offsets; the original is dropped."""
        H = self.head
        probe = np.array([self.hp(x, y, z) for x in (-0.06, 0, 0.06) for y in (-0.09, -0.04, 0.02) for z in (-0.08, 0, 0.06)]).astype(K.F)
        ops = []
        for o in self.S.ops:
            headish = (o[0] == "u" and o[3] in ("head", "neck")) or (o[0] == "c" and float(np.min(o[1](probe))) < 0.0)
            if headish:
                for dx in self.heads:
                    d = np.array([dx, 0, 0])
                    ops.append((o[0], (lambda P, f=o[1], d=d: f(P - d.astype(P.dtype))), o[2], o[3], o[4]))
            else:
                ops.append(o)
        self.S.ops = ops

    def tail_points(self):
        """The tail's spine: down from the hips to the floor, then coiled away along it (reference units)."""
        T, L = self.T, self.tail_len
        ctrl = [np.array([0, 0.02, T + 0.05]), np.array([0, 0.06, T * 0.55]), np.array([0, 0.18, 0.16]), np.array([0.22, 0.45 * L / 2.4, 0.12]),
                np.array([0.1, 0.85 * L / 2.4, 0.1]), np.array([-0.25, 1.15 * L / 2.4, 0.08]), np.array([-0.45, 1.45 * L / 2.4, 0.05])]
        if self.flukes:                                            # merfolk: a shorter tail, the tip lifting off the floor
            ctrl = ctrl[:5]; ctrl[-1] = ctrl[-1] + np.array([0, 0, 0.18])
        P = K.smooth_path(ctrl, 120)
        seg = np.linalg.norm(np.diff(P, axis=0), axis=1); arc = np.concatenate([[0], np.cumsum(seg)]) / seg.sum()
        J = np.array([[np.interp(s_, arc, P[:, i]) for i in range(3)] for s_ in np.linspace(0, 1, self.tail_segments + 1)])
        return P, arc, J

    def _snake_tail(self):
        s = self.S
        legs = ("thigh", "shin", "foot", "toe")
        s.ops = [o for o in s.ops if not (o[0] == "u" and (o[3] or "").split(".")[0] in legs)]
        P, arc, J = self.tail_points()
        n = self.tail_segments
        for i in range(n):
            t0, t1 = i / n, (i + 1) / n
            r0 = self.tail_r * (1 - 0.88 * t0 ** 1.1) * (1.0 if not self.flukes else 1 - 0.3 * t0)
            r1 = self.tail_r * (1 - 0.88 * t1 ** 1.1) * (1.0 if not self.flukes else 1 - 0.3 * t1)
            s.add(cone(J[i], J[i + 1], r0, r1), 0.04, f"tail_{i + 1:02d}", 0.12)
        s.add(ellipsoid((0, 0.015, self.T + 0.02), (0.16 * self.hips, 0.12, 0.14)), 0.06, "hips", 0.15)       # the join at the waist
        self.TAILJ = J
        if self.flukes:                                            # a fish's tail fan at the tip
            d = unit(J[-1] - J[-2]); side = unit(np.cross(d, (0, 0, 1.0)))
            for sg in (1, -1):
                tip = J[-1] + (d * 0.5 + side * sg * 0.6 + np.array([0, 0, 0.25])) * 0.3 * self.flukes
                s.add(ellipsoid((J[-1] + tip) / 2, (0.05, 0.16 * self.flukes, 0.012), K.frame(np.zeros(3), tip - J[-1], (0, 0, 1.0))[:3, :3][:, [0, 2, 1]]),
                      0.03, f"tail_{n:02d}", 0.1)

    def _column(self):
        """Replace the legs with a twisting column of vapour / flame / water narrowing toward the floor."""
        s, T = self.S, self.T
        legs = ("thigh", "shin", "foot", "toe")
        s.ops = [o for o in s.ops if not (o[0] == "u" and (o[3] or "").split(".")[0] in legs)]
        n = 14
        zs = np.linspace(T + 0.05, 0.12, n)
        tt = np.linspace(0, 1, n)
        pts = np.stack([0.05 * np.sin(tt * 5.0) * tt, 0.03 + 0.06 * np.cos(tt * 5.0) * tt, zs], 1)
        rr = 0.15 * (1 - tt) ** 1.2 + 0.025
        s.add(chain(pts, rr), 0.05, "hips", 0.15)
        for k in range(3):                                         # trailing wisps spiralling off the column
            a0 = k * 2.1
            ww = [np.array([0.12 * math.cos(a0 + 2.5 * t_), 0.12 * math.sin(a0 + 2.5 * t_) + 0.03, T - 0.15 - 0.6 * t_ * T]) * np.array([1 + t_, 1 + t_, 1]) for t_ in np.linspace(0, 1, 6)]
            s.add(chain(np.array(ww), np.linspace(0.045, 0.008, 6)), 0.04, "hips", 0.08)

    def snout_reach(self):
        return 0.0 if not self.snout else (0.14 * self.snout_len + 0.04)

    def _head(self):
        s, H, hp = self.S, self.head, self.hp
        jw, br, ns, ch = self.jaw, self.brow, self.nose, self.cheek

        def e(c, r, k=0.02):
            s.add(ellipsoid(hp(*c), np.array(r) * H), k, "head", 0.1)

        def sp(c, r, k=0.02):
            s.add(sphere(hp(*c), r * H), k, "head", 0.1)
        e((0, 0.014, 0.02), (0.077, 0.096, 0.092), 0.03)                                   # brain case
        e((0, -0.034, -0.04), (0.064, 0.066, 0.082), 0.03)                                 # the mask of the face
        e((0, -0.03, -0.082), (0.055 * jw, 0.062, 0.036), 0.03)                            # jaw
        sp((0, -0.074 - 0.006 * (self.chin - 1), -0.104), 0.022 * self.chin, 0.02)         # chin
        e((0, -0.02, -0.098), (0.042 * jw, 0.05, 0.028), 0.025)                            # under the chin
        for sg in (1, -1):
            sp((sg * 0.05 * jw, -0.004, -0.074), 0.025, 0.025)                             # corner of the jaw
            e((sg * 0.049, -0.056, -0.024), (0.019 * ch, 0.022, 0.015), 0.03)              # cheekbone
            s.add(cone(hp(sg * 0.012, -0.085, 0.0175), hp(sg * 0.054, -0.068, 0.018), 0.009 * br * H, 0.009 * br * H), 0.016, "head", 0.1)   # brow
            e((sg * 0.03, -0.079, -0.047), (0.022, 0.014, 0.02), 0.02)                     # flesh of the cheek
        sn = self.snub
        s.add(cone(hp(0, -0.094 + 0.004 * sn, 0.006), hp(0, -0.116 - 0.004 * (ns - 1) + 0.011 * sn, -0.034 + 0.005 * sn), 0.009 * H, 0.0105 * ns * H), 0.012, "head", 0.1)   # nose
        sp((0, -0.120 - 0.006 * (ns - 1) + 0.012 * sn, -0.037 + 0.006 * sn), 0.0122 * ns, 0.008)
        e((0, -0.087, -0.051), (0.015, 0.012, 0.012), 0.012)                               # between nose and lip
        for sg in (1, -1):
            sp((sg * 0.0135 * ns, -0.107, -0.041), 0.0095 * ns, 0.006)                     # wings of the nose
        lp = self.lips
        mw = self.mouth
        up = ellipsoid(hp(0, -0.097, -0.0625), np.array((0.024 * mw, 0.011, 0.0068 * lp)) * H)
        lo = ellipsoid(hp(0, -0.095, -0.0755), np.array((0.021 * mw, 0.011, 0.0078 * lp)) * H)
        s.add(up, 0.007, "head", 0.1); s.add(lo, 0.007, "head", 0.1)
        self.lipf = lambda P: np.minimum(up(P), lo(P))
        ER = np.array([[0.94, 0.34, 0.0], [-0.34, 0.94, 0.0], [0.0, 0.0, 1.0]])           # ears stand out a little at the back
        for sg in (1, -1):
            R = ER if sg > 0 else np.diag(MIR) @ ER
            er = self.ear
            s.add(ellipsoid(hp(sg * 0.078, 0.012, -0.012), np.array((0.0075, 0.019 * er, 0.031 * er)) * H, R), 0.008, "head", 0.1)
            if self.ears == "point":
                s.add(cone(hp(sg * 0.079, 0.014, 0.004), hp(sg * 0.094, 0.05, 0.062), 0.011 * H, 0.002 * H), 0.012, "head", 0.1)
            s.cut(ellipsoid(hp(sg * 0.0865, 0.008, -0.01), np.array((0.006, 0.0105 * er, 0.019 * er)) * H, R), 0.006)        # the bowl of the ear
        self.EYE = np.array([0.0315, -0.0705 + 0.0122 * (self.eyes - 1), 0.003]); self.EYE_R = 0.0122 * self.eyes   # a bigger eye sits deeper
        for sg in (1, -1):
            c = hp(sg * self.EYE[0], self.EYE[1], self.EYE[2])
            s.cut(sphere(c + (0, -0.002 * H, 0), 0.0138 * H * self.eyes), 0.007)                                              # socket
            s.add(torus(c + np.array([0, -0.0035, 0.0]) * H, (sg * 0.16, -1.0, 0.0), 0.0128 * H * self.eyes, 0.0034 * H), 0.004, "head", 0.1)   # rim of the lids
        mouth = []
        for t in np.linspace(0, 1, 9):                                                     # the line between the lips
            x = 0.026 * t * self.mouth
            o = hp(x, -0.03, -0.0692 - 0.0015 * t * t)
            mouth.append(s.trace(o, (0.25 * t, -1.0, 0.0), 0.2) + np.array([0, 0.0012, 0]))
        mouth = np.array(mouth)
        for sg in (1, -1):
            s.cut(chain(mouth * (sg, 1, 1), list(0.0024 * H * np.linspace(1.0, 0.45, len(mouth)))), 0.0025)   # fading out at the corners
            nz = s.trace(hp(0, -0.09, -0.043), (sg * 0.36, -1.0, -0.42), 0.2)
            s.cut(sphere(nz, 0.0042 * H * ns), 0.002)                                      # nostril

    # ------------------------------------------------------------ regions
    def neck_z(self):
        return self.N0[2] + 0.03

    def hand_region(self, side):
        """Negative in the hand (from just above the wrist out), positive elsewhere."""
        Jm = self.J * (MIR if side < 0 else 1.0); ax = A(self.arm_R(side) @ np.array([1.0, 0, 0]))
        c = A(self.arm_pt((self.W + 0.09 * self.hands, 0, 0), side)); x0 = self.W - 0.012; rad = 0.2 * self.hands

        def g(P):
            return np.maximum(x0 - (P - A(Jm)) @ ax, np.linalg.norm(P - c, axis=1) - rad)
        return g

    def arm_x(self, side):
        """A function giving how far along the arm (from the shoulder joint) each point lies: for clipping sleeves."""
        Jm = A(self.J * (MIR if side < 0 else 1.0)); ax = A(self.arm_R(side) @ np.array([1.0, 0, 0]))
        return lambda P: (P - Jm) @ ax

    def skirt_weights(self, V):
        """A skirt hangs from the hips and is carried by both thighs below: left half by the left, the middle by both."""
        # mostly the hips: the thighs pull at most 60% (at the hem), blended across the whole front so the cloth between the
        # legs shears gently instead of tearing when a full-stride walk splits them (a 12 cm blend stretched edges 18x)
        leg = 0.6 * (1 - sstep(self.T - 0.2, self.T + 0.03, V[:, 2]))
        l = sstep(-0.16, 0.16, V[:, 0])
        return {"hips": 1 - leg, "thigh.L": leg * l, "thigh.R": leg * (1 - l)}

    def skirt(self, z0, z1, under=None, off=0.016, flare=0.035, ripple=0.007, folds=20, na=96, nz=24, loose=0.72):
        """A ring grid G[na, nz] from height z0 down to z1 that clears the legs (and `under`, a field it is worn over),
        widening and pleating toward the hem. Returns (G, outward directions, angles). Weigh it with skirt_weights."""
        legs = Offset(self.S.only(lambda b: b.split(".")[0] in ("hips", "thigh", "shin")), off)
        a = np.linspace(0, 2 * np.pi, na, endpoint=False)
        D = np.stack([np.cos(a), np.sin(a), np.zeros(na)], 1)
        ell = 1.0 / np.sqrt((np.cos(a) / (0.2 * self.hips * math.sqrt(self.bulk))) ** 2 + (np.sin(a) / (0.155 * self.bulk)) ** 2)
        G = np.zeros((na, nz, 3))
        for j, z in enumerate(np.linspace(z0, z1, nz)):
            t = j / (nz - 1)
            O = np.tile([0, 0.012, z], (na, 1))
            r = np.clip(((K.trace(legs, O, D) - O) * D).sum(1), 0.0, 0.45)
            if under is not None:
                r = np.maximum(r, ((K.trace(under, O, D) - O) * D).sum(1) + 0.004)
            r = np.maximum(r, ell * (loose + 0.4 * t))
            for _ in range(3):
                r = (np.roll(r, 1) + 2 * r + np.roll(r, -1)) / 4
            r = r + flare * t ** 1.5 + ripple * np.sin(a * folds) * sstep(0.05, 0.5, t)
            G[:, j] = O + D * r[:, None]
        return G, D, a

    def weights(self, V, shape=None, sharp=0.12):
        """Skin weights from the tagged pieces; a left-side bone never pulls on the right side of the body."""
        w = (shape or self.S).weights(V.astype(K.F), sharp)
        for bn in w:
            if bn.endswith(".L"):
                w[bn][V[:, 0] < -0.012] = 0.0
            elif bn.endswith(".R"):
                w[bn][V[:, 0] > 0.012] = 0.0
        tot = sum(w.values()) + 1e-12
        return {bn: v / tot for bn, v in w.items()}

    def box(self, pad=0.06):
        tip = self.arm_pt((self.W + 0.2 * self.hands, 0, 0))
        x = max(tip[0], 0.3) + pad
        lo, hi = np.array([-x, -0.24 - 0.1 * self.belly - self.snout_reach() * self.head, -0.02]), np.array([x, 0.24, self.top + pad])
        if self.legless == 2:
            P = self.tail_points()[0]
            lo = np.minimum(lo, P.min(0) - 0.2); hi = np.maximum(hi, P.max(0) + 0.2); lo[2] = -0.02
        return lo, hi

    def wear(self, off, keep, clips=(), lo=None, hi=None, h=None, hang=None):
        """A garment: the body grown by `off` over the bones passing `keep(bone)`, where the clip functions are negative.
        hang: a height (reference m) below which the torso's cross-sections fall straight down (kit.Hang): loose cloth.
        Returns (V, Q, weights) ready for Part.add(..., weights=)."""
        sub = self.S.only(keep)
        if hang is not None:
            torso = self.S.only(lambda b: (b or "").split(".")[0] in ("spine", "chest", "hips"), cuts=False)
            f = Offset(K.Hang(sub, torso, hang), off, clips)
        else:
            f = Offset(sub, off, clips)
        blo, bhi = self.box()
        lo = blo if lo is None else np.asarray(lo, float); hi = bhi if hi is None else np.asarray(hi, float)
        h = h or (0.007 if self.fast else 0.0035)
        V, Q = f.mesh(lo, hi, h, band=8)
        return V, Q, self.weights(V, sub)

    # ------------------------------------------------------------ making it
    def build(self, arm, skin, eye, mark=1.0, lipcol=True):
        """Makes the skin (body, head, hands) and the eyes. `mark`: how strongly body markings show (skin material)."""
        import time
        S_, pre, fast = self.S, self.prefix, self.fast; t0 = time.time()
        zc = self.neck_z()
        gl, gr = self.hand_region(1), self.hand_region(-1)
        body = Offset(S_, 0.0, [lambda P: P[:, 2] - (zc + 0.004), lambda P: -gl(P), lambda P: -gr(P)])
        lo, hi = self.box()
        V, Q = body.mesh(lo, hi, 0.006 if fast else 0.003, band=8)
        out = [Part(f"{pre}_Body").add((V, Q), skin, weights=self.weights(V), attrs={"mark": np.full(len(V), mark)}).object(arm)]
        print("  body", len(V), "verts", round(time.time() - t0, 1), "s", flush=True)
        for S, sg, g in (("L", 1, gl), ("R", -1, gr)):
            hand = Offset(S_, 0.0, [lambda P, g=g: g(P) - 0.004])
            c = self.arm_pt((self.W + 0.08 * self.hands, 0, 0), sg); rad = 0.17 * self.hands
            V, Q = hand.mesh(c - rad, c + rad, 0.003 if fast else 0.0016, band=8)
            palm = sstep(0.2, 0.8, K.vertex_normals(V, Q) @ (self.arm_R(sg) @ np.array([0, 0, -1.0])))
            out.append(Part(f"{pre}_Hand_{S}").add((V, Q), skin, weights=self.weights(V), attrs={"mark": mark * (1 - palm)}).object(arm))
        print("  hands", round(time.time() - t0, 1), "s", flush=True)
        head = Offset(S_, 0.0, [lambda P: (zc - 0.004) - P[:, 2]])
        H = self.head
        hx = max([abs(x) for x in self.heads] + [0.0])
        lo = self.HC + np.array([-0.13, -0.16 - self.snout_reach(), 0]) * H - np.array([hx, 0, 0]); lo[2] = zc - 0.012
        hi = self.HC + np.array([0.13, 0.14, 0.13]) * H + np.array([hx, 0, 0])
        V, Q = head.mesh(lo, hi, 0.004 if fast else 0.002, band=8)
        lip = sstep(0.0022, 0.0, self.lipf(V.astype(K.F))) if lipcol else np.zeros(len(V))
        face = sstep(0.02, -0.03, (V[:, 1] - self.HC[1]) / H)
        p = Part(f"{pre}_Head").add((V, Q), skin, weights=self.weights(V), attrs={"mark": mark * (1 - 0.8 * face), "lip": lip})
        er = self.EYE_R * H
        for sg, dx in [(sg_, dx_) for dx_ in (self.heads or (0.0,)) for sg_ in (1, -1)]:
            ec = self.hp(sg * self.EYE[0], self.EYE[1], self.EYE[2]) + np.array([dx, 0, 0]); look = unit((sg * 0.07, -1.0, 0.0))
            Fm = K.frame(ec, look, (0, 0, 1))
            t = np.linspace(0, np.pi, 20)[1:-1]
            EV, EF = K.lathe(np.stack([np.sin(t) * er, np.cos(t) * er], 1)[::-1], 24)
            EV[-2] = (0, 0, -er); EV[-1] = (0, 0, er)
            ang = np.arccos(np.clip(EV[:, 2] / er, -1, 1))
            p.add((K.xf(EV, Fm), EF), eye, bone="head", attrs={"eye": ang})
            u, v = np.meshgrid(np.linspace(-1.2, 1.2, 16), np.linspace(0.0, 1.0, 8), indexing="ij")
            side = unit(np.cross((0, 0, 1.0), look)); Fl = np.eye(4)
            Fl[:3, 0] = side; Fl[:3, 1] = np.cross(look, side); Fl[:3, 2] = look; Fl[:3, 3] = ec
            for lo_, sgn in ((self.lid, 1.0), (self.lid_low, -1.0)):                       # upper lid, lower lid
                el = np.radians(lo_ + (82 - lo_) * v) * sgn
                loc = np.stack([np.cos(el) * np.sin(u), np.sin(el), np.cos(el) * np.cos(u)], -1) * (er + 0.0012 * H)
                G = K.xf(loc.reshape(-1, 3), Fl).reshape(16, 8, 3)
                LV, LF = K.sheet(G, 0.002 * H, flip=(sgn < 0))
                p.add((LV, LF), skin, bone="head", attrs={"mark": np.zeros(len(LV)), "lip": np.zeros(len(LV))})
        out.append(p.object(arm))
        print("  head", round(time.time() - t0, 1), "s", flush=True)
        return out
