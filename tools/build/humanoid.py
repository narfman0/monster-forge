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
    leg_gap=0.015,               # half-width (reference m) of a slot kept open between the legs below the crotch (leg_clip)
    # species features (all off by default; see _features and build)
    gaunt=0.0,                   # 0..1 emaciated: ribs and collarbones show, sunken belly, hollow cheeks and temples, deep-set eyes
    hump=0.0,                    # 0..1 a hunched mass over the shoulder blades and up the nape (the bones stay put)
    skull=0.0,                   # 0..1 a desiccated skull face: empty sockets, a nose hole, hollow cheeks, bared teeth
    blank=0,                     # 1: a featureless face (no mouth line, lips, nostrils or eyelids)
    eye_r=1.0,                   # eyeball size against its socket (0.4: glowing pinpoints deep in the sockets; no lids below 0.8)
    claws=0.0,                   # length (reference m) of hooked claws on the fingertips
    tusks=0.0,                   # size of a pair of lower tusks jutting up past the upper lip (an underbite)
    tongue=0.0,                  # length (reference m) of a tongue lolling out of the mouth over the chin
    lumpy=0.0,                   # amplitude (reference m) of a rough, hand-sculpted surface (clay)
    rot=0,                       # how many rotted-through holes in the trunk show the ribs
    patches=0.0,                 # cell size (reference m) of a stitched patchwork hide (attrs patch/seam, stitches as a part)
    # face and limb features (all off by default)
    noseless=0,                  # 1: no nose; two slit nostrils in a flat face
    cranium=0.0,                 # 0..1 the skull drawn out up and back
    stoop=0.0,                   # 0..1 the head and neck carried forward and low (the neck bone follows)
    eye_fwd=0.0,                 # head units: the eyes (and their sockets) brought forward, so big eyes bulge instead of sinking
    eye_shape=0.0,               # 0..1 lidless eyes drawn out into wide almonds, slanting up at the outer corners
    finger_len=1.0, finger_r=1.0,   # finger length / thickness against the hand; thin fingers get knobbly knuckles
    hollows=0,                   # 1 (with skull): the sockets, nose hole and mouth filled black behind the eyes and teeth
    nosepad=0.0,                 # size (head units) of a dark, wet animal nose pad on the end of a snout
    muzzle_mouth=0,              # 1: a mouth line cut round the front of the snout (the human one is buried under it)
    nosepad_col=(0.012, 0.01, 0.01),   # the nose pad's colour (pink for rats and pigs)
    eye_cluster=0,               # extra small eyes clustered over the brow (spider kin: ettercap)
    mandibles=0.0,               # size of a pair of hooked spider mandibles under the mouth (a part)
    beak_col=(0.42, 0.38, 0.24), # snout="vulture": the beak's horn colour
    warts=0.0,                   # height (reference m) of round warts raised all over the skin (toads: hezrou)
    nose_ring=0.0,               # size of a metal ring through the septum (snout="ox")
    split=0.0,                   # metres: the seam between the body and head meshes raised that much (a thick bare neck
                                 # sloping into a hump crosses the default height at a shallow angle: a dark crease)
    head_vary=0.0,               # with heads=: each extra head gets its own size and tilt (0..1), so they read as two faces
)
# Beast muzzles (head units): length, root / tip radius, how far the tip drops, lower jaw size, cat whisker pads.
# Snout kinds wolf | hyena | rat | bear | tiger | pig | gorilla | vulture | spider | ox | frog are built by
# Body._beast_snout: they keep clear of the eyes, end in a nose (Body.SNOUT["tip"]) and carry a mouth line
# (SNOUT["mouth"]) the pelt leaves bare. ox (a bull's long face and broad bare muzzle) and frog (a toad's wide flat head)
# also move the eyes out to the sides of the head (Body._reeye).
BEAST = {
    "wolf": dict(L=0.15, r0=0.036, r1=0.019, drop=0.022, jaw=0.85, pads=0.0),
    "hyena": dict(L=0.125, r0=0.043, r1=0.026, drop=0.02, jaw=1.1, pads=0.0),
    "rat": dict(L=0.15, r0=0.031, r1=0.011, drop=0.036, jaw=0.55, pads=0.0),
    "bear": dict(L=0.085, r0=0.047, r1=0.03, drop=0.02, jaw=0.95, pads=0.0),
    "tiger": dict(L=0.028, r0=0.05, r1=0.036, drop=0.032, jaw=0.75, pads=1.0),
}
BEAST_KINDS = tuple(BEAST) + ("pig", "gorilla", "vulture", "spider", "ox", "frog", "goblinoid")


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
        if self.stoop:                                                         # head thrust forward and low
            self.N1 = self.N1 + np.array([0, -0.045, -0.014]) * self.stoop
        self.HC = self.N1 + np.array([0, -0.022, 0.095 * self.head])           # middle of the skull
        self.UP = 0.285 * self.arms; self.FORE = 0.255 * self.arms; self.W = self.UP + self.FORE
        self.top = self.HC[2] + (0.112 + 0.022 * self.cranium) * self.head
        K.SCALE = self.height / self.top
        W, hs, fl = self.W, self.hands, self.finger_len
        self.FINGERS = {
            "index": finger_pts((W + 0.092 * hs, -0.030 * hs, -0.002), (1, -0.10, 0), np.array((0.040, 0.025, 0.021)) * hs * fl),
            "middle": finger_pts((W + 0.097 * hs, -0.010 * hs, 0.0), (1, -0.02, 0), np.array((0.044, 0.028, 0.022)) * hs * fl),
            "ring": finger_pts((W + 0.093 * hs, 0.010 * hs, -0.002), (1, 0.06, 0), np.array((0.040, 0.026, 0.021)) * hs * fl),
            "pinky": finger_pts((W + 0.084 * hs, 0.029 * hs, -0.005), (1, 0.14, 0), np.array((0.031, 0.020, 0.019)) * hs * fl),
            "thumb": finger_pts((W + 0.030 * hs, -0.037 * hs, -0.008), (0.62, -0.78, -0.05), np.array((0.036, 0.030, 0.026)) * hs * fl, droop=5.0)}
        self.FRAD = {k: np.array(v) * hs * self.finger_r for k, v in {"index": (0.0092, 0.0086, 0.0080, 0.0066), "middle": (0.0094, 0.0088, 0.0082, 0.0068),
                     "ring": (0.0090, 0.0084, 0.0078, 0.0064), "pinky": (0.0082, 0.0076, 0.0070, 0.0058), "thumb": (0.0115, 0.0105, 0.0095, 0.0076)}.items()}
        self.S = Shape(); self.lipf = None
        self._torso(); self._legs(); self._arms(); self._head(); self._snout(); self._features()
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

    def almond(self, r):
        """eye_shape: radii (across, up, deep) of an almond eye of radius r."""
        k = self.eye_shape
        return r * (1 + 0.35 * k), r * (1 - 0.38 * k), r

    def almond_R(self, sg, tilt=16.0):
        """eye_shape: the almond's axes (columns: across, up, deep), its outer corner raised by `tilt` degrees."""
        t = np.radians(tilt * self.eye_shape)
        across = np.array([np.cos(t), 0.0, sg * np.sin(t)]); up = np.array([-sg * np.sin(t), 0.0, np.cos(t)])
        return np.stack([across, up, np.array([0.0, 1.0, 0.0])], 1)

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
            kn = 1.06 * (1.0 + 0.8 * max(0.0, 1.0 - self.finger_r))                              # thin fingers: knobbly knuckles
            for fg, pts in self.FINGERS.items():
                rr = self.FRAD[fg]
                for i in range(3):
                    ac(pts[i], pts[i + 1], rr[i], rr[i + 1], 0.005 if i == 0 else 0.0025, f"{fg}.0{i + 1}", rr[i])
                    if i < 2:
                        s.add(sphere(self.arm_pt(pts[i + 1] + (0, 0, 0.0015), sg), rr[i + 1] * kn), 0.003, f"{fg}.0{i + 1}.{S}", rr[i])

    def _snout(self):
        """An animal muzzle grown forward out of the lower face (in head units; the face is -y)."""
        self.SNOUT = None
        if not self.snout:
            return
        if self.snout in BEAST_KINDS:
            return self._beast_snout()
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
        mc = {"ape": (-0.07, -0.088), "canine": (-0.06, -0.06), "cat": (-0.07, -0.07)}.get(k)
        if self.muzzle_mouth and mc:                                     # the mouth line round the muzzle, corners turned down
            P = []
            for t in np.linspace(-1, 1, 15):
                ph = np.radians(80 * t)
                P.append(s.trace(hp(0, mc[0], mc[1] - 0.012 * t * t), (np.sin(ph), -np.cos(ph), 0.0), 0.3))
            s.cut(chain(np.array(P), list(0.0034 * H * (1 - 0.55 * np.abs(np.linspace(-1, 1, 15))))), 0.003)

    def _beast_snout(self):
        """A beast's head on the face (kinds in BEAST_KINDS): a muzzle that projects from below the eyes and leaves them
        clear, a nose at its tip and a mouth line along both sides, or a gorilla's bare face, a vulture's bald head (the
        beak is a part), a spider's dome. Sets self.SNOUT: tip (nose, or None), mouth (polyline), tusk bases, kind."""
        s, H, hp, sl, k = self.S, self.head, self.hp, self.snout_len, self.snout
        SN = self.SNOUT = {"kind": k, "tip": None, "mouth": None, "tusks": None, "bare": None}

        def e(c, r, kk=0.02):
            s.add(ellipsoid(hp(*c), np.array(r) * H), kk, "head", 0.1)

        def cn(a, b, ra, rb, kk=0.02):
            s.add(cone(hp(*a), hp(*b), ra * H, rb * H), kk, "head", 0.1)

        def mouth_line(yt, zt, y1=-0.072, z1=-0.074, n=12):
            """Both sides of a mouth from under the nose (y yt, z zt) back to the corners (y1, z1), traced on the field."""
            sides = []
            for sg in (1, -1):
                P = []
                for t in np.linspace(0, 1, n):
                    ph = np.radians(90 * sstep(0.0, 0.45, t))
                    o = hp(0, yt + (y1 - yt) * t + 0.03 * (1 - t), zt + (z1 - zt) * t)
                    P.append(s.trace(o, unit((sg * np.sin(ph), -np.cos(ph), -0.15)), 0.4))
                sides.append(np.array(P))
            return np.concatenate([sides[1][::-1], sides[0][1:]])

        if k in BEAST:
            b = BEAST[k]
            L, r0, r1 = b["L"] * sl, b["r0"], b["r1"]
            y0, z0 = -0.075, -0.042
            yt, zt = -0.095 - L, -0.035 - b["drop"] * sl
            for sg in (1, -1):                                                   # the upper muzzle: two cones side by side, wider than tall
                cn((sg * 0.3 * r0, y0, z0), (sg * 0.3 * r1, yt, zt), 0.85 * r0, 0.85 * r1, 0.02)
            cn((0, -0.09, -0.004), (0, yt + 0.012, zt + 0.55 * r1), 0.013, 0.6 * r1, 0.012)   # the bridge from between the eyes
            e((0, -0.068, -0.047), (0.058, 0.045, 0.03), 0.02)                    # cheeks into the muzzle, below the eyes
            jw = b["jaw"]
            cn((0, -0.05, -0.086), (0, yt + 0.022, zt - r1 - 0.008), 0.032 * jw, 0.012 * jw, 0.02)   # lower jaw
            if b["pads"]:                                                       # cat whisker pads and a broad chin
                for sg in (1, -1):
                    e((sg * 0.022, yt + 0.006, zt - 0.006), (0.025, 0.021, 0.02), 0.012)
                e((0, yt + 0.02, zt - 0.034), (0.022, 0.018, 0.014), 0.012)
            SN["mouth"] = mouth_line(yt, zt - 0.86 * r1 - 0.004)
            SN["tip"] = s.trace(hp(0, yt + 0.03, zt + 0.25 * r1), (0, -1.0, 0.35), 0.4)
            SN["tusks"] = [hp(sg * 0.022, yt + 0.035, zt - r1 - 0.01) for sg in (1, -1)]
        elif k == "pig":
            yt = -0.1 - 0.09 * sl
            cn((0, -0.082, -0.05), (0, yt, -0.046), 0.04, 0.036, 0.02)            # low, clear of the eyes
            cn((0, yt + 0.004, -0.046), (0, yt - 0.016, -0.046), 0.043, 0.043, 0.004)
            yf, cf = hp(0, yt - 0.012, 0)[1], hp(0, yt - 0.012, -0.046)
            s.cut(lambda P, yf=yf, cf=cf: np.maximum(P[:, 1] - P.dtype.type(yf),
                                                       np.linalg.norm(P - cf.astype(P.dtype), axis=1) - P.dtype.type(0.08 * H)), 0.004)   # the flat disc face
            e((0, -0.068, -0.055), (0.056, 0.045, 0.028), 0.02)
            cn((0, -0.05, -0.086), (0, yt + 0.03, -0.084), 0.03, 0.022, 0.02)
            for sg in (1, -1):
                s.cut(ellipsoid(hp(sg * 0.015, yt - 0.012, -0.046), np.array((0.007, 0.008, 0.011)) * H), 0.003)   # nostrils
            SN["mouth"] = mouth_line(yt + 0.02, -0.08, n=12)
            SN["bare"] = (hp(0, yt - 0.03, -0.046), 0.047 * H)                    # the disc's face and rim are bare skin
            SN["tusks"] = [hp(sg * 0.03, yt + 0.035, -0.08) for sg in (1, -1)]
        elif k == "gorilla":
            cn((-0.054, -0.086, 0.031), (0.054, -0.086, 0.031), 0.017, 0.017, 0.018)  # the heavy brow ridge, over the eyes
            e((0, -0.07, 0.04), (0.068, 0.028, 0.018), 0.02)
            e((0, 0.005, 0.08), (0.02, 0.07, 0.04), 0.04)                         # a low crest along the crown
            e((0, -0.098, -0.072), (0.06, 0.045, 0.042), 0.025)                    # the jutting mouth
            e((0, -0.112, -0.03), (0.03, 0.018, 0.022), 0.012)                     # a broad flat nose
            for sg in (1, -1):
                s.cut(ellipsoid(hp(sg * 0.014, -0.128, -0.04), np.array((0.009, 0.008, 0.007)) * H), 0.003)   # nostrils
            P = []
            for t in np.linspace(-1, 1, 17):                                      # a wide mouth across the muzzle
                ph = np.radians(75 * t)
                P.append(s.trace(hp(0, -0.08, -0.074 - 0.01 * t * t), (np.sin(ph), -np.cos(ph), 0.0), 0.4))
            SN["mouth"] = np.array(P)
            SN["bare"] = "face"
        elif k == "ox":                                    # a bull: a long straight face to a broad, deep, flat-fronted bare muzzle
            yt = -0.165 - 0.04 * sl
            self._reeye((0.05, -0.052, 0.006), 0.0112 * self.eyes)       # small eyes set out at the sides of the head
            cn((0, -0.07, 0.03), (0, yt + 0.04, -0.018), 0.03, 0.046, 0.025)    # the long face from the poll down
            e((0, -0.06, -0.055), (0.062, 0.06, 0.042), 0.025)                    # jowls under the eyes
            e((0, yt + 0.04, -0.05), (0.058, 0.055, 0.052), 0.025)                # the muzzle, wide and deep
            e((0, yt + 0.012, -0.048), (0.056, 0.02, 0.046), 0.012)               # its broad flat front
            cn((0, -0.04, -0.092), (0, yt + 0.045, -0.094), 0.042, 0.034, 0.02)   # heavy lower jaw
            for sg in (1, -1):                                                    # wide comma nostrils on the front
                q = s.trace(hp(sg * 0.025, yt + 0.05, -0.04), (sg * 0.15, -1.0, 0.0), 0.4)
                s.cut(ellipsoid(q, np.array((0.0085, 0.008, 0.013)) * H, K.roty(-sg * 25)[:3, :3]), 0.003)
            SN["bare"] = (hp(0, yt - 0.005, -0.05), 0.052 * H)                    # the wet bare muzzle
            SN["mouth"] = mouth_line(yt + 0.012, -0.086, y1=-0.075, z1=-0.088, n=12)
            sep = s.trace(hp(0, yt + 0.04, -0.064), (0, -1.0, 0.0), 0.4)
            SN["ring"] = (sep + np.array([0, 0.004, -0.012]) * H, 0.017 * H)       # a ring through the septum, hanging low
        elif k == "frog":                                  # a toad: a wide flat head, a huge mouth round the front, bulging eyes
            yf = -0.155 - 0.03 * sl
            e((0, -0.045, -0.042), (0.118, 0.1 * sl, 0.052), 0.035)               # the broad flat head over the face
            e((0, -0.025, -0.084), (0.108, 0.09, 0.042), 0.035)                   # the jowls, a slack throat pouch under it
            z0 = hp(0, 0, 0.058)[2]
            s.cut(lambda P, z0=z0: (P.dtype.type(z0) - P[:, 2]), 0.03)           # the crown flattened
            self._reeye((0.06, -0.066, 0.03), 0.0175 * self.eyes, turret=1.35)    # eyes bulging up out of the top
            P = []
            for t in np.linspace(-1, 1, 23):                                      # the mouth: corner to corner round the snout
                ph = np.radians(102 * t)
                P.append(s.trace(hp(0, -0.04, -0.068 - 0.012 * t * t), (np.sin(ph), -np.cos(ph), 0.0), 0.4))
            P = np.array(P)
            s.cut(chain(P, list(0.0085 * H * (1 - 0.5 * np.abs(np.linspace(-1, 1, len(P)))))), 0.004)   # gaping: a deep wide lip line
            SN["mouth"] = P
            for sg in (1, -1):
                q = s.trace(hp(sg * 0.02, yf + 0.06, -0.02), (0, -1.0, 0.25), 0.4)
                s.cut(sphere(q, 0.0055 * H), 0.003)                               # small nostrils on the snout
        elif k == "goblinoid":                             # a bugbear: a goblin's face, not a beast's. A heavy scowling brow over
            yt = -0.118 - 0.02 * sl                        # deep-set eyes, a short broad flat nose, a jutting wide mouth, an underbite
            for sg in (1, -1):
                cn((sg * 0.008, -0.1, 0.025), (sg * 0.064, -0.075, 0.036), 0.017, 0.013, 0.014)   # brow ridge, low at the nose: a scowl
            e((0, -0.068, 0.045), (0.07, 0.03, 0.022), 0.02)                      # the forehead sloping back off the brow
            cn((0, -0.098, 0.002), (0, yt + 0.016, -0.024), 0.013, 0.014, 0.012)  # a short broad bridge
            e((0, yt + 0.008, -0.036), (0.04, 0.013, 0.013), 0.01)                 # the flat nose, wide at the wings, out past the fur
            for sg in (1, -1):
                e((sg * 0.027, yt + 0.016, -0.041), (0.014, 0.012, 0.011), 0.008)  # flared nostril wings
                s.cut(ellipsoid(hp(sg * 0.016, yt + 0.002, -0.045), np.array((0.008, 0.009, 0.006)) * H), 0.003)   # nostrils
            e((0, -0.09 - 0.012 * sl, -0.068), (0.064, 0.045, 0.034), 0.025)      # the muzzle: mouth and lips pushed forward
            for sg in (1, -1):
                e((sg * 0.052, -0.06, -0.022), (0.024, 0.022, 0.017), 0.02)       # broad cheekbones
            cn((0, -0.035, -0.096), (0, -0.112 - 0.012 * sl, -0.096), 0.042, 0.03, 0.02)   # a heavy underslung jaw
            P = []
            for t in np.linspace(-1, 1, 19):                                      # a wide mouth, its corners dragged down
                ph = np.radians(80 * t)
                P.append(s.trace(hp(0, -0.06, -0.08 - 0.014 * t * t), (np.sin(ph), -np.cos(ph), 0.0), 0.4))
            SN["mouth"] = np.array(P)
            SN["tip"] = s.trace(hp(0, yt + 0.03, -0.03), (0, -1.0, 0.1), 0.4)
            SN["bare"] = (hp(0, yt, -0.038), 0.026 * H)                          # the nose is bare dark skin
            SN["fangs"] = [P[13], P[5]]                                           # lower fangs (left, right) jut up from inside the lip (_extras)
        elif k == "vulture":                                                      # a small bald head; the beak is a part
            e((0, 0.025, 0.035), (0.066, 0.075, 0.062), 0.03)
        elif k == "spider":                                                       # a bulbous dome over a small low face
            e((0, 0.035, 0.035), (0.1, 0.12, 0.09), 0.05)
            e((0, -0.088, -0.068), (0.045, 0.032, 0.03), 0.02)
            P = []
            for t in np.linspace(-1, 1, 13):
                ph = np.radians(65 * t)
                P.append(s.trace(hp(0, -0.07, -0.075), (np.sin(ph), -np.cos(ph), 0.0), 0.4))
            SN["mouth"] = np.array(P)
        if SN["mouth"] is not None and k != "spider":
            s.cut(chain(SN["mouth"], list(0.0042 * H * (1 - 0.45 * np.abs(np.linspace(-1, 1, len(SN["mouth"])))))), 0.003)

    def _reeye(self, c, r, turret=0.0):
        """Beast snouts: the eyes moved to `c` (head units, left eye) at radius `r`: the old sockets filled, new ones cut
        with a rim of lids (turret: a dome that many eye radii round each eye, bulging out of the head first)."""
        s, H, hp = self.S, self.head, self.hp
        old = self.EYE
        for sg in (1, -1):
            s.add(sphere(hp(sg * old[0], old[1] + 0.003, old[2]), 0.0145 * H * self.eyes), 0.01, "head", 0.1)
        self.EYE = np.array(c, float); self.EYE_R = r
        for sg in (1, -1):
            q = hp(sg * c[0], c[1], c[2])
            if turret:
                s.add(sphere(q + np.array([sg * 0.12, 0.25, -0.3]) * r * H, turret * r * H), 0.012, "head", 0.1)
            s.cut(sphere(q + np.array([0, -0.15, 0]) * r * H, 1.12 * r * H), 0.005)
            s.add(torus(q + np.array([0, -0.28, 0.0]) * r * H, (sg * 0.25, -1.0, 0.15), 1.04 * r * H, 0.28 * r * H), 0.004, "head", 0.1)

    def _features(self):
        """Species features grown into or cut from the field: gaunt, hump, skull, rot (the ribs, claws, tusks, tongue and
        teeth they need are separate parts, made in build)."""
        s, T, H, hp, b = self.S, self.T, self.head, self.hp, self.bulk
        self.RIBS = []
        g = self.gaunt
        if g:
            for sg in (1, -1):
                s.cut(ellipsoid(hp(sg * 0.05, -0.05, -0.05), np.array((0.017, 0.022, 0.02)) * H * g), 0.012)          # hollow cheeks
                s.cut(ellipsoid(hp(sg * 0.088, -0.035, 0.035), np.array((0.012, 0.022, 0.02)) * H * g), 0.01)         # sunken temples
                s.cut(sphere(hp(sg * self.EYE[0], self.EYE[1] - 0.003, self.EYE[2] + 0.002), self.EYE_R * (1.0 + 0.3 * g) * H), 0.008)
                a = s.trace(np.array([sg * 0.03, 0.0, T + 0.548]), (0, -1.0, 0.15), 0.4)                             # collarbones
                c = s.trace(np.array([sg * 0.15 * self.shoulders, 0.0, T + 0.53]), (0, -1.0, 0.3), 0.4)
                s.add(cone(a + (0, 0.004, 0), c + (0, 0.006, 0), 0.008, 0.007), 0.006, "chest", 0.05)
            grooves = []                                                                    # the spaces between the ribs
            tr = s.only(lambda b_: (b_ or "").split(".")[0] in ("hips", "spine", "chest"))
            for i in range(6):
                z0 = T + 0.47 - 0.046 * i
                for sg in (1, -1):
                    pts = []
                    for ph in np.radians(np.linspace(8, 72, 9)):
                        z = z0 - 0.06 * (ph / math.radians(72))
                        pts.append(tr.trace(np.array([0, 0.01, z]), (sg * math.cos(ph), -math.sin(ph), 0.0), 0.5))
                    grooves.append(np.array(pts))
            yf = s.trace(np.array([0, 0.0, T + 0.16]), (0, -1.0, 0), 0.5)[1]
            for P in grooves:
                s.cut(chain(P, [0.0065 * g] * len(P)), 0.004)
            ry = 0.04 * g
            s.cut(ellipsoid((0, yf - ry + 0.018 * g, T + 0.16), (0.1 * math.sqrt(b), ry, 0.065)), 0.03)               # sunken belly
        if self.hump:
            h = self.hump; sh = self.shoulders
            s.add(ellipsoid((0, 0.06 + 0.02 * b, T + 0.5), (0.14 * sh * math.sqrt(b), 0.05 * b + 0.035 * h, 0.13)), 0.06, "chest", 0.1)
            s.add(ellipsoid((0, 0.095 + 0.01 * h, T + 0.59), (0.09 * sh, 0.045 + 0.015 * h, 0.07)), 0.05, "chest", 0.08)   # the nape rising behind the neck
        k = self.skull
        if k:
            for sg in (1, -1):
                s.cut(sphere(hp(sg * self.EYE[0], self.EYE[1] + 0.004, self.EYE[2]), self.EYE_R * (1.2 + 0.55 * k) * H), 0.006)   # empty sockets
                s.cut(ellipsoid(hp(sg * 0.045, -0.062, -0.054), np.array((0.017, 0.02, 0.02)) * H * k), 0.01)            # cheeks under the cheekbones
                s.cut(ellipsoid(hp(sg * 0.086, -0.03, 0.03), np.array((0.012, 0.02, 0.022)) * H * k), 0.01)              # temples
            s.cut(ellipsoid(hp(0, -0.112, -0.028), np.array((0.012, 0.03, 0.017)) * H * k), 0.004)                       # the nose rotted to a hole
        if self.tongue or self.skull:                                                       # a slack, open mouth
            s.cut(ellipsoid(hp(0, -0.094, -0.069), np.array((0.02 * self.mouth, 0.02, 0.0075)) * H), 0.004)
        trunk = s.only(lambda b_: (b_ or "").split(".")[0] in ("hips", "spine", "chest")) if self.rot else None   # rays must not reach the arms
        for i in range(int(self.rot)):                                                      # rotted holes with the ribs inside
            th, z, bone = ((315, T + 0.36, "chest"), (215, T + 0.24, "chest"), (55, T + 0.42, "chest"), (150, T + 0.3, "chest"))[i % 4]
            d = np.array([math.cos(math.radians(th)), math.sin(math.radians(th)), 0.0])
            for dz in (-0.04, 0.0, 0.04):                                                    # ribs just under the old surface
                pts = []
                for t in np.radians(np.linspace(th - 32, th + 32, 11)):
                    dd = np.array([math.cos(t), math.sin(t), 0.0])
                    pts.append(trunk.trace(np.array([0, 0.012, z + dz]), dd, 0.5) - dd * 0.016 + np.array([0, 0, -0.012 * (t - math.radians(th))]))
                self.RIBS.append((np.array(pts), bone))
            p = trunk.trace(np.array([0, 0.012, z]), d, 0.5)
            R = K.frame(np.zeros(3), d, (0, 0, 1.0))[:3, :3]
            s.cut(ellipsoid(p + d * 0.01, (0.075, 0.06, 0.045), R), 0.012)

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
        hv = self.head_vary
        self.HEADS_XF = []
        self.HEAD_OPS = [[] for _ in self.heads]                  # each head's own shape functions (people._one_head)
        for i, dx in enumerate(self.heads):                       # head_vary: each copy its own size and tilt about its neck
            sc = 1.0 + hv * (0.1 if i % 2 == 0 else -0.04)
            R_ = K.roty((-1 if dx < 0 else 1) * hv * (10.0 if i % 2 == 0 else 4.0))[:3, :3] @ K.rotx(hv * (6.0 if i % 2 else -4.0))[:3, :3]
            self.HEADS_XF.append((np.array([dx, 0, 0]), sc, R_))
        piv = np.array(self.N0)
        for o in self.S.ops:
            headish = (o[0] == "u" and o[3] in ("head", "neck")) or (o[0] == "c" and float(np.min(o[1](probe))) < 0.0)
            if headish:
                for i, (d, sc, R_) in enumerate(self.HEADS_XF):
                    if not hv:
                        ops.append((o[0], (lambda P, f=o[1], d=d: f(P - d.astype(P.dtype))), o[2], o[3], o[4]))
                    else:
                        Ri = R_.T.astype(K.F)
                        ops.append((o[0], (lambda P, f=o[1], d=d, sc=sc, Ri=Ri: f(((P - (piv + d).astype(P.dtype)) @ Ri.T) / K.F(sc) + piv.astype(P.dtype)) * K.F(sc)),
                                    o[2], o[3], o[4]))
                    self.HEAD_OPS[i].append(ops[-1][1])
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
        if self.snout in BEAST_KINDS:
            return 0.06 + 0.18 * self.snout_len
        return 0.0 if not self.snout else (0.14 * self.snout_len + 0.04)

    def _head(self):
        s, H, hp = self.S, self.head, self.hp
        jw, br, ns, ch = self.jaw, self.brow, self.nose, self.cheek

        def e(c, r, k=0.02):
            s.add(ellipsoid(hp(*c), np.array(r) * H), k, "head", 0.1)

        def sp(c, r, k=0.02):
            s.add(sphere(hp(*c), r * H), k, "head", 0.1)
        e((0, 0.014, 0.02), (0.077, 0.096, 0.092), 0.03)                                   # brain case
        if self.cranium:                                                                   # the skull drawn out, back and up
            c_ = self.cranium; R_ = K.rotx(28)[:3, :3]
            s.add(ellipsoid(hp(0, 0.025 + 0.035 * c_, 0.03 + 0.02 * c_), np.array((0.07, 0.088 + 0.024 * c_, 0.078)) * H, R_), 0.04, "head", 0.1)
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
        if not self.noseless:
            s.add(cone(hp(0, -0.094 + 0.004 * sn, 0.006), hp(0, -0.116 - 0.004 * (ns - 1) + 0.011 * sn, -0.034 + 0.005 * sn), 0.009 * H, 0.0105 * ns * H), 0.012, "head", 0.1)   # nose
            sp((0, -0.120 - 0.006 * (ns - 1) + 0.012 * sn, -0.037 + 0.006 * sn), 0.0122 * ns, 0.008)
            e((0, -0.087, -0.051), (0.015, 0.012, 0.012), 0.012)                           # between nose and lip
            for sg in (1, -1):
                sp((sg * 0.0135 * ns, -0.107, -0.041), 0.0095 * ns, 0.006)                 # wings of the nose
        lp = self.lips
        mw = self.mouth
        up = ellipsoid(hp(0, -0.097, -0.0625), np.array((0.024 * mw, 0.011, 0.0068 * lp)) * H)
        lo = ellipsoid(hp(0, -0.095, -0.0755), np.array((0.021 * mw, 0.011, 0.0078 * lp)) * H)
        if not self.blank:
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
        self.EYE = np.array([0.0315, -0.0705 + 0.0122 * (self.eyes - 1) - self.eye_fwd, 0.003]); self.EYE_R = 0.0122 * self.eyes   # a bigger eye sits deeper
        for sg in (1, -1):
            c = hp(sg * self.EYE[0], self.EYE[1], self.EYE[2])
            if self.eye_shape:                                                             # an almond socket, the eye fills it
                s.cut(ellipsoid(c + (0, -0.002 * H, 0), np.array(self.almond(1.0)) * 0.0128 * H * self.eyes, self.almond_R(sg)), 0.005)
                continue
            s.cut(sphere(c + (0, -0.002 * H, 0), 0.0138 * H * self.eyes), 0.007)                                              # socket
            s.add(torus(c + np.array([0, -0.0035, 0.0]) * H, (sg * 0.16, -1.0, 0.0), 0.0128 * H * self.eyes, 0.0034 * H), 0.004, "head", 0.1)   # rim of the lids
        mouth = []
        for t in np.linspace(0, 1, 9):                                                     # the line between the lips
            x = 0.026 * t * self.mouth
            o = hp(x, -0.03, -0.0692 - 0.0015 * t * t)
            mouth.append(s.trace(o, (0.25 * t, -1.0, 0.0), 0.2) + np.array([0, 0.0012, 0]))
        mouth = np.array(mouth)
        self.MOUTH = mouth
        for sg in ((1, -1) if not self.blank else ()):
            s.cut(chain(mouth * (sg, 1, 1), list(0.0024 * H * np.linspace(1.0, 0.45, len(mouth)))), 0.0025)   # fading out at the corners
            if self.noseless:                                                              # two slits, leaning together at the top
                nz = s.trace(hp(sg * 0.008, -0.05, -0.034), (0, -1.0, 0.0), 0.2)
                s.cut(ellipsoid(nz, np.array((0.0022, 0.006, 0.0095)) * H, K.roty(-sg * 18)[:3, :3]), 0.002)
                continue
            nz = s.trace(hp(0, -0.09, -0.043), (sg * 0.36, -1.0, -0.42), 0.2)
            s.cut(sphere(nz, 0.0042 * H * ns), 0.002)                                      # nostril

    def _per_head(self, P):
        """Points made on the first head, copied onto every head (heads=): moved, scaled and tilted like that head."""
        if not self.heads:
            return [P]
        out = []
        for d, sc, R_ in (getattr(self, "HEADS_XF", None) or [(np.array([dx, 0, 0]), 1.0, np.eye(3)) for dx in self.heads]):
            piv = np.array(self.N0)
            out.append(((P - piv) * sc) @ R_.T + piv + d)
        return out

    # ------------------------------------------------------------ regions
    def neck_z(self):
        return self.N0[2] + 0.03

    def seam_z(self, P):
        """Height of the seam between the body and head meshes over points P: level round the neck (neck_z + split),
        rising 1.5:1 out over the shoulders. A level seam met broad shoulders at a grazing angle: their tops hover
        round neck_z, so the head mesh ran out over them in a thin wedge that the export decimated into zero-length
        edges carrying different weights (posed, they opened 1e4x and ruled stretch.py's p999)."""
        x0 = 0.06 * self.neck + 0.012
        d = np.min([np.abs(P[:, 0] - P.dtype.type(c)) for c in (list(self.heads) or [0.0])], 0)
        return (self.neck_z() + self.split + 1.5 * np.maximum(d - x0, 0.0)).astype(P.dtype)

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

    def leg_clip(self):
        """A clip (keep where negative) opening a thin slot between the legs from just under the crotch to the floor, or
        None. Bulky legs, and shells grown over them (trousers, greaves, a fur pelt), meet at the midline from the knees
        up; the mesh bridged them there with verts split between thigh.L and thigh.R, and every stride tore those edges
        10-30x, so the UAL clips were rejected (werebeasts, golems, giants). Slim legs never reach the slot: no change."""
        if self.legless or not self.leg_gap:
            return None
        g, zc = self.leg_gap, self.T - 0.1
        return lambda P: np.minimum(g - np.abs(P[:, 0]), zc - P[:, 2]).astype(P.dtype)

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
        tip = self.arm_pt((self.W + 0.2 * self.hands * max(1.0, self.finger_len), 0, 0))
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
        gap = self.leg_clip()
        if gap is not None and any(keep(f"{b}.{S}") for b in ("thigh", "shin") for S in ("L", "R")):
            clips = list(clips) + [gap]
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
    def _skin_mesh(self, V, Q, attrs):
        """Finishing touches on a skin mesh (body, hand or head): a sculpted roughness (lumpy) and the patchwork attrs."""
        if self.lumpy:                                                     # broad thumb-pressed dents, none on the soles
            a = self.lumpy * sstep(0.0, 0.06, V[:, 2])
            n = K.vertex_normals(V, Q)
            V = V + n * (a * (0.6 * K.lumps(V, 15.0, 21, 7) + 0.4 * K.lumps(V, 36.0, 22, 7)))[:, None]
        if self.warts:                                                     # round warts all over, finer on the hands and face
            f1, _, _ = K.worley((V / 0.034).astype(K.F), 31)
            f2, _, _ = K.worley((V / 0.017).astype(K.F), 32)
            w = self.warts * (sstep(0.42, 0.12, f1) + 0.45 * sstep(0.4, 0.1, f2)) * sstep(0.0, 0.05, V[:, 2])
            for sg in (1, -1):                                             # none on the lids round the eyes
                er = self.EYE_R * self.head
                w = w * sstep(1.3 * er, 2.2 * er, np.linalg.norm(V - self.hp(sg * self.EYE[0], self.EYE[1], self.EYE[2]), axis=1))
            w = w * sstep(0.01, 0.035, np.abs(V[:, 2] - self.seam_z(V)))   # smooth where the head and body meshes overlap
            V = V + K.vertex_normals(V, Q) * w[:, None]
        if self.patches:
            pid = self._patch_id(V)
            e = np.concatenate([Q[:, [0, 1]], Q[:, [1, 2]], Q[:, [2, 3]], Q[:, [3, 0]]])
            cut = pid[e[:, 0]] != pid[e[:, 1]]
            seam = np.zeros(len(V)); seam[e[cut].ravel()] = 1.0
            attrs = dict(attrs, patch=pid, seam=seam)
            self._seams.append((V, K.vertex_normals(V, Q), e[cut]))
        return V, attrs

    def _patch_id(self, V):
        c = self.patches
        W = V + 0.3 * c * np.stack([K.lumps(V, 7.0 / c, s_, 3) for s_ in (31, 32, 33)], 1)        # wandering borders
        C = np.floor(W / c).astype(np.int64)
        h = (C[:, 0] * 73856093) ^ (C[:, 1] * 19349663) ^ (C[:, 2] * 83492791)
        return (np.abs(h) % 3) / 2.0

    def _extras(self, arm):
        """The hard bits of the species features as parts: claws, tusks, teeth, a tongue, ribs in the rotted holes, stitches."""
        pre, H, hp = self.prefix, self.head, self.hp
        out = []
        horn = None
        if self.claws:
            mat = K.flat(f"{pre}_Claw", (0.03, 0.025, 0.018), 0.35, coat=0.5)
            p = Part(f"{pre}_Claws")
            for S, sg in (("L", 1), ("R", -1)):
                for fg, pts in self.FINGERS.items():
                    a, b_ = self.arm_pt(pts[2], sg), self.arm_pt(pts[3], sg)
                    d = unit(b_ - a); dn = unit(self.arm_R(sg) @ np.array([0, 0, -1.0]))
                    L = self.claws * self.hands * (0.7 if fg == "thumb" else 1.0)
                    r0 = self.FRAD[fg][3] * 0.85
                    path = K.smooth_path([b_ - d * r0, b_ + d * L * 0.5 + dn * L * 0.08, b_ + d * L * 0.85 + dn * L * 0.4], 8)
                    p.add(K.tube(path, np.linspace(r0, r0 * 0.08, 8), 8), mat, bone=f"{fg}.03.{S}")
            out.append(p.object(arm, sharp=45))
        if self.tusks or self.skull:
            horn = K.flat(f"{pre}_Tusk", (0.5, 0.45, 0.33), 0.45, coat=0.3)
        if self.tusks:
            p = Part(f"{pre}_Tusks")
            t = self.tusks
            SN = getattr(self, "SNOUT", None)
            for sg, j in ((1, 0), (-1, 1)):
                if SN and SN.get("fangs"):                                 # goblinoid: lower fangs from inside the lip, up past the upper lip
                    b0 = np.asarray(SN["fangs"][j], float)
                    pts = [b0 + np.array([0, 0.006, -0.012]) * H, b0 + np.array([sg * 0.002, -0.002, 0.004]) * H * t,
                           b0 + np.array([sg * 0.005, -0.006, 0.02]) * H * t, b0 + np.array([sg * 0.007, -0.006, 0.034]) * H * t]
                    rr = np.linspace(0.0085, 0.0012, 12) * H * (0.75 + 0.25 * t)
                elif SN and SN.get("tusks"):                               # boar tusks: out of the jaw, curving up past the snout
                    b0 = SN["tusks"][j]
                    pts = [b0 + np.array([0, 0.01, -0.01]) * H, b0 + np.array([sg * 0.015, -0.006, 0.012]) * H * t,
                           b0 + np.array([sg * 0.035, -0.012, 0.045]) * H * t, b0 + np.array([sg * 0.038, 0.004, 0.075]) * H * t]
                    rr = np.linspace(0.012, 0.002, 12) * H * (0.75 + 0.25 * t)
                else:
                    pts = [hp(sg * 0.027 * self.mouth, -0.075, -0.088), hp(sg * 0.031 * self.mouth, -0.1, -0.07),
                           hp(sg * 0.037 * self.mouth, -0.108, -0.07 + 0.045 * t), hp(sg * 0.043 * self.mouth, -0.1, -0.07 + 0.07 * t)]
                    rr = np.linspace(0.011, 0.0015, 12) * H * (0.7 + 0.3 * t)
                for P_ in self._per_head(np.array(pts)):
                    p.add(K.tube(K.smooth_path(P_, 12), rr, 10), horn, bone="head")
            out.append(p.object(arm, sharp=45))
        if self.skull:                                                     # the lips shrunk back off the teeth
            p = Part(f"{pre}_Teeth")
            M = self.MOUTH
            tf = 1.0 + 0.6 * max(0.0, self.skull - 1.0)                    # a stronger skull bares bigger teeth
            for sg in (1, -1):
                for q in M[:-1]:
                    for dz in (0.0042, -0.0042):
                        p.add(K.ball(q * np.array([sg, 1, 1]) + np.array([0, -0.0015 * tf, dz * H * tf]), 0.0042 * H * tf, 8, squash=(0.75, 0.8, 1.3)), horn, bone="head")
            out.append(p.object(arm))
        if self.skull and self.hollows:                                    # black inside the sockets, the nose hole and the mouth
            mat = K.flat(f"{pre}_Hollow", (0.004, 0.0035, 0.0035), 0.9)
            p = Part(f"{pre}_Hollows")
            k = self.skull
            rs = self.EYE_R * (1.2 + 0.55 * k) * H
            for sg in (1, -1):
                c = hp(sg * self.EYE[0], self.EYE[1] + 0.004, self.EYE[2]) + np.array([0, 0.55 * rs, 0])
                p.add(K.ball(c, 0.7 * rs, 16), mat, bone="head")
            p.add(K.ball(hp(0, -0.094, -0.03), 0.0095 * k * H, 12, squash=(0.9, 1.0, 1.3)), mat, bone="head")
            p.add(K.ball(hp(0, -0.08, -0.069), 0.012 * H, 12, squash=(1.6 * self.mouth, 1.0, 0.7)), mat, bone="head")
            out.append(p.object(arm))
        SN = getattr(self, "SNOUT", None)
        if self.nosepad and self.snout:                                    # a wet black nose pad on the end of the muzzle
            mat = K.flat(f"{pre}_NosePad", self.nosepad_col, 0.25, coat=0.7)
            r = self.nosepad * H
            p = Part(f"{pre}_NosePad")
            if SN and SN.get("tip") is not None:                           # beast snouts: on the tip, with two nostrils
                q = SN["tip"]
                p.add(K.ball(q + np.array([0, 0.45 * r, 0.0]), r, 16, squash=(1.3, 0.85, 0.8)), mat, bone="head")
            else:
                q = self.S.trace(hp(0, -0.06, -0.045), (0, -1.0, 0.12), 0.4)
                p.add(K.ball(q + np.array([0, -0.25 * r, 0.1 * r]), r, 16, squash=(1.35, 0.75, 0.8)), mat, bone="head")
            out.append(p.object(arm))
        if SN and SN["kind"] == "frog" and SN.get("mouth") is not None:   # a dark line in the toad's deep lip groove
            M = np.asarray(SN["mouth"], float)
            o = self.hp(0, -0.04, -0.07)
            M = M - (M - o) / np.linalg.norm(M - o, axis=1)[:, None] * 0.004 * H
            path = K.smooth_path(M, 40)
            rr = 0.0058 * H * (1 - 0.55 * np.abs(np.linspace(-1, 1, len(path))))
            mat = K.flat(f"{pre}_Mouth", (0.025, 0.005, 0.005), 0.6)
            out.append(Part(f"{pre}_MouthLine").add(K.tube(path, rr, 8), mat, bone="head").object(arm))
        if self.nose_ring and SN and SN.get("ring") is not None:          # a metal ring through the septum (bulls)
            c, r = SN["ring"]; r = r * self.nose_ring
            a = np.linspace(0, 2 * np.pi, 33)
            path = c + np.stack([np.zeros_like(a), r * np.sin(a), r * np.cos(a)], 1)
            mat = K.flat(f"{pre}_NoseRing", (0.55, 0.38, 0.12), 0.3, metal=1.0)
            p = Part(f"{pre}_NoseRing").add(K.tube(path, 0.0042 * H * self.nose_ring, 8, caps=False), mat, bone="head")
            out.append(p.object(arm))
        if SN and SN["kind"] == "vulture":                                  # a long hooked beak, narrow from the side
            mat = K.flat(f"{pre}_Beak", self.beak_col, 0.35, coat=0.4)
            L = self.snout_len
            p = Part(f"{pre}_Beak")
            pts = [hp(0, -0.02, -0.03), hp(0, -0.07, -0.034), hp(0, -0.11, -0.035), hp(0, -0.17 - 0.03 * L, -0.04), hp(0, -0.215 - 0.05 * L, -0.055),
                   hp(0, -0.228 - 0.05 * L, -0.08), hp(0, -0.215 - 0.05 * L, -0.1)]
            path = K.smooth_path(pts, 24)
            rr = H * np.concatenate([np.full(4, 0.048), np.linspace(0.048, 0.022, 10), np.linspace(0.02, 0.003, 10)])
            p.add(K.tube(path, rr, 12, up=(1.0, 0, 0), squash=0.62), mat, bone="head")
            low = K.smooth_path([hp(0, -0.04, -0.06), hp(0, -0.085, -0.062), hp(0, -0.13, -0.066), hp(0, -0.175 - 0.03 * L, -0.07)], 12)
            p.add(K.tube(low, np.linspace(0.026, 0.006, 12) * H, 10, up=(1.0, 0, 0), squash=0.6), mat, bone="head")
            dark = K.flat(f"{pre}_Cere", tuple(c * 0.35 for c in self.beak_col), 0.5)
            for sg in (1, -1):                                             # nostril slits at the base
                p.add(K.ball(hp(sg * 0.017, -0.125, -0.02), 0.006 * H, 8, squash=(0.5, 1.6, 0.8)), dark, bone="head")
            out.append(p.object(arm, sharp=40))
        if self.mandibles:                                                  # hooked spider mandibles closing under the mouth
            mat = K.flat(f"{pre}_Mandible", (0.03, 0.02, 0.025), 0.3, coat=0.6)
            m = self.mandibles
            p = Part(f"{pre}_Mandibles")
            for sg in (1, -1):
                pts = [hp(sg * 0.03, -0.075, -0.07), hp(sg * 0.042, -0.11, -0.085), hp(sg * 0.034, -0.13 * m, -0.115 * m),
                       hp(sg * 0.012, -0.12 * m, -0.135 * m)]
                path = K.smooth_path(pts, 16)
                p.add(K.tube(path, np.linspace(0.016, 0.002, 16) * H * m, 10), mat, bone="head")
            out.append(p.object(arm, sharp=40))
        if self.tongue:
            mat = K.flat(f"{pre}_Tongue", (0.1, 0.018, 0.03), 0.3, coat=0.6)
            L = self.tongue
            pts = [hp(0, -0.075, -0.07), hp(0, -0.1, -0.074), hp(0.004, -0.114, -0.092), hp(0.008, -0.112, -0.115),
                   hp(0.012, -0.104, -0.118) + np.array([0.0, -0.012, -L * 0.8])]
            path = K.smooth_path(pts, 16)
            p = Part(f"{pre}_Tongue").add(K.tube(path, np.linspace(0.02, 0.011, 16) * H, 10), mat, bone="head")
            out.append(p.object(arm))
        if self.RIBS:
            mat = K.flat(f"{pre}_Bone", (0.42, 0.37, 0.27), 0.6)
            p = Part(f"{pre}_Ribs")
            for P, bone in self.RIBS:
                p.add(K.tube(K.smooth_path(P, 20), 0.009, 8), mat, bone=bone)
            out.append(p.object(arm))
        if self.patches and self._seams:                                  # cross stitches over the seams between the patches
            mat = K.flat(f"{pre}_Thread", (0.012, 0.01, 0.01), 0.7)
            p = Part(f"{pre}_Stitches")
            taken = set()
            for V, Nn, E in self._seams:
                for a, b_ in E:
                    m = (V[a] + V[b_]) / 2
                    key = tuple(np.floor(m / 0.05).astype(int))       # a stitch every ~5 cm (each is a closed piece in the game mesh)
                    if key in taken:
                        continue
                    taken.add(key)
                    t = unit(V[b_] - V[a]); n = unit(Nn[a] + Nn[b_])
                    pts = np.array([m - t * 0.016 + n * 0.0005, m + n * 0.003, m + t * 0.016 + n * 0.0005])
                    TV, TF = K.tube(pts, 0.0026, 4)
                    p.add((TV, TF), mat, weights=self.weights(TV))
            out.append(p.object(arm))
        return out

    def build(self, arm, skin, eye, mark=1.0, lipcol=True):
        """Makes the skin (body, head, hands) and the eyes. `mark`: how strongly body markings show (skin material)."""
        import time
        S_, pre, fast = self.S, self.prefix, self.fast; t0 = time.time()
        self._seams = []
        zc = self.neck_z() + self.split
        gl, gr = self.hand_region(1), self.hand_region(-1)
        gap = self.leg_clip()
        body = Offset(S_, 0.0, [lambda P: P[:, 2] - (self.seam_z(P) + 0.004), lambda P: -gl(P), lambda P: -gr(P)] + ([gap] if gap else []))
        lo, hi = self.box()
        V, Q = body.mesh(lo, hi, 0.006 if fast else 0.003, band=8)
        V, at = self._skin_mesh(V, Q, {"mark": np.full(len(V), mark)})
        out = [Part(f"{pre}_Body").add((V, Q), skin, weights=self.weights(V), attrs=at).object(arm)]
        print("  body", len(V), "verts", round(time.time() - t0, 1), "s", flush=True)
        for S, sg, g in (("L", 1, gl), ("R", -1, gr)):
            hand = Offset(S_, 0.0, [lambda P, g=g: g(P) - 0.004])
            c = self.arm_pt((self.W + 0.08 * self.hands, 0, 0), sg); rad = 0.17 * self.hands * max(1.0, 0.5 + 0.5 * self.finger_len)
            V, Q = hand.mesh(c - rad, c + rad, 0.003 if fast else 0.0016, band=8)
            palm = sstep(0.2, 0.8, K.vertex_normals(V, Q) @ (self.arm_R(sg) @ np.array([0, 0, -1.0])))
            V, at = self._skin_mesh(V, Q, {"mark": mark * (1 - palm)})
            out.append(Part(f"{pre}_Hand_{S}").add((V, Q), skin, weights=self.weights(V), attrs=at).object(arm))
        print("  hands", round(time.time() - t0, 1), "s", flush=True)
        head = Offset(S_, 0.0, [lambda P: (self.seam_z(P) - 0.004) - P[:, 2]])
        H = self.head
        hx = max([abs(x) for x in self.heads] + [0.0]) + 0.03 * self.head_vary
        lo = self.HC + np.array([-0.13, -0.16 - self.snout_reach(), 0]) * H - np.array([hx, 0, 0]); lo[2] = zc - 0.012
        hi = self.HC + np.array([0.13, 0.14 + 0.05 * self.cranium, 0.13 + 0.03 * self.cranium]) * H + np.array([hx, 0, 0])
        # the head mesh takes everything above the seam; where that reaches past the skull's box (broad shoulders rose
        # past a level seam) the box cut it open: a slit between body and head, and open edges that the export split
        # and decimated to zero-length edges. Grow the box round all of the body in the band just above the seam.
        G = np.stack(np.meshgrid(np.linspace(-0.7, 0.7, 141), np.linspace(-0.4, 0.4, 81), np.linspace(zc - 0.006, zc + 0.12, 15),
                                 indexing="ij"), -1).reshape(-1, 3).astype(K.F)
        G = G[head(G) < 0.004]
        if len(G):
            lo[:2] = np.minimum(lo[:2], G[:, :2].min(0) - 0.03); hi[:2] = np.maximum(hi[:2], G[:, :2].max(0) + 0.03)
        V, Q = head.mesh(lo, hi, 0.004 if fast else 0.002, band=8)
        lip = sstep(0.0022, 0.0, self.lipf(V.astype(K.F))) if lipcol else np.zeros(len(V))
        face = sstep(0.02, -0.03, (V[:, 1] - self.HC[1]) / H) * sstep(0.17 * H + hx, 0.12 * H + hx, np.abs(V[:, 0]))   # not the shoulders
        V, at = self._skin_mesh(V, Q, {"mark": mark * (1 - 0.8 * face), "lip": lip})
        p = Part(f"{pre}_Head").add((V, Q), skin, weights=self.weights(V), attrs=at)
        er = self.EYE_R * H * self.eye_r
        lids = self.eye_r >= 0.8 and not self.blank and not self.skull and not self.eye_shape
        for sg, ec in [(sg_, ec_[0]) for sg_ in (1, -1) for ec_ in self._per_head(self.hp(sg_ * self.EYE[0], self.EYE[1], self.EYE[2])[None])]:
            look = unit((sg * 0.07, -1.0, 0.0))
            Fm = K.frame(ec, look, (0, 0, 1))
            if self.eye_shape:                                                             # X up, Y across (as K.frame), squashed
                ra, ru, _ = self.almond(1.0); R_ = self.almond_R(sg)
                Fm = np.eye(4); Fm[:3, 0] = R_[:, 1] * ru; Fm[:3, 1] = -R_[:, 0] * ra; Fm[:3, 2] = look; Fm[:3, 3] = ec
            t = np.linspace(0, np.pi, 20)[1:-1]
            EV, EF = K.lathe(np.stack([np.sin(t) * er, np.cos(t) * er], 1)[::-1], 24)
            EV[-2] = (0, 0, -er); EV[-1] = (0, 0, er)
            ang = np.arccos(np.clip(EV[:, 2] / er, -1, 1))
            p.add((K.xf(EV, Fm), EF), eye, bone="head", attrs={"eye": ang})
            if not lids:
                continue
            u, v = np.meshgrid(np.linspace(-1.2, 1.2, 16), np.linspace(0.0, 1.0, 8), indexing="ij")
            side = unit(np.cross((0, 0, 1.0), look)); Fl = np.eye(4)
            Fl[:3, 0] = side; Fl[:3, 1] = np.cross(look, side); Fl[:3, 2] = look; Fl[:3, 3] = ec
            for lo_, sgn in ((self.lid, 1.0), (self.lid_low, -1.0)):                       # upper lid, lower lid
                el = np.radians(lo_ + (82 - lo_) * v) * sgn
                loc = np.stack([np.cos(el) * np.sin(u), np.sin(el), np.cos(el) * np.cos(u)], -1) * (er + 0.0012 * H)
                G = K.xf(loc.reshape(-1, 3), Fl).reshape(16, 8, 3)
                LV, LF = K.sheet(G, 0.002 * H, flip=(sgn < 0))
                p.add((LV, LF), skin, bone="head", attrs={"mark": np.zeros(len(LV)), "lip": np.zeros(len(LV))})
        if self.eye_cluster:                                                               # small eyes clustered over the brow
            spots = [(0.018, 0.03, 0.8), (-0.018, 0.03, 0.8), (0.047, 0.02, 0.7), (-0.047, 0.02, 0.7), (0.0, 0.055, 0.6),
                     (0.03, 0.058, 0.55), (-0.03, 0.058, 0.55), (0.06, -0.006, 0.6), (-0.06, -0.006, 0.6)][:self.eye_cluster]
            for x, z, r in spots:
                d = unit((x * 4.0, -1.0, 0.2))
                q = S_.trace(self.hp(x * 0.6, -0.02, z), d, 0.4)
                rr = r * self.EYE_R * H
                p.add(K.ball(q - d * 0.35 * rr, rr, 12), eye, bone="head", attrs={"eye": np.full(len(K.ball(q, rr, 12)[0]), 0.5)})
        out.append(p.object(arm))
        print("  head", round(time.time() - t0, 1), "s", flush=True)
        out += self._extras(arm)
        return out
