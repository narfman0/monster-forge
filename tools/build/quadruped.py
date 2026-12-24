"""A four-legged body for creatures built in code: one furred (or scaled, or bare) skin, one skeleton, any build.

    Q = Quad("Wol", height=0.8, length=0.62, ...)            # see DEFAULTS
    arm = K.armature("Wol_Rig", Q.bones())
    Q.build(arm, skin_material, eye_material, claw_material, tone=..., accent=...)

Modelled at real size in metres (Z up, facing -Y, the creature's left is +X), standing square. Every primitive is
tagged with its bone, so skin weights come from the same shapes. Bone names are the monster-forge standard
quadruped skeleton (tools/quadcanon.py): root, pelvis, spine_01..02, chest, neck_01..02, head, tail_01..N, and per leg
(front_l, front_r, hind_l, hind_r) shoulder|hip, upper, lower, ankle, foot; the anim stage drives these with the
quadruped mocap (fox, horse or dragon motion, tools/anim_quad.py).
Legs: "digitigrade" (dogs, cats: on the toes, hock and wrist high), "plantigrade" (bears: the whole sole down),
"unguligrade" (horses, deer: on a hoof, long cannon bone).
A recipe can add to Q.S (the body Shape) before build: horns, manes, beaks, plates, extra muscles.
"""
import math
import numpy as np
import kit as K
from kit import A, Shape, Part, Offset, sphere, ellipsoid, cone, chain, torus, sstep, unit

MIR = np.array([-1.0, 1.0, 1.0])
DEFAULTS = dict(
    height=0.80,            # ground to the top of the withers (skin, before fur)
    length=0.62,            # shoulder joint to hip joint along the body
    bulk=1.0, chest=1.0, waist=0.78, hips=1.0, belly=0.0, depth=1.0, # widths / depths; depth < 1: a shallower trunk on longer legs
    neck=0.30, neck_up=38.0, neck_r=1.0,                            # neck length (m), angle above level, thickness
    head=1.0, muzzle=1.0, muzzle_w=1.0, cranium=1.0, head_down=14.0, # head size, muzzle length / width, skull, head tilt
    ears=1.0, ear_shape="point", eyes=1.0, nose=1.0, jowl=0.0, head_style="canine",   # "none": the recipe makes the head
                                 # opt-in head styles with their own skull and face (FACES): "felid", "baboon", "camel", "suid",
                                 # "mastiff", "caprine"; the default "canine" pieces read as a round bear dome on those species
    mouth_n=0,                   # >0: points on each lip line in place of the head style's (canine 12 reads as a row of teeth
                                 # on a big-headed small build: weasel 30); 0: the style's
    legs="digitigrade", leg_len=1.0, leg_r=1.0, paws=1.0, toes=4, stance=1.0,
    wrist=1.0,                   # <1: slimmer wrists and hocks (the lower leg's end, the ankle and hock pieces) under a thick
                                 # furred leg: a weasel's thick wrist skin sank through the floor as the run flexed it; 1: off
    leg_gap=0.0,                 # 1: spread lower legs fused to their pair (opt-in: by default it hollowed the rat and weasel
                                 # into rings and bloated elephant/hippo/rhino/mammoth rumps)
    forearm_clear=0.0,           # 0..1: push the forelegs out of a deep ribcage (fused skin tears in motion); dragons use 1
    croup_drop=0.0,              # >0 (x u): lower the croup, rump, hip joints and tail root, the back sloping down from the
                                 # withers to the tail (elephants, mammoths); off: 0
    thigh=0.0,                   # >0: radius factor of the hind leg from hip to knee in place of leg_r*sqrt(bulk) (off: 0). Pillar-
                                 # legged heavyweights (leg_r ~2, bulk ~2) grew a ~1 m round thigh standing above the croup as a ball
    junction=2.5, midline=0.05,  # skin weights where a leg meets the trunk (see weights): blend widening, midline fade (x u)
    junction_all=0.0,            # 1: that junction covers the whole leg, not just shoulder/hip and upper: a belly or flank hanging
                                 # below the elbow and knee (pillar beasts, bears, deep-chested dogs) met the forearm and shin
                                 # there, and the run tore it (hippo 10x); off: 0
    knee=1.0,                    # >1: soften the upper/lower leg split the same way (gallop stifles tore at the inner gaskin); 1: off
    tail_clear=0.0,              # >0: the tail bones let go of skin the rump is nearer to (a short tail hanging on a shaggy rump
                                 # dragged it, mammoth run); off: 0
    pillar=0.0,                  # 1: graviportal (elephants): straight column legs under a deep flat-sided trunk, round column feet
                                 # with `toes` nails on the front (hind: toes - 1), the rump falling straight into the hind legs;
                                 # leg_r then scales the column radii directly (1: an elephant's). Off: 0
    toes_hind=-1, nail=1.0,      # pillar feet: hind nail count (-1: toes - 1, an elephant's) and nail size (rhino 3 + 3, big)
    splay=0.0,                   # >0: forelegs sprawl out from the elbow down (ceratopsians, ankylosaurs); off: 0
    leg_blend=0.0,               # >0: cap the leg pieces' blends at leg_blend x u (tiny builds: weasel, rat ~0.06). Off: 0 (the
                                 # general 0.2u cap): on a weasel the dozen thin leg pieces' 0.2u blends compounded into fat stumps
    equine=0.0,                  # 1: a horse's build (deep straight-bellied barrel, round quarters, deep flat neck, long wedge head)
    tail=0.46, tail_r=1.0, tail_droop=55.0, tail_bones=5, tail_lift=20.0,
    fur=0.022, fur_cell=0.03, fur_stretch=2.4, ruff=1.5, tail_fur=1.9, leg_fur=0.5, face_fur=0.45,
)
LEGS = ("front_l", "front_r", "hind_l", "hind_r")
# where the head features go (head units, see Quad.hp): FACE0 is the canine default; FACES the opt-in species heads
FACE0 = dict(nose_up=-0.1, nose_r=(0.19, 0.15, 0.14), mouth_f=0.95, mouth_tip=0.0, mouth_up=-0.27, mouth_n=12, eye=(1.0, 0.12, 0.24), eye_side=0.6,
             eye_lift=0.08, ear=(0.6, 0.3, 0.2), ear_dir=(1.0, 0.38, -0.15))
FACES = {
    "felid": dict(mouth_n=30, nose_up=-0.02, nose_r=(0.21, 0.08, 0.13), mouth_f=1.05, mouth_up=-0.31, eye=(1.02, 0.14, 0.17), eye_side=0.3, eye_lift=0.06,
                  ear=(0.55, 0.3, 0.16), ear_dir=(1.0, 0.45, -0.2)),
    "baboon": dict(mouth_n=30, nose_up=-0.12, nose_r=(0.2, 0.14, 0.16), mouth_f=1.1, mouth_up=-0.36, eye=(1.0, 0.13, 0.15), eye_side=0.25, eye_lift=0.0,
                   ear=(0.42, 0.36, 0.05), ear_dir=(0.6, 0.8, -0.4)),
    "camel": dict(mouth_n=30, nose_up=-0.08, nose_r=(0.12, 0.1, 0.08), mouth_f=0.9, mouth_tip=-0.1, mouth_up=-0.36, eye=(0.85, 0.18, 0.15), eye_side=1.0,
                  eye_lift=0.12, ear=(0.35, 0.28, 0.18), ear_dir=(1.0, 0.5, -0.5)),
    "suid": dict(mouth_n=30, nose_up=-0.12, nose_r=(0.17, 0.06, 0.15), mouth_f=0.95, mouth_tip=-0.25, mouth_up=-0.3, eye=(0.92, 0.22, 0.14), eye_side=0.85,
                 eye_lift=0.12, ear=(0.45, 0.28, 0.22), ear_dir=(1.0, 0.45, -0.1)),
    "mastiff": dict(mouth_n=30, nose_up=-0.02, nose_r=(0.2, 0.15, 0.15), mouth_f=1.0, mouth_up=-0.34, eye=(1.0, 0.16, 0.2), eye_side=0.4, eye_lift=0.05,
                    ear=(0.55, 0.38, 0.22), ear_dir=(0.6, 0.8, -0.2)),
    "reptile": dict(mouth_n=30, nose_up=-0.05, nose_r=(0.05, 0.05, 0.05), mouth_f=0.6, mouth_tip=-0.15, mouth_up=-0.22, eye=(1.0, 0.12, 0.24),
                    eye_side=0.85, eye_lift=0.12, ear=(0.5, 0.3, 0.2), ear_dir=(0.3, 0.3, -1.0)),
    "caprine": dict(mouth_n=30, nose_up=-0.1, nose_r=(0.12, 0.1, 0.09), mouth_f=1.0, mouth_up=-0.3, eye=(0.88, 0.17, 0.14), eye_side=0.95, eye_lift=0.1,
                    ear=(0.45, 0.28, 0.18), ear_dir=(0.45, 1.0, -0.3)),
}


class Quad:
    def __init__(self, prefix, fast=False, **kw):
        bad = set(kw) - set(DEFAULTS)
        assert not bad, f"unknown quad settings {bad}"
        self.__dict__.update(DEFAULTS); self.__dict__.update(kw)
        self.prefix = prefix; self.fast = fast
        self.S = Shape(); self.bare_regions = []; self.cuts_mouth = []
        self._skeleton_points()
        self._trunk()
        n_ops, n_bare = len(self.S.ops), len(self.bare_regions)
        self.leg_spread = {}
        self._legs()
        for _ in range(3 if self.leg_gap else 0):            # legs fused to their pair under the body: spread them, rebuild
            if not self._leg_gap(n_ops):
                break
            del self.S.ops[n_ops:]; del self.bare_regions[n_bare:]
            for a in ("toe_tips", "hooves", "nails"):
                self.__dict__.pop(a, None)
            self._legs()
        self._neck_head(); self._tail()
        self._cap_blends()

    def _cap_blends(self):
        """Most blend radii are absolute metres (0.05 for a shoulder): on a rat or weasel (u ~0.1) they melted head, legs
        and trunk into one peanut. Cap each at 0.2u (cat-sized and larger builds are untouched). _features applies it too
        before tracing nose, eyes and ears onto the head: the trunk's and neck's uncapped blends had swelled a weasel's or
        rat's crown by half a head unit, so its ears were seated on air above the skull."""
        cap = 0.2 * self.u
        lcap = self.leg_blend * self.u if self.leg_blend else cap
        self.S.ops = [(o[0], o[1], min(o[2], lcap if str(o[3]).startswith(LEGS) else cap), *o[3:]) for o in self.S.ops]

    # ------------------------------------------------------------ joints
    def _skeleton_points(self):
        hs, L, ll, st = self.height, self.length, self.leg_len, self.stance
        Ys, Yh = -L / 2, L / 2
        self.Ys, self.Yh = Ys, Yh
        self.spine_z = hs - 0.085 * hs / 0.8
        u = hs / 0.8                                         # leg parts scale with the height
        g = self.legs
        F, H = {}, {}
        F["top"] = np.array([0.05 * u, Ys + 0.08 * u, hs - 0.03 * u])                 # top of the shoulder blade
        F["sh"] = np.array([0.1 * u * st, Ys - 0.05 * u, hs - 0.27 * u])               # point of the shoulder
        if g == "plantigrade":
            F["elbow"] = np.array([0.105 * u * st, Ys + 0.03 * u, hs * 0.5])
            F["wrist"] = np.array([0.1 * u * st, Ys - 0.01 * u, 0.075 * u])
            F["paw"] = np.array([0.1 * u * st, Ys - 0.09 * u, 0.04 * u])
            F["toe"] = np.array([0.1 * u * st, Ys - 0.16 * u, 0.025 * u])
        elif g == "unguligrade":
            F["elbow"] = np.array([0.095 * u * st, Ys + 0.04 * u, hs * 0.55])
            F["wrist"] = np.array([0.085 * u * st, Ys + 0.0 * u, hs * 0.27])
            F["paw"] = np.array([0.085 * u * st, Ys - 0.0 * u, 0.07 * u])
            F["toe"] = np.array([0.085 * u * st, Ys - 0.05 * u, 0.012 * u])
        else:
            F["elbow"] = np.array([0.095 * u * st, Ys + 0.04 * u, hs * 0.47])
            F["wrist"] = np.array([0.085 * u * st, Ys + 0.0 * u, hs * 0.16])
            F["paw"] = np.array([0.085 * u * st, Ys - 0.035 * u, 0.045 * u])
            F["toe"] = np.array([0.085 * u * st, Ys - 0.1 * u, 0.02 * u])
        H["top"] = np.array([0.03 * u, Yh - 0.05 * u, hs - 0.07 * u])
        H["hip"] = np.array([0.09 * u * st, Yh, hs - 0.13 * u])
        if g == "plantigrade":
            H["knee"] = np.array([0.105 * u * st, Yh - 0.08 * u, hs * 0.5])
            H["hock"] = np.array([0.095 * u * st, Yh + 0.06 * u, 0.09 * u])
            H["paw"] = np.array([0.095 * u * st, Yh - 0.04 * u, 0.04 * u])
            H["toe"] = np.array([0.095 * u * st, Yh - 0.12 * u, 0.025 * u])
        elif g == "unguligrade":
            H["knee"] = np.array([0.105 * u * st, Yh - 0.09 * u, hs * 0.58])
            H["hock"] = np.array([0.085 * u * st, Yh + 0.07 * u, hs * 0.33])
            H["paw"] = np.array([0.085 * u * st, Yh + 0.06 * u, 0.07 * u])
            H["toe"] = np.array([0.085 * u * st, Yh + 0.01 * u, 0.012 * u])
        else:
            H["knee"] = np.array([0.11 * u * st, Yh - 0.12 * u, hs * 0.48])
            H["hock"] = np.array([0.085 * u * st, Yh + 0.13 * u, hs * 0.25])
            H["paw"] = np.array([0.085 * u * st, Yh + 0.065 * u, 0.045 * u])
            H["toe"] = np.array([0.085 * u * st, Yh + 0.0 * u, 0.02 * u])
        if self.pillar:                                 # opt-in: straight columns, each joint over the foot
            xf, xh = 0.1 * u * st, 0.095 * u * st
            F["elbow"] = np.array([xf, Ys + 0.03 * u, hs * 0.5])
            F["wrist"] = np.array([xf, Ys - 0.005 * u, hs * 0.2])
            F["paw"] = np.array([xf, Ys - 0.01 * u, 0.07 * u])
            F["toe"] = np.array([xf, Ys - 0.08 * u, 0.03 * u])
            H["hip"] = np.array([xh, Yh, H["hip"][2]])
            H["knee"] = np.array([xh, Yh - 0.04 * u, hs * 0.47])
            H["hock"] = np.array([xh, Yh + 0.01 * u, hs * 0.17])
            H["paw"] = np.array([xh, Yh, 0.07 * u])
            H["toe"] = np.array([xh, Yh - 0.07 * u, 0.03 * u])
        if self.splay:                                  # opt-in: elbows out, forefeet planted wider than the shoulders
            for k_, dx in (("elbow", 0.035), ("wrist", 0.06), ("paw", 0.065), ("toe", 0.065)):
                F[k_] = F[k_] + np.array([dx * u * self.splay, 0.0, 0.0])
        # the forearm must hang clear of the ribcage (the same ellipsoid _shape makes): a deep, broad chest (dragons) put
        # the elbow inside it and the skin fused, tearing ~8x when the leg swung. Push elbow..toe out just enough.
        bb, cd, dp = math.sqrt(self.bulk), self.chest, self.depth
        top = hs - 0.03 * u
        zc = top - (top - (hs - 0.25 * cd * u)) * dp
        rx, ry, rz = 0.125 * u * bb, 0.25 * u, 0.2 * cd * u * dp
        yc = Ys + 0.05 * u
        lr = self.leg_r * math.sqrt(self.bulk)
        need = 0.0
        for k in ("elbow", "wrist"):
            p = F[k]
            q = 1 - ((p[2] - zc) / rz) ** 2 - ((p[1] - yc) / ry) ** 2
            if q > 0:
                need = max(need, rx * math.sqrt(q) + 0.05 * u * lr - p[0])
        need *= self.forearm_clear                      # opt-in: dragons splay well; bears and elephants go bow-legged
        self.forearm_push = need / u
        if need > 0:
            for k in ("elbow", "wrist", "paw", "toe"):
                F[k] = F[k] + np.array([need, 0, 0])
        # leg_len is applied by the caller choosing `height` (shoulder height); joints are fixed fractions of it
        if self.croup_drop:                             # opt-in: the back slopes down to a lower croup
            for k in ("top", "hip"):
                H[k] = H[k] - np.array([0.0, 0.0, self.croup_drop * u])
        self.F, self.H, self.u = F, H, u
        # neck and head
        nu = math.radians(self.neck_up)
        self.N0 = np.array([0.0, Ys - 0.07 * u, self.spine_z + 0.01 * u])
        dn = np.array([0.0, -math.cos(nu), math.sin(nu)])
        self.N1 = self.N0 + dn * self.neck * 0.5; self.N2 = self.N0 + dn * self.neck
        hd = math.radians(self.head_down)
        self.HF = np.array([0.0, -math.cos(hd), -math.sin(hd)])                          # head forward
        self.HU = unit(np.cross(np.array([1.0, 0, 0]), self.HF)) * -1                    # head up
        if self.HU[2] < 0:
            self.HU = -self.HU
        self.HS = 0.1 * u * self.head                                                    # head unit size
        # tail
        n = self.tail_bones
        base = np.array([0.0, Yh + 0.13 * u, self.spine_z - 0.02 * u])
        if self.croup_drop:
            base = base - np.array([0.0, 0.0, self.croup_drop * u])
        pts = [base]
        for i in range(n):
            t = i / max(1, n - 1)
            ang = math.radians(self.tail_lift - (self.tail_lift + self.tail_droop) * t ** 0.8)
            pts.append(pts[-1] + np.array([0.0, math.cos(ang), math.sin(ang)]) * self.tail / n)
        self.TAIL = np.array(pts)

    def hp(self, f, x, up):
        """A point in the head frame: f forward from the back of the skull, x to its left, up; in head units."""
        return self.N2 + (self.HF * f + np.array([1.0, 0, 0]) * x + self.HU * up) * self.HS

    def bones(self):
        u, sz = self.u, self.spine_z
        Ys, Yh = self.Ys, self.Yh
        B = [("root", None, (0, 0, 0), (0, -0.3 * u, 0), (0, 0, 1), False),
             ("pelvis", "root", (0, Yh + 0.08 * u, sz), (0, Yh - 0.12 * u, sz + 0.005 * u), (0, 0, 1), True),
             ("spine_01", "pelvis", (0, Yh - 0.12 * u, sz + 0.005 * u), (0, (Ys + Yh) / 2, sz + 0.008 * u), (0, 0, 1), True),
             ("spine_02", "spine_01", (0, (Ys + Yh) / 2, sz + 0.008 * u), (0, Ys + 0.12 * u, sz + 0.01 * u), (0, 0, 1), True),
             ("chest", "spine_02", (0, Ys + 0.12 * u, sz + 0.01 * u), tuple(self.N0), (0, 0, 1), True),
             ("neck_01", "chest", tuple(self.N0), tuple(self.N1), (0, 0, 1), True),
             ("neck_02", "neck_01", tuple(self.N1), tuple(self.N2), (0, 0, 1), True),
             ("head", "neck_02", tuple(self.N2), tuple(self.hp(1.6, 0, 0.1)), tuple(self.HU), True)]
        for i in range(self.tail_bones):
            B.append((f"tail_{i + 1:02d}", "pelvis" if i == 0 else f"tail_{i:02d}", tuple(self.TAIL[i]), tuple(self.TAIL[i + 1]), (0, 0, 1), True))
        for leg in LEGS:
            sg = 1 if leg.endswith("_l") else -1
            m = MIR if sg < 0 else np.ones(3)
            if leg.startswith("front"):
                P = self.F
                ch = [("shoulder", "chest", P["top"], P["sh"]), ("upper", "shoulder", P["sh"], P["elbow"]),
                      ("lower", "upper", P["elbow"], P["wrist"]), ("ankle", "lower", P["wrist"], P["paw"]),
                      ("foot", "ankle", P["paw"], P["toe"])]
            else:
                P = self.H
                ch = [("hip", "pelvis", P["top"], P["hip"]), ("upper", "hip", P["hip"], P["knee"]),
                      ("lower", "upper", P["knee"], P["hock"]), ("ankle", "lower", P["hock"], P["paw"]),
                      ("foot", "ankle", P["paw"], P["toe"])]
            for nm, par, a, b in ch:
                parent = par if par in ("chest", "pelvis") else f"{leg}_{par}"
                B.append((f"{leg}_{nm}", parent, tuple(a * m), tuple(b * m), (1.0 * sg, 0, 0), True))
        return B

    # ------------------------------------------------------------ the shape
    def _trunk(self):
        if self.pillar:
            return self._trunk_pillar()
        s, u, hs, b = self.S, self.u, self.height, self.bulk
        Ys, Yh, sz = self.Ys, self.Yh, self.spine_z
        bb = math.sqrt(b); cd = self.chest; w = self.waist; hp_ = self.hips
        dp = self.depth
        top = hs - 0.03 * u                                                   # the back line stays put; depth moves the belly
        z = lambda dz: top - (top - (hs - dz * u)) * dp
        r = lambda rz: rz * u * dp
        s.add(ellipsoid((0, Ys + 0.05 * u, z(0.25 * cd)), (0.125 * u * bb, 0.25 * u, r(0.2 * cd))), 0.05, "chest", 0.15 * u)       # ribcage
        s.add(ellipsoid((0, Ys + 0.1 * u, hs - 0.085 * u), (0.085 * u * bb, 0.17 * u, 0.08 * u)), 0.05, "chest", 0.1 * u)                 # withers
        s.add(ellipsoid((0, Ys - 0.1 * u, z(0.29 * cd)), (0.1 * u * bb, 0.1 * u, r(0.15 * cd))), 0.05, "chest", 0.12 * u)          # forechest
        mid = (Ys + Yh) / 2
        span = max(1.0, (Yh - Ys) / (0.62 * u))                               # a long body: stretch the barrel to meet chest and croup
        s.add(ellipsoid((0, mid - 0.06 * u, z(0.19)), (0.11 * u * bb, 0.17 * u * span, r(0.15 * (0.5 + 0.5 * w + 0.3 * self.belly)))), 0.06, "spine_02", 0.12 * u)
        dc = self.croup_drop * u                                              # opt-in sloping back (0: off)
        s.add(ellipsoid((0, mid + 0.13 * u * span, z(0.15) + 0.03 * u * (1 - w) - 0.5 * dc if dc else z(0.15) + 0.03 * u * (1 - w)), (0.1 * u * bb * (0.6 + 0.4 * w), 0.16 * u * span, r(0.115 * w + 0.03 * self.belly))), 0.06, "spine_01", 0.1 * u)
        if self.belly:
            s.add(ellipsoid((0, mid, z(0.3)), (0.12 * u * bb, 0.22 * u * span, r(0.12 * self.belly))), 0.06, "spine_02", 0.12 * u)
        if self.equine:                                                       # its own croup: no rump bulging out under the tail
            self._trunk_equine()
        else:
            s.add(ellipsoid((0, Yh + 0.03 * u, z(0.12) - dc if dc else z(0.12)), (0.11 * u * bb * hp_, 0.15 * u, r(0.12) * 1.1)), 0.05, "pelvis", 0.12 * u)          # croup
            s.add(ellipsoid((0, Yh + 0.1 * u, hs - 0.1 * u - dc if dc else hs - 0.1 * u), (0.075 * u * hp_, 0.1 * u, 0.08 * u)), 0.04, "pelvis", 0.1 * u)                   # rump

    def _trunk_pillar(self):
        """An elephant's trunk: deep from the high withers to a belly at about half the height, flat-sided hindquarters
        whose rear drops straight into the hind legs (no croup ball or hams), blends scaled to the body (absolute 5 cm
        blends left a 4 m body lumpy)."""
        s, u, hs = self.S, self.u, self.height
        Ys, Yh = self.Ys, self.Yh
        bb, cd, w, hp_ = math.sqrt(self.bulk), self.chest, self.waist, self.hips
        dc = self.croup_drop * u
        top = hs - 0.03 * u
        bz = hs * (1 - 0.56 * self.depth)                                     # the belly line
        sag = 0.04 * u * self.belly
        k = 0.1 * u
        zt, zb = top - 0.02 * u, bz
        s.add(ellipsoid((0, Ys + 0.1 * u, (zt + zb) / 2), (0.125 * u * bb * math.sqrt(cd), 0.3 * u, (zt - zb) / 2)), k, "chest", 0.15 * u)          # ribcage
        s.add(ellipsoid((0, Ys + 0.08 * u, hs - 0.1 * u), (0.075 * u * bb, 0.2 * u, 0.1 * u)), k, "chest", 0.1 * u)                              # withers
        s.add(ellipsoid((0, Ys - 0.06 * u, zb + 0.55 * (zt - zb)), (0.1 * u * bb, 0.12 * u, 0.33 * (zt - zb))), k, "chest", 0.12 * u)            # forechest
        mid = (Ys + Yh) / 2
        span = max(1.0, (Yh - Ys) / (0.62 * u))
        zt2 = top - 0.05 * u - 0.5 * dc
        s.add(ellipsoid((0, mid, (zt2 + zb - sag) / 2), (0.125 * u * bb * w, 0.24 * u * span, (zt2 - zb + sag) / 2)), k, "spine_02", 0.12 * u)  # barrel
        zt3 = top - 0.05 * u - 0.8 * dc
        s.add(ellipsoid((0, mid + 0.16 * u * span, (zt3 + zb + 0.04 * u) / 2), (0.12 * u * bb * w, 0.18 * u * span, (zt3 - zb - 0.04 * u) / 2)), k, "spine_01", 0.1 * u)
        zt4, zb4 = hs - 0.06 * u - dc, bz + 0.07 * u                          # hindquarters: a rounded box, flat sides and rear
        hx, hy, hz = 0.115 * u * bb * hp_, 0.17 * u, (zt4 - zb4) / 2
        s.add(K.rbox((0, Yh - 0.06 * u, (zt4 + zb4) / 2), (hx, hy, hz), rnd=0.55 * min(hx, hy)), k, "pelvis", 0.12 * u)
        s.add(ellipsoid((0, Yh + 0.08 * u, hs - 0.14 * u - dc), (0.05 * u, 0.05 * u, 0.06 * u)), 0.05 * u, "pelvis", 0.06 * u)               # tail root

    @staticmethod
    def _rcyl(c, r, hz, rnd, sy=1.0):
        """An upright round (sy: oval along y) cylinder of radius r and half height hz, its edges rounded by rnd."""
        c = A(c)

        def f(P):
            Q = P - c
            rad = np.sqrt(Q[:, 0] ** 2 + (Q[:, 1] / sy) ** 2)
            dx = rad - (r - rnd); dz = np.abs(Q[:, 2]) - (hz - rnd)
            return (np.sqrt(np.maximum(dx, 0) ** 2 + np.maximum(dz, 0) ** 2) + np.minimum(np.maximum(dx, dz), 0) - rnd).astype(K.F)
        return f

    def _legs_pillar(self):
        """Column legs: a flat-sided thigh and a broad upper arm blending into the trunk, near-uniform forearm and shin,
        and a round column foot (as long as it is wide) standing flat on the ground with nails round its front."""
        s, u, pr = self.S, self.u, self.leg_r
        tl = self.thigh or pr
        self.nails = []
        for leg in LEGS:
            sg = 1 if leg.endswith("_l") else -1
            m = MIR if sg < 0 else np.ones(3)
            front = leg.startswith("front")
            P = {k: v * m for k, v in (self.F if front else self.H).items()}
            if front:
                ax = unit(P["sh"] - P["top"])
                R = np.stack([np.array([sg, 0, 0.0]), unit(np.cross(ax, (sg, 0, 0))), ax], 1)
                s.add(ellipsoid((P["top"] + P["sh"]) / 2 + np.array([-sg * 0.01, 0.02, 0]) * u, (0.05 * u * pr, 0.12 * u, 0.17 * u), R), 0.1 * u, f"{leg}_shoulder", 0.1 * u)
                s.add(cone(P["sh"], P["elbow"], 0.085 * u * pr, 0.07 * u * pr), 0.08 * u, f"{leg}_upper", 0.08 * u)
                s.add(cone(P["elbow"], P["wrist"], 0.066 * u * pr, 0.057 * u * pr), 0.04 * u, f"{leg}_lower", 0.06 * u)
                s.add(cone(P["wrist"], P["paw"], 0.057 * u * pr, 0.06 * u * pr), 0.03 * u, f"{leg}_ankle", 0.05 * u)
                rf, sy, n = 0.066 * u * pr * self.paws, 1.0, self.toes
            else:
                s.add(self._flat_cone(P["hip"], P["knee"], 0.1 * u * tl, 0.072 * u * tl, (1.0, 0, 0), 0.72), 0.08 * u, f"{leg}_upper", 0.1 * u)
                s.add(cone(P["knee"], P["hock"], 0.068 * u * pr, 0.056 * u * pr), 0.04 * u, f"{leg}_lower", 0.06 * u)
                s.add(cone(P["hock"], P["paw"], 0.056 * u * pr, 0.058 * u * pr), 0.03 * u, f"{leg}_ankle", 0.05 * u)
                rf, sy, n = 0.062 * u * pr * self.paws, 1.12, max(0, self.toes - 1) if self.toes_hind < 0 else int(self.toes_hind)
            c = np.array([P["paw"][0], P["paw"][1] - 0.01 * u, 0.05 * u])
            s.add(self._rcyl(c, rf, 0.05 * u, 0.025 * u, sy), 0.03 * u, f"{leg}_foot", 0.05 * u)
            nr = 0.017 * u * pr * self.nail
            for i in range(n):                                               # nails round the front of the foot
                a = math.radians(-55 + 110 * i / max(1, n - 1)) if n > 1 else 0.0
                d = np.array([math.sin(a), -math.cos(a) * sy, 0.0])
                self.nails.append((leg, np.array([c[0] + d[0] * rf * 0.97, c[1] + d[1] * rf * 0.97, max(0.03 * u, 0.9 * nr)]), nr))
        self.bare_regions.append((lambda P: (0.012 * self.u - P[:, 2]) / (0.01 * self.u), 1.0))       # soles

    def _trunk_equine(self):
        """A horse's barrel: deep, the back level and the underline straight from the girth to the flank (the separate
        ellipsoids above give a wasp waist and a bumpy back), and round, heavy quarters down to the gaskin."""
        s, u, hs = self.S, self.u, self.height
        bb, hp_ = math.sqrt(self.bulk), self.hips
        top = hs - 0.02 * u
        rz = 0.58 * hs * self.depth / 2                                       # half the withers-to-girth depth
        rx = 0.135 * u * bb
        ya, yb = self.Ys + 0.1 * u, self.Yh - 0.12 * u
        P = [np.array([0.0, ya + (yb - ya) * t, top - rz]) for t in (0.0, 1 / 3, 2 / 3, 1.0)]
        for a, b, bone in zip(P[:-1], P[1:], ("chest", "spine_02", "spine_01")):
            s.add(self._flat_cone(a, b, rz, rz, (1.0, 0, 0), min(1.0, rx / rz)), 0.06 * u, bone, 0.14 * u)
        s.add(ellipsoid((0, self.Yh - 0.02 * u, hs - 0.14 * u), (0.125 * u * bb * hp_, 0.17 * u, 0.13 * u)), 0.06 * u, "pelvis", 0.12 * u)   # croup
        for sg in (1, -1):                                                    # the quarters: thigh and hamstring muscle
            leg = "hind_l" if sg > 0 else "hind_r"
            c = np.array([sg * 0.05 * u * bb * hp_, self.Yh + 0.0 * u, hs - 0.26 * u])
            s.add(ellipsoid(c, (0.08 * u * bb * hp_, 0.15 * u, 0.18 * u)), 0.06 * u, f"{leg}_upper", 0.1 * u)

    def _leg_gap(self, n_ops):
        """Spread a pair of legs whose lower legs touch (heavy bears: the hind legs fused from the knee down, and the
        skin between them tore 12-19x when one leg swung): move every joint of the leg out by the shortfall, so the
        pair stands apart (a wider stance, not bow legs) with room for the smooth-union blend and the fur envelope.
        Only the lower leg counts: thighs meeting under the pelvis are the groin, handled by the weights.
        Returns True if a joint moved (the caller rebuilds the legs)."""
        u = self.u
        trunk = Shape(); trunk.ops = [o for o in self.S.ops[:n_ops] if o[0] == "u" and not str(o[3]).startswith(LEGS)]
        moved = False
        for leg, P, keys in (("front_l", self.F, ("sh", "elbow", "wrist", "paw", "toe")), ("hind_l", self.H, ("hip", "knee", "hock", "paw", "toe"))):
            S = Shape(); S.ops = [o for o in self.S.ops[n_ops:] if o[0] == "u" and str(o[3]).startswith((f"{leg}_lower", f"{leg}_ankle", f"{leg}_foot"))]
            if not S.ops:
                continue
            ys = [P[k][1] for k in keys]
            z = np.linspace(0.0, self.height, 160)
            col = np.stack([np.zeros_like(z), np.full_like(z, P[keys[1]][1]), z], 1).astype(K.F)
            inside = trunk(col) < 0
            zb = z[inside].min() if inside.any() else self.height                 # the belly over the knees / elbows
            zk = min(P[keys[1]][2], zb) - 0.03 * u                           # only what hangs below the body and the joint
            G = np.stack(np.meshgrid(np.linspace(-0.25 * u, 0.25 * u, 51), np.linspace(min(ys) - 0.15 * u, max(ys) + 0.15 * u, 31),
                                     np.linspace(0.0, zk, 25), indexing="ij"), -1).reshape(-1, 3).astype(K.F)
            m = S(G) < 0
            if not m.any():
                continue
            fur = 0.58 * self.fur * max(self.leg_fur, 0.5) if self.fur > 0 else 0.0
            half = min(0.02, 0.02 * u) + fur + 0.012 * u                     # half the gap: blend, fur envelope, margin
            need = half - float(G[m, 0].min())
            if need > 0.004 * u:
                for k in keys:
                    P[k] = P[k] + np.array([need, 0.0, 0.0])
                self.leg_spread[leg[:-2]] = self.leg_spread.get(leg[:-2], 0.0) + need     # metres, for the build log
                moved = True
        return moved

    def _legs(self):
        if self.pillar:
            return self._legs_pillar()
        s, u, lr, pw = self.S, self.u, self.leg_r * math.sqrt(self.bulk), self.paws
        for leg in LEGS:
            sg = 1 if leg.endswith("_l") else -1
            m = MIR if sg < 0 else np.ones(3)
            front = leg.startswith("front")
            P = {k: v * m for k, v in (self.F if front else self.H).items()}
            if front:
                ax = unit(P["sh"] - P["top"])
                R = np.stack([np.array([sg, 0, 0.0]), unit(np.cross(ax, (sg, 0, 0))), ax], 1)
                s.add(ellipsoid((P["top"] + P["sh"]) / 2 + np.array([sg * 0.01, 0.02, 0]) * u, (0.05 * u * lr, 0.085 * u, 0.15 * u), R), 0.05, f"{leg}_shoulder", 0.1 * u)
                s.add(cone(P["sh"], P["elbow"], 0.062 * u * lr, 0.046 * u * lr), 0.05, f"{leg}_upper", 0.08 * u)
                s.add(ellipsoid((P["sh"] + P["elbow"]) / 2 + np.array([0, 0.035, 0.0]) * u, (0.05 * u * lr, 0.06 * u * lr, 0.11 * u)), 0.04, f"{leg}_upper", 0.08 * u)   # triceps
                s.add(sphere(P["elbow"] + np.array([0, 0.02, 0]) * u, 0.042 * u * lr), 0.03, f"{leg}_lower", 0.03 * u)   # short reach: the elbow lies on the ribs
                s.add(cone(P["elbow"], P["wrist"], 0.042 * u * lr, 0.025 * u * lr * self.wrist), 0.03, f"{leg}_lower", 0.05 * u)
                s.add(ellipsoid(P["elbow"] + (P["wrist"] - P["elbow"]) * 0.3, (0.036 * u * lr, 0.038 * u * lr, 0.1 * u)), 0.03, f"{leg}_lower", 0.05 * u)
                ank_r = 0.024 * u * lr * self.wrist
            else:
                tl = self.thigh or lr                                            # hip..knee radius factor (opt-in, see DEFAULTS)
                s.add(cone(P["hip"], P["knee"], 0.08 * u * tl, 0.05 * u * tl), 0.05, f"{leg}_upper", 0.1 * u)
                ung = self.legs == "unguligrade"                                 # a horse's thigh sits inside the body wall
                th = (P["hip"] + P["knee"]) / 2 + np.array([0, 0.045, 0.06 if ung else 0.01]) * u
                s.add(ellipsoid(th, (0.07 * u * tl, 0.12 * u * min(tl, 1.4), 0.16 * u * (0.8 if ung else 1.0))), 0.09 if ung else 0.05, f"{leg}_upper", 0.05 * u)   # thigh / ham (short reach: off the flank)
                s.add(cone(P["knee"], P["hock"], 0.05 * u * tl, 0.028 * u * lr * self.wrist), 0.04, f"{leg}_lower", 0.06 * u)
                s.add(ellipsoid(P["knee"] + (P["hock"] - P["knee"]) * 0.3 + np.array([0, 0.012, 0]) * u, (0.042 * u * tl, 0.05 * u * tl * (0.75 if ung else 1.0), 0.1 * u)), 0.04, f"{leg}_lower", 0.06 * u)   # gaskin
                s.add(sphere(P["hock"] + np.array([0, 0.012, 0]) * u, 0.03 * u * lr * self.wrist), 0.02, f"{leg}_ankle", 0.04 * u)
                ank_r = 0.023 * u * lr * self.wrist
            s.add(cone(P["wrist" if front else "hock"], P["paw"], ank_r, ank_r * 0.95), 0.02, f"{leg}_ankle", 0.04 * u)
            if self.equine:                                                  # a horse's joints: flat knee, fetlock; hamstring to the hock
                if front:
                    s.add(ellipsoid(P["wrist"] + np.array([0, 0.004, 0.01]) * u, (0.03 * u * lr, 0.03 * u * lr, 0.045 * u)), 0.02, f"{leg}_lower", 0.04 * u)
                else:
                    a = np.array([P["hip"][0], self.Yh + 0.12 * u, self.height * 0.5])
                    b = P["hock"] + np.array([0, 0.028, 0.02]) * u
                    s.add(self._flat_cone(a, b, 0.05 * u * lr, 0.02 * u * lr, (1.0, 0, 0), 0.55), 0.04 * u, f"{leg}_lower", 0.06 * u)
                s.add(sphere(P["paw"] + np.array([0, 0.008, 0.004]) * u, ank_r * 1.25), 0.02, f"{leg}_ankle", 0.03 * u)
            self._foot(leg, P["paw"], P["toe"], sg, ank_r, pw)

    def _foot(self, leg, paw, toe, sg, r, pw):
        s, u = self.S, self.u
        g = self.legs
        if g == "unguligrade":
            s.add(cone(paw, paw + np.array([0, -0.01, -0.03]) * u, r * 1.15, r * 1.25), 0.015, f"{leg}_foot", 0.03 * u)          # pastern
            hoof = np.array([paw[0], (paw[1] + toe[1]) / 2, 0.0])
            self.hooves = getattr(self, "hooves", []) + [(leg, hoof, r * 1.45 * pw)]
            return
        d = unit(np.array([0.0, toe[1] - paw[1], 0.0]))
        c = paw + (toe - paw) * 0.45
        s.add(ellipsoid(c + np.array([0, 0, -0.005]) * u, (0.034 * u * pw, 0.05 * u * pw * (1.4 if g == "plantigrade" else 1.0), 0.024 * u)), 0.02, f"{leg}_foot", 0.04 * u)
        n = self.toes
        self.toe_tips = getattr(self, "toe_tips", [])
        for i in range(n):
            a = (i - (n - 1) / 2) / max(1, (n - 1) / 2)
            tp = c + np.array([a * 0.028 * u * pw, 0, 0]) + d * (0.04 - 0.012 * a * a) * u * pw
            tp[2] = 0.014 * u * pw
            s.add(sphere(tp, 0.0145 * u * pw), 0.01, f"{leg}_foot", 0.02 * u)
            self.toe_tips.append((leg, tp, d))
        self.bare_regions.append((lambda P, c=c: (0.016 * self.u - P[:, 2]) / (0.01 * self.u), 1.0))       # pads: the underside

    def _neck_head(self):
        s, u, hs_ = self.S, self.u, self.HS
        nr = self.neck_r * math.sqrt(self.bulk)
        if self.equine:
            self._neck_equine(nr)
        else:
            s.add(cone(self.N0 + np.array([0, 0.04, -0.03]) * u, self.N1, 0.105 * u * nr, 0.085 * u * nr), 0.05, "neck_01", 0.1 * u)
            s.add(cone(self.N1, self.N2, 0.085 * u * nr, 0.072 * u * nr), 0.04, "neck_02", 0.08 * u)
            s.add(ellipsoid((self.N0 + self.N1) / 2 + np.array([0, -0.02, -0.06]) * u, (0.08 * u * nr, 0.09 * u, 0.1 * u)), 0.05, "neck_01", 0.1 * u)   # throat
        hp = self.hp; H = self.HS
        self.EYES, self.MOUTH = [], []
        self.NOSE = hp(1.5, 0, 0)
        if self.head_style == "none":                                     # the recipe adds the head to Q.S
            return
        if self.equine and self.head_style == "equine":
            return self._head_equine()
        cr, mz, mw = self.cranium, self.muzzle, self.muzzle_w
        Rh = np.stack([np.array([1.0, 0, 0]), self.HF, self.HU], 1)        # head frame: x, forward, up

        def e(f, x, up, r, k=0.03):
            s.add(ellipsoid(hp(f, x, up), np.array(r) * H, Rh), k * H, "head", 0.5 * H)

        def sp(f, x, up, r, k=0.03):
            s.add(sphere(hp(f, x, up), r * H), k * H, "head", 0.5 * H)
        FX = dict(FACE0, **FACES.get(self.head_style, {}))
        if self.mouth_n:                                                     # opt-in: a smooth lip line
            FX["mouth_n"] = int(self.mouth_n)
        if self.head_style in FACES:                                         # opt-in: a species' own skull and face
            return self._head_face(e, FX)
        e(0.75, 0, 0.12, (0.52 * cr, 0.82 * cr, 0.6 * cr), 0.2)                             # skull
        e(0.62, 0, -0.18, (0.42, 0.5, 0.42), 0.2)                                          # back of the jaw
        tip = 1.35 + 1.25 * mz
        s.add(cone(hp(1.15, 0, -0.06), hp(tip, 0, -0.16), 0.34 * mw * H, 0.15 * mw * H), 0.14 * H, "head", 0.5 * H)        # muzzle
        e(1.25 + 0.4 * mz, 0, 0.06, (0.24 * mw, 0.55 * mz, 0.12), 0.1)                     # bridge of the nose
        s.add(cone(hp(1.0, 0, -0.33), hp(tip - 0.12, 0, -0.33), 0.26 * mw * H, 0.11 * mw * H), 0.1 * H, "head", 0.5 * H)   # lower jaw
        for sg in (1, -1):
            e(1.0, sg * 0.36 * mw, -0.1, (0.24, 0.34, 0.26), 0.12)                          # cheeks
            e(1.02, sg * 0.27, 0.36, (0.18, 0.22, 0.12), 0.1)                               # brows
            if self.jowl:
                e(tip - 0.6, sg * 0.22 * mw, -0.36, (0.14, 0.5, 0.2 * self.jowl), 0.08)
        if self.head_style == "equine":                                      # a deep wedge: round jaw, broad brow, long face
            e(0.85, 0, -0.35, (0.55, 0.75, 0.7), 0.3)
            e(0.75, 0, 0.12, (0.5, 0.6, 0.42), 0.3)
            for f in np.linspace(1.5, tip - 0.4, 5):
                t = (f - 1.5) / max(1e-6, tip - 1.9)
                e(f, 0, -0.15, (0.38 - 0.08 * t, 0.45, 0.48 - 0.1 * t), 0.25)
            e(tip - 0.35, 0, -0.22, (0.36, 0.4, 0.42), 0.2)
        elif self.head_style == "feline":                                    # round skull, short face, whisker pads, cheek ruffs
            e(0.85, 0, 0.08, (0.68, 0.72, 0.62), 0.25)
            for sg in (1, -1):
                e(tip - 0.25, sg * 0.17, -0.2, (0.2, 0.18, 0.17), 0.1)
                e(1.0, sg * 0.5, -0.12, (0.3, 0.35, 0.32), 0.12)
        self._features(tip, FX)

    def _features(self, tip, FX):
        """Nose, nostrils, lip line, eyes and ears on the head shape (FX: where; FACE0 is the canine default)."""
        self._cap_blends()                                                 # trace the field that gets meshed
        s, hp, H = self.S, self.hp, self.HS
        Rh = np.stack([np.array([1.0, 0, 0]), self.HF, self.HU], 1)
        nose_c = s.trace(hp(tip - 0.2, 0, FX["nose_up"]), self.HF + self.HU * 0.15, 0.3 * self.u)
        nose_c = nose_c + self.HF * 0.08 * H
        self.NOSE = nose_c
        nf = ellipsoid(nose_c, np.array(FX["nose_r"]) * H * self.nose, Rh)
        s.add(nf, 0.05 * H, "head", 0.5 * H)
        for sg in (1, -1):
            s.cut(sphere(nose_c + (self.HF * 0.1 + np.array([sg * 0.07, 0, 0]) - self.HU * 0.02) * H * self.nose, 0.045 * H), 0.02 * H)   # nostrils
        self.bare_regions.append((lambda P, nf=nf: 1.0 - nf(P) / (0.12 * H), 1.0))
        self.MOUTH = []
        for sg in (1, -1):                                                            # the lip line (dark, bare)
            pts = []
            nm = FX["mouth_n"]
            for i, t in enumerate(np.linspace(FX["mouth_f"], tip + 0.02 + FX["mouth_tip"], nm)):
                o = hp(t, 0.0, FX["mouth_up"] - 0.03 * (1 - i / (nm - 1)))
                pts.append(s.trace(o, np.array([sg * 1.0, 0, 0]), 0.3 * self.u))
            self.MOUTH.append(np.array(pts))
        self.bare_regions.append((self._near_mouth, 1.0))
        # eyes: on the surface, where a ray from inside the skull leaves it
        ey = self.eyes
        self.EYES = []
        for sg in (1, -1):
            look = unit(self.HF * 1.0 + np.array([sg * FX["eye_side"], 0, 0]) + self.HU * FX["eye_lift"])
            er = 0.1 * H * ey
            ef, ex, eu = FX["eye"]
            surf = s.trace(hp(ef, sg * ex, eu), look, 0.6 * self.u)
            c = surf - look * er * 0.45
            s.cut(sphere(c, er * 1.12), 0.015 * H)
            s.add(torus(c + look * er * 0.25, look, er * 1.0, er * 0.28), 0.015 * H, "head", 0.5 * H)
            self.EYES.append((c, look, er))
            self.bare_regions.append((lambda P, c=c, er=er: 1.0 - (np.linalg.norm(P - A(c), axis=1) - er * 1.25) / (er * 0.6), 1.0))
        # ears: flattened cones standing up and out, cupped to the front
        if self.ear_shape:
            for sg in (1, -1):
                ed = FX["ear_dir"]
                d = unit(self.HU * ed[0] + np.array([sg * ed[1], 0, 0]) + self.HF * ed[2])
                af, ax_, au = FX["ear"]
                base = s.trace(hp(af, sg * ax_, au), unit(self.HU + np.array([sg * 0.6, 0, 0])), 0.3 * self.u) - d * 0.12 * H
                L = 0.95 * H * self.ears * (1.0 if self.ear_shape == "point" else 0.7)
                n_face = -unit(self.HF - (self.HF @ d) * d)                     # thin front to back; -n_face faces forward
                ear = self._flat_cone(base, base + d * L, 0.5 * H * self.ears, 0.05 * H, -n_face, 0.3)
                s.add(ear, 0.05 * H, "head", 0.5 * H)
                bowl = self._flat_cone(base + d * L * 0.12 - n_face * 0.12 * H, base + d * L * 0.88 - n_face * 0.08 * H,
                                       0.36 * H * self.ears, 0.015 * H, -n_face, 0.22)
                s.cut(bowl, 0.02 * H)
                self.ear_inner = getattr(self, "ear_inner", []) + [(base, d, L, n_face)]

    def _head_face(self, e, FX):
        """Opt-in species heads (head_style in FACES), lengths in head units H from the neck end, f forward along HF:
        felid: a flat-crowned skull, broad cheekbones, a straight nose bridge to a short squarish muzzle with whisker
          pads and a small chin; baboon: a small braincase behind a heavy brow ridge and a long, deep, flat-sided dog
          muzzle; camel: a long narrow face, high lateral eyes, a split, drooping upper lip over a hanging lower lip;
          suid: a straight wedge from the crown to a flat snout disc, deep jaws; mastiff: a broad flat skull with a
          stop, a short deep square muzzle and heavy flews; caprine: a narrow straight face, a beard under the chin."""
        s, hp, H, u = self.S, self.hp, self.HS, self.u
        X = np.array([1.0, 0, 0])
        cr, mz, mw = self.cranium, self.muzzle, self.muzzle_w
        st = self.head_style
        tip = 1.35 + 1.25 * mz
        Rh = np.stack([X, self.HF, self.HU], 1)

        def c(a, b, ra, rb, k=0.1):
            s.add(cone(hp(*a), hp(*b), ra * H, rb * H), k * H, "head", 0.5 * H)

        def fc(a, b, ra, rb, ratio, k=0.12, thick=X):
            s.add(self._flat_cone(hp(*a), hp(*b), ra * H, rb * H, thick, ratio), k * H, "head", 0.5 * H)
        if st == "felid":
            e(0.62, 0, 0.1, (0.5 * cr, 0.6 * cr, 0.42 * cr), 0.2)                  # cranium: broad, flat-crowned
            e(0.55, 0, -0.18, (0.4, 0.45, 0.4), 0.2)                                # back of the jaw
            for sg in (1, -1):
                e(0.95, sg * 0.4 * mw, -0.08, (0.26, 0.32, 0.27), 0.15)             # cheekbones
                e(1.06, sg * 0.21, 0.3, (0.19, 0.22, 0.12), 0.08)                   # brows
                e(tip - 0.28, sg * 0.16 * mw, -0.2, (0.2 * mw, 0.24, 0.19), 0.08)   # whisker pads
            e(0.85, 0, 0.3, (0.4, 0.34, 0.17), 0.12)                                # broad flat forehead
            e(0.5 * (1.0 + tip), 0, 0.12, (0.22 * mw, 0.5 * (tip - 0.95), 0.17), 0.12)   # the long, broad, flat-topped nose bridge
            s.add(K.rbox(hp(tip - 0.35, 0, -0.14), np.array((0.27 * mw, 0.33, 0.24)) * H, Rh, 0.12 * H), 0.12 * H, "head", 0.5 * H)   # boxy muzzle
            c((0.85, 0, -0.3), (tip - 0.3, 0, -0.4), 0.25 * mw, 0.15 * mw, 0.1)      # lower jaw and a deep chin
        elif st == "baboon":
            e(0.5, 0, 0.12, (0.46 * cr, 0.52 * cr, 0.44 * cr), 0.2)                 # small braincase
            e(0.6, 0, -0.2, (0.4, 0.45, 0.4), 0.2)
            for sg in (1, -1):
                e(0.98, sg * 0.24, 0.3, (0.21, 0.18, 0.12), 0.1)                    # heavy brow ridge over close-set eyes
                e(0.85, sg * 0.33, -0.12, (0.22, 0.3, 0.24), 0.12)                  # cheeks
                c((1.2, sg * 0.11, 0.16), (tip - 0.3, sg * 0.08, -0.04), 0.09, 0.06, 0.06)   # the ridges down the muzzle
            fc((1.0, 0, -0.02), (tip - 0.2, 0, -0.16), 0.42 * mw, 0.28 * mw, 0.7)   # the long, deep, flat-sided muzzle
            e(tip - 0.22, 0, -0.14, (0.22 * mw, 0.2, 0.26), 0.08)                   # its blunt end round the nose
            c((0.85, 0, -0.32), (tip - 0.3, 0, -0.42), 0.26 * mw, 0.14 * mw, 0.1)    # lower jaw
        elif st == "camel":
            e(0.5, 0, 0.1, (0.4 * cr, 0.5 * cr, 0.38 * cr), 0.2)                    # braincase
            e(0.62, 0, -0.18, (0.36, 0.48, 0.36), 0.2)                              # jaw muscles
            fc((0.7, 0, 0.05), (tip - 0.4, 0, -0.08), 0.3, 0.24, 0.74)                # the long narrow face
            for sg in (1, -1):
                e(0.85, sg * 0.25, 0.24, (0.14, 0.22, 0.1), 0.08)                   # brow over the eye
                e(tip - 0.16, sg * 0.11 * mw, -0.28, (0.14 * mw, 0.22, 0.2), 0.06)  # the split upper lip, drooping
            e(tip - 0.26, 0, -0.16, (0.23 * mw, 0.3, 0.24), 0.1)                    # the deep, bulbous muzzle
            c((0.75, 0, -0.32), (tip - 0.4, 0, -0.42), 0.2, 0.12, 0.1)               # lower jaw
            e(tip - 0.36, 0, -0.55, (0.14 * mw, 0.26, 0.14), 0.08)                  # the hanging lower lip
        elif st == "suid":
            e(0.5, 0, 0.05, (0.48 * cr, 0.6 * cr, 0.48 * cr), 0.2)                  # the back of the head
            e(0.65, 0, -0.25, (0.5, 0.55, 0.5), 0.25)                               # deep jaws
            fc((0.6, 0, 0.02), (tip - 0.1, 0, -0.12), 0.5, 0.2, 0.85, 0.15)          # a straight wedge to the snout
            c((0.8, 0, -0.35), (tip - 0.35, 0, -0.33), 0.3, 0.12, 0.1)               # lower jaw
            e(tip - 0.06, 0, -0.13, (0.22 * mw, 0.1, 0.19), 0.06)                   # the flat snout disc
            for sg in (1, -1):
                e(0.95, sg * 0.28, 0.2, (0.13, 0.2, 0.08), 0.08)                    # brow
        elif st == "mastiff":
            e(0.62, 0, 0.1, (0.56 * cr, 0.62 * cr, 0.44 * cr), 0.2)                 # broad flat skull
            e(0.6, 0, -0.2, (0.48, 0.5, 0.42), 0.2)
            for sg in (1, -1):
                e(0.9, sg * 0.42, -0.05, (0.26, 0.34, 0.3), 0.15)                   # cheek muscles
                e(1.05, sg * 0.21, 0.3, (0.18, 0.2, 0.12), 0.08)                    # the brows over the stop
                e(tip - 0.42, sg * 0.25 * mw, -0.38, (0.15, 0.32, 0.2 * max(1.0, self.jowl)), 0.08)   # heavy flews
            s.add(K.rbox(hp(tip - 0.38, 0, -0.14), np.array((0.3 * mw, 0.38, 0.27)) * H, Rh, 0.14 * H), 0.12 * H, "head", 0.5 * H)   # square muzzle
            c((0.85, 0, -0.32), (tip - 0.35, 0, -0.4), 0.26 * mw, 0.15 * mw, 0.1)    # lower jaw
        elif st == "reptile":
            e(0.55, 0, 0.12, (0.5 * cr, 0.62 * cr, 0.44 * cr), 0.2)                 # skull
            c((0.9, 0, 0.08), (tip - 0.05, 0, -0.04), 0.4, 0.2, 0.16)                # snout
            e(0.5 * (0.9 + tip), 0, 0.18, (0.28, 0.45 * (tip - 0.9), 0.12), 0.12)  # its flat top
            c((0.45, 0, -0.3), (tip - 0.15, 0, -0.34), 0.3, 0.15, 0.1)               # lower jaw
            for sg in (1, -1):
                e(0.55, sg * 0.36, -0.2, (0.22, 0.36, 0.25), 0.12)                  # jaw muscles
                e(1.05, sg * 0.3, 0.36, (0.2, 0.42, 0.13), 0.08)                    # brow ridges
                e(tip - 0.12, sg * 0.12, 0.08, (0.11, 0.13, 0.09), 0.06)            # nostril bumps
        elif st == "caprine":
            e(0.55, 0, 0.12, (0.42 * cr, 0.5 * cr, 0.42 * cr), 0.2)                 # braincase
            e(0.62, 0, -0.18, (0.36, 0.45, 0.38), 0.2)                              # jaw muscles
            fc((0.75, 0, 0.08), (tip - 0.2, 0, -0.1), 0.32, 0.19, 0.8)                # the narrow straight face
            c((0.75, 0, -0.3), (tip - 0.3, 0, -0.36), 0.2, 0.1, 0.1)                 # lower jaw
            e(tip - 0.2, 0, -0.18, (0.17 * mw, 0.2, 0.16), 0.08)                    # muzzle
            for sg in (1, -1):
                e(0.88, sg * 0.24, 0.22, (0.13, 0.2, 0.09), 0.08)                   # brow
            b0 = hp(tip - 0.55, 0, -0.45)                                           # the beard, hanging under the chin
            s.add(self._flat_cone(b0, b0 - self.HU * 0.75 * H + self.HF * 0.12 * H - np.array([0, 0, 0.0]), 0.14 * H, 0.04 * H, X, 0.6), 0.06 * H, "head", 0.4 * H)
        if self.jowl and st not in ("mastiff",):
            for sg in (1, -1):
                e(tip - 0.6, sg * 0.22 * mw, -0.36, (0.14, 0.5, 0.2 * self.jowl), 0.08)
        self._features(tip, FX)

    def _neck_equine(self, nr):
        """A horse's neck: laterally flat and deep, its base running from the withers down to the point of the shoulder,
        tapering to the throatlatch, with an arched crest on top."""
        s, u, hs = self.S, self.u, self.height
        self.head_len = Lh = 2.35 * self.muzzle * self.HS
        Pb = np.array([0.0, self.Ys + 0.02 * u, hs - 0.15 * u]); rb = 0.14 * u * nr
        if self.head_style == "equine":                                       # the throatlatch, behind a horse's jaw
            Pt = self.N2 + self.HF * 0.12 * Lh - self.HU * 0.12 * Lh; rt = 0.18 * Lh * nr
        else:                                                                 # someone else's head (an eagle's)
            Pt = self.N2 - self.HU * 0.25 * self.HS; rt = 0.075 * u * nr
        Pm = (Pb + Pt) / 2; rm = (rb + rt) / 2
        self.neck_axis = (Pb, Pt)
        s.add(self._flat_cone(Pb, Pm, rb, rm, (1.0, 0, 0), 0.56), 0.05 * u, "neck_01", 0.12 * u)
        s.add(self._flat_cone(Pm, Pt, rm, rt, (1.0, 0, 0), 0.66), 0.05 * u, "neck_02", 0.1 * u)
        ax = unit(Pt - Pb); up = unit(np.array([0.0, ax[2], -ax[1]]))         # up and back, square to the neck
        R = np.stack([np.array([1.0, 0, 0]), ax, up], 1)
        c = Pb + (Pt - Pb) * 0.55 + up * rm * 0.62
        s.add(ellipsoid(c, (0.05 * u * nr, 0.34 * np.linalg.norm(Pt - Pb), 0.07 * u), R), 0.05 * u, "neck_02", 0.1 * u)   # crest

    def _head_equine(self):
        """A horse's head as a long wedge (lengths in head lengths L): broad flat forehead, deep round cheeks, a straight
        face tapering to a soft deep muzzle; eyes set on the sides, ears at the poll."""
        s, hp, H = self.S, self.hp, self.HS
        L = self.head_len / H                                              # head length in head units
        cr = self.cranium
        Rh = np.stack([np.array([1.0, 0, 0]), self.HF, self.HU], 1)
        X = np.array([1.0, 0, 0])

        def e(f, x, up, r, k=0.05):
            s.add(ellipsoid(hp(f * L, x * L, up * L), np.array(r) * L * H, Rh), k * L * H, "head", 0.5 * H)

        def fc(f0, u0, r0, f1, u1, r1, ratio=1.0, k=0.05):
            s.add(self._flat_cone(hp(f0 * L, 0, u0 * L), hp(f1 * L, 0, u1 * L), r0 * L * H, r1 * L * H, X, ratio), k * L * H, "head", 0.5 * H)
        e(0.19, 0, 0.0, (0.17 * cr, 0.21, 0.13 * cr), 0.06)                   # cranium and broad forehead
        e(0.28, 0, -0.22, (0.16 * self.muzzle_w / 0.8, 0.19, 0.2), 0.08)      # the round cheeks (jaw muscles)
        fc(0.3, -0.04, 0.13, 0.86, -0.05, 0.09, 0.95, 0.06)                  # the long straight face
        fc(0.3, -0.3, 0.1, 0.86, -0.17, 0.06, 1.1, 0.06)                     # the lower jaw line
        e(0.895, 0, -0.08, (0.105, 0.105, 0.13), 0.05)                       # the soft muzzle
        e(0.85, 0, -0.2, (0.06, 0.07, 0.05), 0.04)                           # chin
        for sg in (1, -1):
            e(0.29, sg * 0.12, 0.06, (0.05, 0.08, 0.035), 0.04)               # brow over the eye
            e(0.93, sg * 0.055, -0.03, (0.045, 0.06, 0.065), 0.03)            # nostril flare
        self.NOSE = nose = s.trace(hp(0.85 * L, 0, -0.06 * L), self.HF, 0.3 * L * H)
        muz = ellipsoid(hp(0.97 * L, 0, -0.08 * L), np.array((0.12, 0.1, 0.16)) * L * H, Rh)
        self.bare_regions.append((lambda P, f=muz: 1.0 - f(P) / (0.04 * L * H), 0.85))
        for sg in (1, -1):                                                 # nostrils: on the front corners of the muzzle
            o = s.trace(hp(0.86 * L, sg * 0.03 * L, -0.02 * L), unit(self.HF + X * sg * 0.55), 0.3 * L * H)
            s.cut(ellipsoid(o, np.array((0.022, 0.03, 0.045)) * L * H, Rh), 0.01 * L * H)
        self.MOUTH = []
        for sg in (1, -1):                                                 # the lip line
            pts = [s.trace(hp(f * L, 0.0, (-0.17 - 0.02 * (1 - i / 11)) * L), X * sg, 0.3 * L * H)
                   for i, f in enumerate(np.linspace(0.72, 1.0, 12))]
            self.MOUTH.append(np.array(pts))
        self.bare_regions.append((self._near_mouth, 1.0))
        self.EYES = []
        for sg in (1, -1):                                                 # eyes on the sides of the head
            look = unit(self.HF * 0.35 + X * sg + self.HU * 0.15)
            er = 0.038 * L * H * self.eyes
            surf = s.trace(hp(0.3 * L, sg * 0.03 * L, 0.02 * L), look, 0.4 * L * H)
            c = surf - look * er * 0.45
            s.cut(sphere(c, er * 1.12), 0.015 * H)
            s.add(torus(c + look * er * 0.25, look, er * 1.0, er * 0.28), 0.015 * H, "head", 0.5 * H)
            self.EYES.append((c, look, er))
            self.bare_regions.append((lambda P, c=c, er=er: 1.0 - (np.linalg.norm(P - A(c), axis=1) - er * 1.25) / (er * 0.6), 1.0))
        if self.ear_shape:                                                 # ears at the poll, standing up (not along HU)
            for sg in (1, -1):
                d = unit(self.HU - self.HF * 0.9 + X * sg * 0.35)
                base = s.trace(hp(0.1 * L, sg * 0.07 * L, 0.04 * L), unit(self.HU + X * sg * 0.5), 0.3 * L * H) - d * 0.03 * L * H
                Le = 0.95 * H * self.ears
                n_face = -unit(self.HF - (self.HF @ d) * d)
                s.add(self._flat_cone(base, base + d * Le, 0.3 * H * self.ears, 0.04 * H, -n_face, 0.36), 0.05 * H, "head", 0.5 * H)
                bowl = self._flat_cone(base + d * Le * 0.12 - n_face * 0.1 * H * self.ears, base + d * Le * 0.88 - n_face * 0.07 * H * self.ears,
                                       0.21 * H * self.ears, 0.012 * H, -n_face, 0.22)
                s.cut(bowl, 0.02 * H)
                self.ear_inner = getattr(self, "ear_inner", []) + [(base, d, Le, n_face)]

    def _near_mouth(self, P):
        if not self.MOUTH:
            return np.zeros(len(P), K.F)
        d = np.min([np.min([np.linalg.norm(P - A(p), axis=1) for p in M], axis=0) for M in self.MOUTH], axis=0)
        return 1.0 - (d - 0.02 * self.HS) / (0.05 * self.HS)

    @staticmethod
    def _flat_cone(a, b, ra, rb, thick_dir, ratio):
        """A tapered capsule flattened to `ratio` of its width along thick_dir (an ear, a fin)."""
        c = cone(np.zeros(3), np.asarray(b, float) - np.asarray(a, float), ra, rb)
        t = A(unit(thick_dir)); a = A(a)

        def f(P):
            Q = P - a
            h = Q @ t
            Q = Q + (h / ratio - h)[:, None] * t[None, :]
            return c(Q) * ratio
        return f

    def _tail(self):
        s, u = self.S, self.u
        T = self.TAIL; n = len(T) - 1
        rr = np.linspace(0.05, 0.022, n + 1) * u * self.tail_r
        for i in range(n):
            s.add(cone(T[i], T[i + 1], rr[i], rr[i + 1]), 0.03 * u, f"tail_{i + 1:02d}", 0.05 * u)

    # ------------------------------------------------------------ regions
    def fur_length(self, P):
        """Multiplier of the fur depth: short on the face and lower legs, long on the ruff and the tail, none on the
        nose, pads, lips and eye rims."""
        u = self.u
        L = np.ones(len(P), K.F)
        legz = self.height * 0.42
        lower = sstep(legz, legz - 0.12 * u, P[:, 2]) * sstep(-0.1 * u, 0.0, -np.abs(P[:, 1] - (self.Ys + self.Yh) / 2) + 0.9 * u)
        L = L * (1 - lower * (1 - self.leg_fur))
        dh = np.linalg.norm(P - A(self.hp(1.1, 0, 0)), axis=1) / (self.HS * 1.6)
        L = L * (1 - sstep(1.2, 0.7, dh) * (1 - self.face_fur))
        dn = np.linalg.norm(P - A((self.N0 + self.N1) / 2), axis=1) / (0.2 * u)
        L = L * (1 + sstep(1.3, 0.6, dn) * (self.ruff - 1))
        dt = np.min([np.linalg.norm(P - A(t), axis=1) for t in self.TAIL[1:]], axis=0) / (0.1 * u * self.tail_r)
        L = L * (1 + sstep(1.2, 0.6, dt) * (self.tail_fur - 1))
        if self.pillar:                                                    # a shaggy skirt: longer hair down the flanks
            fl = sstep(self.height * 0.8, self.height * 0.55, P[:, 2]) * sstep(-0.1 * u, 0.0, -np.abs(P[:, 1] - (self.Ys + self.Yh) / 2) + 0.4 * u)
            L = L * (1 + 0.6 * fl * sstep(legz - 0.05 * u, legz + 0.1 * u, P[:, 2]))
        return L * (1 - self.bare(P))

    def bare(self, P):
        b = np.zeros(len(P), K.F)
        for f, v in self.bare_regions:
            b = np.maximum(b, np.clip(f(P), 0, 1) * v)
        if hasattr(self, "ear_inner"):
            for base, d, L, nf in self.ear_inner:
                rel = P - A(base); t = rel @ A(d)
                inside = sstep(0.0, -0.01 * self.HS, (rel @ A(nf))) * sstep(L * 0.1, L * 0.25, t) * sstep(L * 0.95, L * 0.7, t)
                b = np.maximum(b, inside * 0.0)
        return b

    def flows(self):
        legz = self.height * 0.45
        if self.pillar:                                                    # long hair hangs: back and down the flanks
            return [((0, 0.5, -1.0), None), ((0, 0.12, -1.0), lambda P: sstep(legz, legz - 0.1 * self.u, P[:, 2]))]
        return [((0, 1.0, -0.35), None),                                                   # along the body, to the tail
                ((0, 0.12, -1.0), lambda P: sstep(legz, legz - 0.1 * self.u, P[:, 2])),       # down the legs
                ((0, 0.6, -0.8), lambda P: sstep(0.5, -0.2, (P - A(self.N1)) @ A(unit((0, -0.6, 0.5))) / (0.25 * self.u)) * 0.0)]

    def weights(self, V, sharp=0.12, junction=None, midline=None):
        """Skin weights from the tagged primitives (Shape.weights: each bone's nearest primitive, softmax over distance),
        then two fixes where a leg meets the trunk, which is where quadruped clips tore the skin:
        - junction: the split between a leg's top bones (shoulder/hip, upper) and the trunk is softened, their weight
          ratio taken to the power 1/junction, so the armpit and groin shear over a band ~junction times wider instead
          of tearing across one or two edges (dragon attack 7.2x at chest<->front upper);
        - midline: those top bones let go toward the midline (over `midline` x u), handing their weight to the chest or
          pelvis, so the skin under the pelvis and the brisket is not split between the left and right legs, which
          swing apart (the old hard cut at the midline tore 9-11x under dragon and hydra hips).
        Other leg bones and any other _l_/_r_ bone keep the hard cut just past the midline.
        Opt-in (see DEFAULTS): junction_all widens the junction to every bone of the leg, knee softens upper/lower the same
        way, tail_clear lowers the tail bones' affinity where the pelvis or spine_01 is nearer."""
        KJ = self.junction if junction is None else junction
        MID = self.midline if midline is None else midline
        u = self.u
        P = V.astype(K.F)
        w = {}
        for op, f, k, bone, r in self.S.ops:                       # per bone log-affinity
            if op != "u" or bone is None:
                continue
            l = -np.maximum(f(P), 0.0).astype(K.F) / K.F(max(0.0015, sharp * r))
            w[bone] = np.maximum(w[bone], l) if bone in w else l
        if self.tail_clear:
            tb = [b for b in w if b.startswith("tail_")]
            tr = [b for b in ("pelvis", "spine_01") if b in w]
            if tb and tr:
                pen = np.minimum(np.max(np.stack([w[b] for b in tb]), 0) - np.max(np.stack([w[b] for b in tr]), 0), 0.0) * K.F(self.tail_clear)
                for b in tb:
                    w[b] = w[b] + pen
        top = None
        for v in w.values():
            top = v.copy() if top is None else np.maximum(top, v, out=top)
        for b in w:                                                # softmax, shifted so a far point never underflows to 0/0
            w[b] = np.exp(w[b] - top)
        tot = sum(w.values())
        for b in w:
            w[b] /= tot
        if KJ and KJ != 1:
            trunk = [b for b in w if not b.startswith(LEGS)]
            for leg in LEGS:
                J = [b for b in ((f"{leg}_shoulder", f"{leg}_hip", f"{leg}_upper") + ((f"{leg}_lower", f"{leg}_ankle", f"{leg}_foot")
                                                                                  if self.junction_all else ())) if b in w]
                if not J or not trunk:
                    continue
                mJ = sum(w[b] for b in J); mT = sum(w[b] for b in trunk)
                with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                    r = (mJ / mT) ** (1.0 / KJ)
                    pJ = np.where(mT > 0, (mJ + mT) * r / (1 + r), mJ + mT)
                    sJ = np.where(mJ > 0, pJ / mJ, 0.0).astype(K.F)
                    sT = np.where(mT > 0, (mJ + mT - pJ) / mT, 0.0).astype(K.F)
                for b in J:
                    w[b] = w[b] * sJ
                for b in trunk:
                    w[b] = w[b] * sT
        if self.knee and self.knee != 1:
            for leg in LEGS:
                a_, b_ = f"{leg}_upper", f"{leg}_lower"
                if a_ not in w or b_ not in w:
                    continue
                mA, mB = w[a_], w[b_]
                with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                    r = (mA / mB) ** (1.0 / self.knee)
                    pA = np.where(mB > 0, (mA + mB) * r / (1 + r), mA + mB)
                w[a_], w[b_] = pA.astype(K.F), (mA + mB - pA).astype(K.F)
        for b in w:
            w[b][w[b] < 0.03] = 0.0
        for bn in list(w):
            if MID and bn.startswith(LEGS) and bn.endswith(("_shoulder", "_hip", "_upper")):
                sg = 1 if bn.startswith(("front_l", "hind_l")) else -1
                fade = sstep(0.0, MID * u, sg * V[:, 0]).astype(K.F)
                root = "chest" if bn.startswith("front") else "pelvis"
                if root in w:
                    w[root] = w[root] + w[bn] * (1 - fade)
                w[bn] = w[bn] * fade
            elif "_l_" in bn:
                w[bn][V[:, 0] < -0.012 * self.u] = 0.0
            elif "_r_" in bn:
                w[bn][V[:, 0] > 0.012 * self.u] = 0.0
        tot = sum(w.values()) + 1e-12
        return {bn: v / tot for bn, v in w.items()}

    def box(self, pad=None):
        lr = self.leg_r * math.sqrt(self.bulk)
        pad = pad if pad is not None else 0.06 * self.u + self.fur * 3 + 0.1 * self.u * max(0.0, lr - 1.0) + 0.06 * self.u * max(0.0, self.bulk - 1.0)
        P = np.concatenate([self.TAIL, [self.NOSE, self.hp(0.5, 0, 2.2), np.array([0, 0, self.height + 0.2 * self.u])], [v for v in self.F.values()], [v for v in self.H.values()]])
        lo = P.min(0) - pad; hi = P.max(0) + pad
        lo[0] = -max(abs(lo[0]), hi[0]) - 0.1 * self.u; hi[0] = -lo[0]; lo[2] = -0.01
        # the joints under-predict the flesh on small, chubby builds (the rat was clipped flat at +-4 cm and meshed as
        # open rings): widen any face the body still crosses (the floor stays: it is the ground cut)
        margin = 2 * self.fur + 0.03 * self.u
        for _ in range(8):
            grew = False
            for ax in range(3):
                for side in ((0, 1) if ax < 2 else (1,)):
                    a, b = [i for i in range(3) if i != ax]
                    g = np.stack(np.meshgrid(np.linspace(lo[a], hi[a], 48), np.linspace(lo[b], hi[b], 48), indexing="ij"), -1).reshape(-1, 2)
                    F = np.zeros((len(g), 3)); F[:, a] = g[:, 0]; F[:, b] = g[:, 1]; F[:, ax] = hi[ax] if side else lo[ax]
                    if (self.S(F.astype(K.F)) < margin).any():
                        step = 0.15 * (hi[ax] - lo[ax])
                        if side:
                            hi[ax] += step
                        else:
                            lo[ax] -= step
                        grew = True
            if not grew:
                break
        lo[0] = min(lo[0], -hi[0]); hi[0] = -lo[0]                       # grow only: keep the old side margin
        return lo, hi

    # ------------------------------------------------------------ making it
    def build(self, arm, skin, eye, claw=None, tone=None, accent=None, fur=True, h=None, feathers=None, feather_cell=None):
        """The skin (one mesh: body, head, legs), eyes, and claws or hooves. tone(V, N) / accent(V, N) -> 0..1 per vertex
        (fur_mat's attributes); default tone: countershaded, dark along the back, pale underneath."""
        import time
        t0 = time.time()
        field = K.Fur(self.S, self.fur, self.fur_cell, self.fur_stretch, self.flows(), self.fur_length, feathers=feathers,
                      feather_cell=feather_cell) if fur and self.fur > 0 else self.S
        lo, hi = self.box()
        h = h or ((0.006 if self.fast else 0.0028) * self.u)
        V, Q = field.mesh(lo, hi, h, band=8)
        Nn = K.vertex_normals(V, Q)
        groove = (1 - field.clump(V.astype(K.F))) * np.clip(self.fur_length(V.astype(K.F)), 0, 1) if field is not self.S else np.zeros(len(V))
        bare = self.bare(V.astype(K.F))
        tn = tone(V, Nn) if tone else 0.5 + 0.45 * sstep(0.2, 0.85, Nn[:, 2]) * sstep(self.height * 0.55, self.height * 0.8, V[:, 2]) - 0.5 * sstep(-0.1, -0.6, Nn[:, 2])
        attrs = {"tone": np.clip(tn, 0, 1), "groove": groove, "bare": bare,
                 "accent": np.clip(accent(V, Nn), 0, 1) if accent else np.zeros(len(V))}
        out = [Part(f"{self.prefix}_Body").add((V, Q), skin, weights=self.weights(V), attrs=attrs).object(arm)]
        print("  body", len(V), "verts", round(time.time() - t0, 1), "s", flush=True)
        if field is not self.S:                                                    # the game mesh's smooth fur envelope
            env = K.Fur(self.S, self.fur, self.fur_cell, self.fur_stretch, self.flows(), self.fur_length, envelope=True)
            EV, EQ = env.mesh(lo, hi, h * 2.0, band=8)
            K.game_proxy(out[0], Part(f"{self.prefix}_Body_GameProxy").add((EV, EQ), skin, weights=self.weights(EV)).object(arm))
            print("  envelope", len(EV), "verts", round(time.time() - t0, 1), "s", flush=True)
        p = Part(f"{self.prefix}_Eyes")
        for c, look, er in self.EYES:
            t = np.linspace(0, np.pi, 18)[1:-1]
            EV, EF = K.lathe(np.stack([np.sin(t) * er, np.cos(t) * er], 1)[::-1], 22)
            EV[-2] = (0, 0, -er); EV[-1] = (0, 0, er)
            ang = np.arccos(np.clip(EV[:, 2] / er, -1, 1))
            p.add((K.xf(EV, K.frame(c, look, (0, 0, 1))), EF), eye, bone="head", attrs={"eye": ang})
        if self.EYES:
            out.append(p.object(arm))
        if claw is not None:
            p = Part(f"{self.prefix}_Claws")
            for leg, tp, d in getattr(self, "toe_tips", []):
                a = tp + d * 0.008 * self.u + np.array([0, 0, 0.002]) * self.u
                b = a + d * 0.03 * self.u * self.paws + np.array([0, 0, -0.016]) * self.u
                p.add(K.tube(K.smooth_path([a, (a + b) / 2 + np.array([0, 0, 0.004]) * self.u, b], 6), np.linspace(0.0075, 0.001, 6) * self.u * self.paws, 8), claw, bone=f"{leg}_foot")
            for leg, c, r in getattr(self, "hooves", []):
                prof = [(r * 0.92, 0.0), (r, 0.004 * self.u), (r * 0.88, 0.07 * self.u), (r * 0.7, 0.085 * self.u), (0.001, 0.088 * self.u)]
                if self.equine:                                                  # a horse's hoof: low, the wall sloping in
                    prof = [(r * 0.95, 0.0), (r, 0.004 * self.u), (r * 0.82, 0.04 * self.u), (r * 0.6, 0.048 * self.u), (0.001, 0.05 * self.u)]
                V_, F_ = K.lathe(prof, 24, K.move(c))
                p.add((V_, F_), claw, bone=f"{leg}_foot")
            for leg, c, r in getattr(self, "nails", []):                         # pillar feet: rounded nails
                V_, F_ = K.ball(c, r, 12, squash=(1.0, 1.0, 1.25))
                p.add((V_, F_), claw, bone=f"{leg}_foot")
            if p.V:
                out.append(p.object(arm, sharp=50))
        print("  eyes, claws", round(time.time() - t0, 1), "s", flush=True)
        return out
