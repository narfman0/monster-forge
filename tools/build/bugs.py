"""Scorpions, crabs and insects on the arthropod kit (tools/build/arthropod.py), plus their table.

A recipe is two lines:   from bugs import make;  build, LOOK = make("giant-scorpion")
Kinds: scorpion (pincers, a segmented tail arched over the back with a stinger), crab (a wide flat carapace, pincers,
eyes on stalks, no abdomen), insect (three pairs of legs, a head with mandibles, antennae and compound eyes, optional
wing cases or wings, an optional stinger). Extra bones: head, mandible_l/r, antenna_l/r_1..2, tail_01..N, stinger,
claw_l/r, claw_l/r_f, wing_l/r.
"""
import math
import numpy as np
import kit as K
from kit import A, Part, sphere, ellipsoid, cone, chain, sstep, unit
from arthropod import Arthropod

MIR = np.array([-1.0, 1.0, 1.0])
EXTRA = dict(kind="scorpion", claws=1.0, tail=1.0, tail_segments=5, mandibles=1.0, antennae=1.0, wings="none", stinger=1.0,
             carapace=1.0, plates=1.0,
             lobster=0.0,       # crabs: a segmented lobster tail behind the carapace (length x u) ending in a tail fan (the chuul)
             mouth_tentacles=0,  # crabs: this many writhing tentacles round the mouth under the carapace's front edge (the chuul)
             claw_clear=0.0,    # 0..1: shift each pincer out (a little forward and up) by the least amount that clears that side's
                                # legs; big chelae built through the first legs' tibiae tore the attack and death clips
             claw_lay=0.0,      # 0..1 crabs: re-lay the pincer arms in front of the first legs: the arm's root moves forward and down
                                # under the carapace's front edge, the upper arm (merus) turns inward, and the leg fan turns back
                                # (front pair most, hind pair not at all) by the least angle that keeps arm and hand clear of that
                                # side's legs; the arms had run along leg 1's femur and knee (giant crab, chuul attack/death 10-11x)
             leg_clear=0.0)     # 0..1 insects: turn each leg round the thorax (hip and all, toward straight out) by the least angle that
                                # keeps it clear of the mandibles, the head and the abdomen (knee to tip); front legs meshed into the mandibles and
                                # hind tarsi into the abdomen tore the attack and death clips (ankheg 22x, giant fire beetle 19x)


class Bug(Arthropod):
    def __init__(self, prefix, fast=False, **kw):
        ex = {k: kw.pop(k) for k in list(kw) if k in EXTRA}
        self.__dict__.update(EXTRA); self.__dict__.update(ex)
        kw.setdefault("hair", 0.0); kw.setdefault("bristles", 0.0)
        if self.kind == "insect":
            kw.setdefault("legs", 3); kw.setdefault("eyes", 0); kw.setdefault("fangs", 0.35)
        if self.kind == "centipede":
            kw.setdefault("eyes", 0); kw.setdefault("fangs", 0.35)
        if self.kind == "crab":
            kw.setdefault("eyes", 0); kw.setdefault("fangs", 0.25)
        if self.kind == "scorpion":
            kw.setdefault("eyes", 4); kw.setdefault("fangs", 0.45); kw.setdefault("eye_size", 0.6)
        super().__init__(prefix, fast, **kw)
        u = self.u
        # drop the spider's abdomen, pedipalps and (for insects) chelicerae; rebuild them per kind
        drop = {"abdomen"} | {f"palp_{s}_{k}" for s in "lr" for k in (1, 2)}
        self.S.ops = [o for o in self.S.ops if not (len(o) > 3 and o[3] in drop)]
        self.extra_bones = []
        if self.kind == "scorpion":
            self._scorpion()
        elif self.kind == "crab":
            self._crab()
        elif self.kind == "centipede":
            self.wings = "none"
            self._insect(centipede=True)
        else:
            self._insect()

    # ------------------------------------------------------------ kinds
    @staticmethod
    def _plates(start, direction, n, length, r0, r1, flat):
        """[(centre, radii)] of _segments' plates."""
        out = []
        for i in range(n):
            t = (i + 0.5) / n
            r = r0 + (r1 - r0) * t
            out.append((start + direction * length * t, (r, length / n * 0.62, r * flat)))
        return out

    def _segments(self, start, direction, n, length, r0, r1, flat, bone):
        """A row of flattened plates along `direction` (a mesosoma, an ankheg's abdomen)."""
        s, u = self.S, self.u
        pts = []
        for c, rad in self._plates(start, direction, n, length, r0, r1, flat):
            s.add(ellipsoid(c, rad), 0.02 * u, bone, rad[0])
            pts.append(c)
        return pts

    # insect parts, as numbers: _insect builds them and _legs_points keeps the legs clear of them
    def _head_spec(self):
        return self.PRO + np.array([0, -self.PRO_R[1] * 1.25, 0.03 * self.u]), 0.21 * self.u

    def _mand_spec(self, sg, hc, hr):
        u = self.u
        a = hc + np.array([sg * 0.07, -hr * 0.8, -0.06 * u])
        b = a + np.array([sg * 0.1, -0.16, -0.01]) * u * self.mandibles
        c = b + np.array([-sg * 0.13, -0.08, 0.0]) * u * self.mandibles
        return np.array([a, b, c]), [0.04 * u * self.mandibles, 0.032 * u * self.mandibles, 0.006 * u]

    def _abd_spec(self, centipede=False):
        """(petiole cone or None, _segments args) of the insect abdomen."""
        u = self.u
        L = 0.9 * u * self.abdomen_len
        start = self.WAIST + np.array([0, 0.03, 0.0]) * u
        pet = None
        if self.wings == "wasp":                                    # a thin petiole and a pointed, banded abdomen
            pet = (self.WAIST - np.array([0, 0.03, 0]) * u, start + np.array([0, 0.08, 0.0]) * u, 0.04 * u, 0.04 * u)
            start = start + np.array([0, 0.08, 0.0]) * u
            seg = (start, unit(np.array([0, 1.0, -0.35])), 6, L, 0.17 * u * self.abdomen, 0.06 * u, 0.95)
        elif self.wings == "elytra":                                # a beetle: a big domed abdomen under the wing cases
            seg = (start, np.array([0, 1.0, 0.0]), 5, L, 0.26 * u * self.abdomen, 0.2 * u * self.abdomen, 0.6)
        elif centipede:                                            # a long chain of plates down the line of legs
            L = (self.line + 0.2) * u
            seg = (self.PRO + np.array([0, 0.0, -0.02]) * u, np.array([0, 1.0, -0.02]), max(6, self.legs + 1), L,
                   0.2 * u * self.abdomen, 0.12 * u * self.abdomen, 0.55)
        else:                                                      # an ankheg's long segmented abdomen
            seg = (start, np.array([0, 1.0, -0.08]), 8, L, 0.22 * u * self.abdomen, 0.15 * u * self.abdomen, 0.65)
        return pet, seg

    def _legs_points(self):
        super()._legs_points()
        if self.kind == "crab" and self.claw_lay > 0:
            self._lay_legs()
        if self.kind != "insect" or not self.leg_clear:
            return
        u = self.u; rs = self._leg_radii(); T = np.linspace(0.0, 1.0, 15)
        hc, hr = self._head_spec()
        head = ellipsoid(hc, (hr * 1.05, hr * 0.95, hr * 0.9))
        pet, seg = self._abd_spec()
        abd = [ellipsoid(c, rad) for c, rad in self._plates(*seg)] + ([cone(*pet)] if pet else [])
        need = 0.03 * u
        azs, lens = self._leg_layout()
        legs, self.leg_turn = [], []
        for nm, sg, P in self.LEGS:
            i = int(nm[len("leg_l"):]) - 1
            a0 = azs[i] * self.spread
            mand = chain(*self._mand_spec(sg, hc, hr))

            def gap(Q):
                g = 9.0
                for k in range(1, 5):
                    pts = (Q[k][None, :] + T[:, None] * (Q[k + 1] - Q[k])[None, :]).astype(K.F)
                    rr = (rs[k] + (rs[k + 1] - rs[k]) * T) * 1.15
                    fs = [mand] + (abd + [head] if k >= 2 else [])      # the femur's root sits under the head / beside the abdomen
                    g = min(g, min(float(np.min(f(pts) - rr)) for f in fs))
                return g
            deg = 0.0
            while deg < 45.0 and deg < abs(a0) and gap(self._leg_pts(sg, a0 - math.copysign(deg, a0), lens[i])) < need:
                deg += 1.0
            deg *= self.leg_clear
            self.leg_turn.append(deg)
            legs.append((nm, sg, self._leg_pts(sg, a0 - math.copysign(deg, a0), lens[i]) if deg > 0 else P))
        self.LEGS = legs

    def _arm_pts(self, sg, size, reach):
        """Root, elbow, wrist, hand and finger tip of a pincer arm (claw_lay re-laid, before any claw_clear shift)."""
        u = self.u
        front = self.PRO + np.array([0, -self.PRO_R[1] * 0.9, -0.02 * u])
        p0 = front + np.array([sg * 0.12, 0.02, 0.0]) * u
        p1 = p0 + np.array([sg * 0.22, -0.12, 0.1]) * u * reach
        p2 = p1 + np.array([sg * 0.05, -0.28, 0.02]) * u * reach
        hand = p2 + np.array([-sg * 0.02, -0.2, 0.0]) * u * size
        tip = hand + np.array([-sg * 0.03, -0.25, 0.0]) * u * size
        if self.kind == "crab" and self.claw_lay > 0:
            k = self.claw_lay
            v = np.array([0.0, -0.06, -0.04]) * u * k                 # the root forward and down, under the carapace's front edge
            t = math.radians(20.0 * k) * -sg                           # the upper arm turned inward about the root (the rest carried along)
            Rz = np.array([[math.cos(t), -math.sin(t), 0.0], [math.sin(t), math.cos(t), 0.0], [0.0, 0.0, 1.0]])
            p0 = p0 + v
            q1 = p0 + Rz @ (p1 + v - p0)
            dv = q1 - p1
            p1, p2, hand, tip = q1, p2 + dv, hand + dv, tip + dv
        return p0, p1, p2, hand, tip

    def _arm_fs(self, sg, p0, p1, p2, hand, tip, r, size):
        """The SDFs of a pincer arm: upper arm, forearm, hand, fixed and moving finger (as _pincers builds them)."""
        u = self.u
        return [cone(p0, p1, r * 0.8, r * 0.7), cone(p1, p2, r * 0.75, r * 0.85),
                ellipsoid((p2 + hand) / 2, (r * 1.9, np.linalg.norm(hand - p2) * 0.65, r * 1.5)),
                chain(np.array([hand, hand + (tip - hand) * 0.5 + np.array([sg * 0.025, 0, 0]) * u * size, tip + np.array([sg * 0.02, 0, 0]) * u * size]),
                      [r * 1.0, r * 0.6, r * 0.12]),
                chain(np.array([hand + np.array([-sg * 0.04, 0, 0]) * u * size, hand + (tip - hand) * 0.5 + np.array([-sg * 0.06, 0, 0]) * u * size,
                                tip + np.array([-sg * 0.035, 0.02, 0]) * u * size]), [r * 0.8, r * 0.5, r * 0.1])]

    def _lay_legs(self):
        """claw_lay: turn the leg fan back round the body (leg i of n by (1 - i/(n-1)) of the angle, hips moving with it) by the
        least angle that keeps the re-laid pincer arm a margin clear of every leg on its side: forearm, hand and fingers off the
        femur..tarsus, the upper arm off the tibia..tarsus and not into the femur (their roots share the carapace's edge)."""
        u = self.u; rs = self._leg_radii(); T = np.linspace(0.0, 1.0, 15)
        size, reach = 1.25 * self.claws, 0.75
        r = 0.05 * u * size
        azs, lens = self._leg_layout(); n = len(azs)
        need = 0.03 * u * self.claw_lay
        fs = {sg: self._arm_fs(sg, *self._arm_pts(sg, size, reach), r, size) for sg in (1, -1)}

        def legs(deg):
            return [(f"leg_{side}{i + 1}", sg, self._leg_pts(sg, azs[i] * self.spread + deg * (1 - i / max(1, n - 1)), lens[i]))
                    for sg, side in ((1, "l"), (-1, "r")) for i in range(n)]

        def ok(L):
            for nm, sg, P in L:
                for k in range(1, 5):
                    pts = (P[k][None, :] + T[:, None] * (P[k + 1] - P[k])[None, :]).astype(K.F)
                    rr = (rs[k] + (rs[k + 1] - rs[k]) * T) * 1.15
                    for j, f in enumerate(fs[sg]):
                        if float(np.min(f(pts) - rr)) < (0.0 if (j == 0 and k == 1) else need):
                            return False
            return True
        deg = 0.0
        while deg < 25.0 and not ok(legs(deg)):
            deg += 1.0
        self.leg_back = deg
        if deg > 0:
            self.LEGS = legs(deg)

    def _pincers(self, size, reach):
        """Big chelae on the pedipalps: an arm reaching forward, a swollen hand and two tapered fingers."""
        s, u = self.S, self.u
        front = self.PRO + np.array([0, -self.PRO_R[1] * 0.9, -0.02 * u])
        self.CLAW = {}
        for sg, side in ((1, "l"), (-1, "r")):
            p0, p1, p2, hand, tip = self._arm_pts(sg, size, reach)
            r = 0.05 * u * size
            if self.claw_clear > 0:
                v = self._claw_shift(sg, side, p1, p2, hand, tip, r, size)
                p1 = p1 + 0.5 * v; p2 = p2 + v; hand = hand + v; tip = tip + v
            s.add(cone(p0, p1, r * 0.8, r * 0.7), 0.01 * u, f"palp_{side}_1", r)
            s.add(cone(p1, p2, r * 0.75, r * 0.85), 0.01 * u, f"palp_{side}_2", r)
            s.add(ellipsoid((p2 + hand) / 2, (r * 1.9, np.linalg.norm(hand - p2) * 0.65, r * 1.5)), 0.02 * u, f"claw_{side}", r)
            fixed = [hand, hand + (tip - hand) * 0.5 + np.array([sg * 0.025, 0, 0]) * u * size, tip + np.array([sg * 0.02, 0, 0]) * u * size]
            s.add(chain(np.array(fixed), [r * 1.0, r * 0.6, r * 0.12]), 0.01 * u, f"claw_{side}", r)
            mov = [hand + np.array([-sg * 0.04, 0, 0]) * u * size, hand + (tip - hand) * 0.5 + np.array([-sg * 0.06, 0, 0]) * u * size,
                   tip + np.array([-sg * 0.035, 0.02, 0]) * u * size]
            s.add(chain(np.array(mov), [r * 0.8, r * 0.5, r * 0.1]), 0.008 * u, f"claw_{side}_f", r)
            self.PALP[side] = [p0, p1, p1, p2]
            self.CLAW[side] = (p2, hand, mov[0], mov[-1])
            self.CLAW_TIPS = getattr(self, "CLAW_TIPS", []) + [fixed[-1], mov[-1], fixed[1], mov[1]]
            self.extra_bones += [(f"claw_{side}", f"palp_{side}_2", tuple(p2), tuple(hand), (0, 0, 1), True),
                                 (f"claw_{side}_f", f"claw_{side}", tuple(mov[0]), tuple(mov[-1]), (0, 0, 1), True)]

    def _claw_shift(self, sg, side, p1, p2, hand, tip, r, size):
        """The least shift along (out, back 0.5, up 0.3) that keeps the pincer's forearm, hand and fingers a margin clear of
        every leg on its side (femur..tarsus, swollen 15 %); the forearm's root moves half as far. Scaled by claw_clear."""
        u = self.u; rs = self._leg_radii(); T = np.linspace(0.0, 1.0, 15)
        legs = [P for name, s_, P in self.LEGS if s_ == sg]
        dv = unit(np.array([sg * 1.0, -0.5, 0.3]))
        need = 0.03 * u

        def gap(v):
            q1, q2, h, t = p1 + 0.5 * v, p2 + v, hand + v, tip + v
            fs = [cone(q1, q2, r * 0.75, r * 0.85), ellipsoid((q2 + h) / 2, (r * 1.9, np.linalg.norm(h - q2) * 0.65, r * 1.5)),
                  chain(np.array([h, h + (t - h) * 0.5 + np.array([sg * 0.025, 0, 0]) * u * size, t]), [r, r * 0.6, r * 0.12]),
                  chain(np.array([h + np.array([-sg * 0.04, 0, 0]) * u * size, h + (t - h) * 0.5 + np.array([-sg * 0.06, 0, 0]) * u * size, t]),
                        [r * 0.8, r * 0.5, r * 0.1])]
            g = 9.0
            for P in legs:
                for k in range(1, 5):
                    pts = (P[k][None, :] + T[:, None] * (P[k + 1] - P[k])[None, :]).astype(K.F)
                    rr = (rs[k] + (rs[k + 1] - rs[k]) * T) * 1.15
                    g = min(g, min(float(np.min(f(pts) - rr)) for f in fs))
            return g
        t = 0.0
        while t < 0.4 and gap(dv * t * u) < need:
            t += 0.01
        t *= self.claw_clear
        self.claw_shift = getattr(self, "claw_shift", []) + [round(t, 3)]
        return dv * t * u

    def _scorpion(self):
        s, u = self.S, self.u
        back = self.WAIST - np.array([0, 0.02, 0.02]) * u
        L = 0.85 * u * self.abdomen_len
        segs = self._segments(back, np.array([0, 1.0, -0.05]), 7, L, 0.2 * u * self.abdomen, 0.12 * u * self.abdomen, 0.45, "abdomen")
        self.ABD = np.mean(segs, axis=0); self.ABD_R = np.array([0.2, L / 2, 0.09]) * np.array([u, 1, u])
        end = back + np.array([0, 1.0, -0.05]) * L
        # the tail: an arc up and forward over the back
        n = self.tail_segments; TL = 1.05 * u * self.tail
        pts = [end]
        for i in range(n + 1):
            a = math.radians(-5 + 205 * ((i + 1) / (n + 1)) ** 1.2)
            pts.append(pts[-1] + np.array([0, math.cos(a), math.sin(a)]) * TL / (n + 1))
        self.TAILP = pts
        rr = np.linspace(0.085, 0.06, n + 1) * u * self.tail
        par = "abdomen"
        for i in range(n):
            s.add(cone(pts[i], pts[i + 1], rr[i], rr[i + 1]), 0.012 * u, f"tail_{i + 1:02d}", rr[i])
            s.add(sphere(pts[i + 1], rr[i + 1] * 1.08), 0.01 * u, f"tail_{i + 1:02d}", rr[i])
            self.extra_bones.append((f"tail_{i + 1:02d}", par, tuple(pts[i]), tuple(pts[i + 1]), (1, 0, 0), True)); par = f"tail_{i + 1:02d}"
        # telson: a bulb and a curved sting
        b = pts[n]; d = unit(pts[n] - pts[n - 1])
        bulb = b + d * 0.08 * u * self.tail
        s.add(ellipsoid(bulb, np.array((0.07, 0.1, 0.075)) * u * self.tail * self.stinger), 0.02 * u, "stinger", 0.08 * u)
        self.STING = K.smooth_path([bulb + d * 0.06 * u, bulb + d * 0.14 * u + np.array([0, 0, -0.03]) * u, bulb + d * 0.15 * u + np.array([0, 0, -0.12]) * u], 10)
        self.extra_bones.append(("stinger", par, tuple(b), tuple(bulb + d * 0.15 * u), (1, 0, 0), True))
        self._pincers(1.0 * self.claws, 1.0)

    def _crab(self):
        s, u = self.S, self.u
        # a wide flat carapace instead of the spider's prosoma
        self.S.ops = [o for o in self.S.ops if not (len(o) > 3 and o[3] == "body")]
        c = self.PRO + np.array([0, 0.05, 0.0]) * u
        R = np.array([0.42, 0.3, 0.13]) * u * self.carapace
        s.add(ellipsoid(c, R), 0.04 * u, "body", 0.3 * u)
        s.add(ellipsoid(c + np.array([0, -0.1, 0.04]) * u, R * np.array([0.8, 0.6, 0.7])), 0.05 * u, "body", 0.3 * u)
        for sg in (1, -1):                                         # spiny front edge, eyestalks
            for k in range(4):
                q = c + np.array([sg * (0.12 + 0.09 * k), -R[1] * (0.95 - 0.15 * k), 0.02 * u])
                s.add(cone(q, q + np.array([sg * 0.03, -0.05, 0.02]) * u, 0.025 * u, 0.004 * u), 0.008 * u, "body", 0.03 * u)
        self.ABD = c; self.ABD_R = R
        self.TAIL_END = None
        if self.lobster:                                           # a lobster's tail: plates tapering back, a five-blade fan
            start = c + np.array([0, R[1] * 0.75, -0.03 * u])
            dn = unit(np.array([0, 1.0, -0.12]))
            L = 0.85 * u * self.lobster
            self.TAIL_SEGS = self._segments(start, dn, 6, L, R[0] * 0.55, R[0] * 0.3, 0.42, "abdomen")
            self.TAIL0, end = start, start + dn * L
            for a in (-44, -22, 0, 22, 44):
                t = math.radians(a)
                Rz = np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1.0]])
                s.add(ellipsoid(end + Rz @ np.array([0, 0.11, -0.01]) * u, np.array([0.055, 0.12, 0.018]) * u * self.lobster, Rz),
                      0.02 * u, "abdomen", 0.05 * u)
            self.TAIL_END = end + dn * 0.26 * u * self.lobster
        self.STALKS = []
        for sg in (1, -1):
            a = c + np.array([sg * 0.07, -R[1] * 0.9, 0.06]) * u
            b = a + np.array([sg * 0.02, -0.04, 0.09]) * u
            s.add(cone(a, b, 0.022 * u, 0.018 * u), 0.008 * u, "body", 0.03 * u)
            self.STALKS.append(b)
        self._pincers(1.25 * self.claws, 0.75)

    def _insect(self, centipede=False):
        s, u = self.S, self.u
        # thorax is the spider's prosoma (smaller); a head in front, a long abdomen behind
        th = self.PRO
        hc, hr = self._head_spec()
        s.add(ellipsoid(hc, (hr * 1.05, hr * 0.95, hr * 0.9)), 0.04 * u, "head", hr)
        self.HEADC = hc; self.HEADR = hr
        self.extra_bones.append(("head", "body", tuple(th - np.array([0, self.PRO_R[1], 0])), tuple(hc - np.array([0, hr, 0])), (0, 0, 1), True))
        pet, seg = self._abd_spec(centipede)
        if pet:
            s.add(cone(*pet), 0.01 * u, "abdomen", 0.04 * u)
        segs = self._segments(*seg, "abdomen")
        L = seg[3]
        start = seg[0]
        self.ABD = np.mean(segs, axis=0); self.ABD_R = np.array([0.24 * u, L / 2, 0.15 * u])
        self.ABD_END = (self.PRO + np.array([0, L, -0.02 * u])) if centipede else start + unit(np.array([0, 1.0, -0.35 if self.wings == "wasp" else 0.0])) * L
        # mandibles
        self.MAND = {}
        for sg, side in ((1, "l"), (-1, "r")):
            pts, radii = self._mand_spec(sg, hc, hr)
            a, b, c = pts
            s.add(chain(pts, radii), 0.01 * u, f"mandible_{side}", 0.04 * u)
            self.MAND[side] = (a, c)
            self.extra_bones.append((f"mandible_{side}", "head", tuple(a), tuple(c), (0, 0, 1), True))
        self.FANG = {k: (v[0], v[1]) for k, v in self.MAND.items()}
        self.PALP = {s_: [hc, hc, hc, hc] for s_ in "lr"}
        # palps/fang bones still exist in Arthropod.bones(); keep them short and inside the head

    def box(self):
        lo, hi = super().box()
        extra = [np.array(b[2]) for b in self.extra_bones] + [np.array(b[3]) for b in self.extra_bones]
        if self.kind in ("insect", "centipede"):
            extra += [self.HEADC + self.HEADR, self.HEADC - self.HEADR, self.ABD_END]
        if self.kind == "crab" and self.TAIL_END is not None:           # the lobster tail and its fan
            w = np.array([0.3, 0.0, 0.1]) * self.u * self.lobster
            extra += [self.TAIL_END + w, self.TAIL_END - w]
        if (self.claw_clear > 0 or self.claw_lay > 0) and getattr(self, "CLAW", None):     # the shifted hands' full width
            w = np.array([0.1, 0.1, 0.08]) * self.u * self.claws
            extra += [c + sg * w for p2, hand, *_ in self.CLAW.values() for c in ((p2 + hand) / 2,) for sg in (1, -1)]
        if extra:
            E = np.array(extra); pad = 0.15 * self.u
            lo = np.minimum(lo, E.min(0) - pad); hi = np.maximum(hi, E.max(0) + pad); lo[2] = -0.02 * self.u
        return lo, hi

    # ------------------------------------------------------------ skeleton and parts
    def bones(self):
        B = super().bones()
        return B + self.extra_bones

    def build(self, arm, skin, eye, fang_mat, tone=None, membrane=None, plate=None, flesh=None):
        super().build(arm, skin, eye, fang_mat, tone=tone)
        u = self.u
        p = Part(f"{self.prefix}_Extras")
        if self.kind == "scorpion" and self.stinger:
            p.add(K.tube(self.STING, np.linspace(0.03, 0.002, len(self.STING)) * u * self.tail, 10), fang_mat, bone="stinger")
        if self.kind == "crab":
            for b in self.STALKS:
                p.add(K.ball(b, 0.03 * u, 14), eye, bone="body")
            if self.mouth_tentacles and flesh is not None:             # a writhing cluster hanging from under the front edge
                c, R = self.ABD, self.ABD_R
                rng = np.random.default_rng(11)
                n = self.mouth_tentacles
                for k in range(n):
                    x = (k / max(1, n - 1) - 0.5) * R[0] * 0.7
                    a = c + np.array([x, -R[1] * 0.78, -R[2] * 0.55])
                    L = 0.42 * u * rng.uniform(0.8, 1.15)
                    out = unit(np.array([x / max(R[0], 1e-6) * 1.2, -0.7, -0.75]))
                    side = unit(np.cross(out, np.array([0, 0, 1.0])))
                    ph = rng.uniform(0, 6.28)
                    pts = [a + out * L * t + side * 0.07 * u * math.sin(ph + t * 7.0) * t + np.array([0, -0.12, 0.08]) * u * t * t for t in np.linspace(0, 1, 7)]
                    pts = [np.array([q[0], q[1], max(q[2], 0.06 * u)]) for q in pts]
                    path = K.smooth_path(pts, 22)
                    p.add(K.tube(path, np.linspace(0.032, 0.004, 22) * u, 8), flesh, bone="body")
        if self.kind in ("insect", "centipede"):
            for sg, side in ((1, "l"), (-1, "r")):                      # compound eyes and antennae
                ec = self.HEADC + np.array([sg * self.HEADR * 0.72, -self.HEADR * 0.45, self.HEADR * 0.3])
                p.add(K.ball(ec, self.HEADR * 0.42, 20, squash=(0.7, 1.0, 1.1)), eye, bone="head")
                if self.antennae:
                    a0 = self.HEADC + np.array([sg * 0.05, -self.HEADR * 0.8, self.HEADR * 0.55])
                    pts = [a0, a0 + np.array([sg * 0.1, -0.15, 0.2]) * u * self.antennae, a0 + np.array([sg * 0.25, -0.35, 0.25]) * u * self.antennae,
                           a0 + np.array([sg * 0.35, -0.55, 0.15]) * u * self.antennae]
                    p.add(K.tube(K.smooth_path(pts, 20), np.linspace(0.012, 0.005, 20) * u, 8), fang_mat, bone="head")
            if self.wings == "elytra" and plate is not None:           # two domed wing cases over the abdomen
                for sg in (1, -1):
                    nu, nv = 18, 10
                    G = np.zeros((nu, nv, 3))
                    for i, t in enumerate(np.linspace(0, 1, nu)):
                        y = self.WAIST[1] + 0.02 * u + t * (self.ABD_END[1] - self.WAIST[1]) * 1.02
                        w = 0.27 * u * self.abdomen * math.sin(math.pi * (0.15 + 0.8 * t)) ** 0.5
                        for j, v in enumerate(np.linspace(0, 1, nv)):
                            a = math.radians(90 - 100 * v)
                            G[i, j] = (self.ABD[0] + sg * w * math.cos(a) * 1.05 + sg * 0.003 * u, y, self.ABD[2] + w * 0.75 * math.sin(a) + 0.03 * u)
                    V, Fs = K.sheet(G, 0.012 * u, flip=sg < 0)
                    p.add((V, Fs), plate, bone="abdomen", attrs={"tone": np.full(len(V), 0.62)})     # base-to-dark, not the pale end
            if self.wings == "wasp" and membrane is not None:          # two pairs of clear veined wings, folded back
                for sg, side in ((1, "l"), (-1, "r")):
                    for k, (L, w, a0) in enumerate(((0.95, 0.22, 18), (0.7, 0.16, 28))):
                        root = self.PRO + np.array([sg * 0.08, 0.05 + 0.08 * k, self.PRO_R[2] * 0.8]) * np.array([1, 1, 1]) * np.array([u, u, 1])
                        d = unit(np.array([sg * math.sin(math.radians(a0)), math.cos(math.radians(a0)), 0.12]))
                        sd = unit(np.cross((0, 0, 1.0), d)) * sg
                        G = np.array([[root + d * L * u * t + sd * w * u * v * math.sin(math.pi * min(1, t * 1.1)) ** 0.6 for v in np.linspace(-0.5, 1, 5)] for t in np.linspace(0, 1, 14)])
                        V, Fs = K.sheet(G, 0.002 * u)
                        p.add((V, Fs), membrane, bone=f"wing_{side}" if False else "body")
                if self.stinger:
                    e = self.ABD_END
                    p.add(K.tube(np.array([e - np.array([0, 0.03, -0.01]) * u, e + np.array([0, 0.12, -0.05]) * u]), np.array([0.02, 0.002]) * u, 8), fang_mat, bone="abdomen")
        p.object(arm, sharp=45)


def chitin_mat(name, base, dark, pale, rough=0.32, coat=0.7, metal=0.0, glow=None):
    """Glossy chitin: `tone` (0 pale .. 0.5 base .. 1 dark) ramp, fine pitting, a clear coat."""
    m, nt, b = K._new(name); N = K.Nodes(nt)
    col = N.ramp(N.attr("tone"), [(0.0, pale), (0.5, base), (1.0, dark)])
    P = N.rest()
    pit = N.noise(P, 180.0, 2.0, 0.5)
    col = N.mix(N.math("MULTIPLY", N.ramp(pit, [(0.45, (0, 0, 0)), (0.7, (1, 1, 1))]), 0.25), col, N.mix(1.0, col, (0.6, 0.6, 0.6), "MULTIPLY"))
    col = N.grime(col, 0.35)
    N.link(col, b.inputs["Base Color"])
    K._set(b, rough=rough, metal=metal, coat=coat)
    N.link(N.bump(pit, 0.25, 0.0015), b.inputs["Normal"])
    return m


def shell_mat(name, base, dark, pale, scale=1.0, mottle=0.6, spot=None, spots=0.0, rough=0.55, coat=0.05, blotch=None):
    """Crustacean shell: the `tone` ramp (0 pale .. 0.5 base .. 1 dark) broken by broad blotches (darker patches and a lighter
    wash), optional speckles (`spot` colour in some voronoi cells), fine pitting, worn lighter ridges, grime in the creases, a
    knobbly bump and patchy roughness: a matte, weathered shell rather than glossy plastic. Noise is in units of `scale` (u)."""
    m, nt, b = K._new(name); N = K.Nodes(nt)
    P = N.rest()
    mp = N.node("ShaderNodeMapping"); mp.inputs["Scale"].default_value = (1.0 / scale,) * 3; N.link(P, mp.inputs[0])
    Q = mp.outputs[0]
    col = N.ramp(N.attr("tone"), [(0.0, pale), (0.5, base), (1.0, dark)])
    mot = N.noise(Q, 3.5, 4.0, 0.62)
    col = N.mix(N.math("MULTIPLY", N.ramp(mot, [(0.46, (0, 0, 0)), (0.64, (1, 1, 1))]), mottle), col,
                blotch if blotch is not None else N.mix(1.0, col, (0.4, 0.4, 0.4), "MULTIPLY"))     # dark (or `blotch`) patches
    col = N.mix(N.math("MULTIPLY", N.ramp(mot, [(0.3, (1, 1, 1)), (0.42, (0, 0, 0))]), mottle * 0.7), col, N.mix(1.0, col, (1.6, 1.5, 1.4), "MULTIPLY"))
    if spots and spot is not None:
        vo = N.voronoi(Q, 13.0, "F1")
        sp = N.ramp(K._o(vo, "Distance"), [(0.0, (1, 1, 1)), (0.25, (0, 0, 0))])
        pick = N.ramp(K._o(vo, "Color"), [(0.5, (0, 0, 0)), (0.56, (1, 1, 1))])
        col = N.mix(N.math("MULTIPLY", N.math("MULTIPLY", sp, pick), spots), col, spot)
    pit = N.noise(Q, 60.0, 2.0, 0.5)
    col = N.mix(N.math("MULTIPLY", N.ramp(pit, [(0.45, (0, 0, 0)), (0.7, (1, 1, 1))]), 0.22), col, N.mix(1.0, col, (0.55, 0.55, 0.55), "MULTIPLY"))
    col = N.edges(col, 0.3, 1.5)
    col = N.grime(col, 0.5, dirt=tuple(c * 0.3 for c in dark))
    N.link(col, b.inputs["Base Color"])
    K._set(b, rough=rough, coat=coat)
    b.inputs["Specular IOR Level"].default_value = 0.35
    N.link(N.ramp(N.noise(Q, 8.0, 2.0, 0.5), [(0.3, (rough - 0.15,) * 3), (0.7, (rough + 0.15,) * 3)]), b.inputs["Roughness"])
    knob = N.noise(Q, 18.0, 3.0, 0.6)
    N.link(N.bump(N.math("ADD", knob, N.math("MULTIPLY", pit, 0.4)), 0.45, 0.004 * scale), b.inputs["Normal"])
    return m


BUGS = {
    "scorpion": dict(look="a small desert scorpion: sandy yellow-brown glossy chitin, darker tail tip and pincers, a curved black sting",
                     a=dict(kind="scorpion", size=0.06, body_h=0.22, leg_len=0.5, knee_up=0.4, prosoma=1.2), col=((0.3, 0.2, 0.07), (0.05, 0.03, 0.015), (0.55, 0.45, 0.25))),
    "giant-scorpion": dict(look="a horse-sized scorpion: glossy black-brown chitin plates with amber edges, huge ridged pincers, "
                                "a segmented tail arched high over its back ending in a dripping sting",
                           a=dict(kind="scorpion", size=1.0, body_h=0.24, leg_len=0.52, knee_up=0.4, prosoma=1.2, claws=1.6, tail=1.15, claw_clear=1.0),
                           col=((0.06, 0.035, 0.02), (0.012, 0.008, 0.006), (0.35, 0.2, 0.06))),
    "crab": dict(look="a shore crab: a broad red-brown carapace, two pincers, eyes on stalks",
                 a=dict(kind="crab", size=0.08, body_h=0.26, leg_len=0.42, knee_up=0.35, spread=0.7, claws=1.1, carapace=1.4, claw_lay=1.0),
                 col=((0.16, 0.04, 0.018), (0.045, 0.012, 0.007), (0.55, 0.32, 0.16)),
                 shell=dict(mottle=0.8, blotch=(0.04, 0.012, 0.012), spot=(0.02, 0.008, 0.005), spots=0.8, legs=0.3)),
    "giant-crab": dict(look="a crab the size of a pony: a wide knobbly blue-grey carapace with a spiny front edge, massive uneven pincers, "
                            "eyes on stalks, barnacles",
                       a=dict(kind="crab", size=0.9, body_h=0.28, leg_len=0.42, knee_up=0.35, spread=0.7, claws=1.2, carapace=1.45,
                              claw_lay=1.0),
                       col=((0.06, 0.1, 0.14), (0.015, 0.025, 0.035), (0.5, 0.42, 0.32)),
                       shell=dict(mottle=0.6, spot=(0.45, 0.42, 0.36), spots=0.9, legs=0.25)),
    "giant-fire-beetle": dict(look="a dog-sized beetle: dark red-brown wing cases, two glowing orange glands above the eyes, "
                                   "a black head with short mandibles",
                              a=dict(kind="insect", size=0.4, body_h=0.2, leg_len=0.4, knee_up=0.26, spread=1.1, wings="elytra", mandibles=0.8, antennae=0.5,
                                     abdomen=1.35, leg_clear=1.0),
                              col=((0.075, 0.016, 0.008), (0.015, 0.005, 0.004), (0.25, 0.1, 0.05)), glands=(1.0, 0.45, 0.05)),
    "giant-wasp": dict(look="a wasp the size of a large dog: yellow and black banded abdomen, a black thorax, clear veined "
                            "wings, big compound eyes, a long sting",
                       a=dict(kind="insect", size=0.6, body_h=0.3, leg_len=0.46, knee_up=0.3, wings="wasp", mandibles=0.6, antennae=0.8, abdomen_len=1.2,
                              abdomen=1.25),
                       col=((0.6, 0.42, 0.02), (0.012, 0.01, 0.009), (0.75, 0.55, 0.02)), pattern="wasp"),
    "ankheg": dict(look="a 3 m burrowing insect: a long segmented abdomen of brown chitin plates, six clawed legs, a flat head "
                        "with huge sideways mandibles dripping acid, short antennae",
                   a=dict(kind="insect", size=1.3, body_h=0.2, leg_len=0.4, knee_up=0.26, spread=1.1, wings="none", mandibles=1.5, antennae=0.5,
                          abdomen_len=1.4, abdomen=1.3, leg_clear=1.0),
                   col=((0.09, 0.065, 0.035), (0.025, 0.018, 0.01), (0.3, 0.25, 0.14))),
}

BUGS.update({
    "giant-centipede": dict(look="a 1.5 m centipede: a long chain of glossy red-brown armoured segments, a pair of legs on each, "
                                 "venomous forcipules, long antennae", a=dict(kind="centipede", size=0.35, body_h=0.15, legs=10, line=3.6, leg_len=0.45,
                                                                               knee_up=0.35, mandibles=0.9, antennae=1.2, abdomen=0.7),
                            col=((0.25, 0.07, 0.03), (0.05, 0.015, 0.008), (0.6, 0.35, 0.12))),
    "remorhaz": dict(look="a remorhaz: a 12 m insectoid worm of pale blue-white armour plates with dozens of short legs, a wide head with "
                          "huge mandibles, and a ridge of glowing red-hot spines down its back",
                     a=dict(kind="centipede", size=2.4, body_h=0.25, legs=10, line=3.6, leg_len=0.4, knee_up=0.3, mandibles=1.4, antennae=0.3,
                            abdomen=1.1), col=((0.4, 0.45, 0.55), (0.1, 0.12, 0.16), (0.8, 0.82, 0.85)), spines=(1.0, 0.25, 0.03)),
    "chuul": dict(look="a chuul: a 2.4 m lobster-like aberration with a heavy mottled yellow-green and brown shell, a segmented lobster "
                       "tail ending in a fan, two massive dark-tipped pincers, and a cluster of writhing purple-grey tentacles around its "
                       "mouth", a=dict(kind="crab", size=1.4, body_h=0.32, legs=4, leg_len=0.45, knee_up=0.35, spread=0.7,
                                       claws=1.7, carapace=1.25, lobster=1.0, mouth_tentacles=6, claw_lay=1.0),
                  col=((0.15, 0.16, 0.045), (0.03, 0.032, 0.012), (0.5, 0.46, 0.22)),
                  shell=dict(mottle=0.9, blotch=(0.045, 0.03, 0.01), spot=(0.02, 0.025, 0.008), spots=0.6, legs=0.4, bands=True),
                  flesh=(0.2, 0.1, 0.14)),
})


def make(mid):
    E = BUGS[mid]
    look = f"{mid.replace('-', ' ').capitalize()} (SRD 5.2.1), built in Blender: {E['look']}."

    def build(fast):
        pre = "".join(w[0].upper() for w in mid.split("-"))[:3]
        Bg = Bug(pre, fast=fast, **E["a"])
        u = Bg.u

        def tone(V, N):
            t = np.full(len(V), 0.55)
            rel = (V - A(Bg.ABD)) / u
            if E.get("pattern") == "wasp":                       # black head, thorax and legs; banded yellow abdomen
                legs = sstep(0.08 * u, 0.03 * u, Bg.leg_dist(V.astype(K.F)))
                on_abd = (V[:, 1] > Bg.WAIST[1] + 0.1 * u).astype(float) * (1 - legs)
                band = sstep(-0.2, 0.2, np.sin((V[:, 1] - Bg.WAIST[1]) / u * 24.0))
                t = 1.0 * (1 - on_abd) + on_abd * (0.3 + 0.7 * band)
            else:
                t = t + 0.25 * sstep(0.1, 0.7, N[:, 2]) - 0.35 * sstep(-0.2, -0.7, N[:, 2])
            sh = E.get("shell")
            if sh:                                               # crustaceans: paler legs with darker joints, dark claw tips
                Vf = V.astype(K.F)
                legs = sstep(0.06 * u, 0.02 * u, Bg.leg_dist(Vf))
                J = np.array([P[k] for _, _, P in Bg.LEGS for k in (2, 3, 4)])
                dj = np.min(np.linalg.norm(V[:, None, :] - J[None, :, :], axis=2), axis=1)
                joint = sstep(0.07 * u, 0.035 * u, dj) * legs
                t = t * (1 - legs) + legs * (sh.get("legs", 0.35) + 0.15 * sstep(0.1, 0.7, N[:, 2])) + 0.45 * joint
                if getattr(Bg, "CLAW_TIPS", None):
                    T = np.array(Bg.CLAW_TIPS)
                    dt = np.min(np.linalg.norm(V[:, None, :] - T[None, :, :], axis=2), axis=1)
                    t = np.maximum(t, sstep(0.16 * u * Bg.claws, 0.06 * u * Bg.claws, dt))
                if sh.get("bands") and Bg.TAIL_END is not None:   # darker rings between the tail plates
                    on = sstep(Bg.TAIL0[1] - 0.05 * u, Bg.TAIL0[1] + 0.05 * u, V[:, 1])
                    seg = 0.85 * u * Bg.lobster / 6
                    ring = sstep(0.75, 0.95, np.cos((V[:, 1] - Bg.TAIL0[1]) / seg * 2 * np.pi))
                    t = t + 0.3 * on * ring * sstep(-0.2, 0.3, N[:, 2])
            return np.clip(t, 0, 1)

        base, dark, pale = E["col"]
        sh = E.get("shell")
        skin = chitin_mat(f"{pre}_Chitin", base, dark, pale) if not sh else \
            shell_mat(f"{pre}_Shell", base, dark, pale, scale=u, mottle=sh["mottle"], spot=sh.get("spot"), spots=sh.get("spots", 0.0),
                      blotch=sh.get("blotch"))
        eye = K.flat(f"{pre}_Eye", (0.01, 0.01, 0.012), 0.08, coat=1.0)
        fang = K.flat(f"{pre}_Fang", (0.015, 0.012, 0.01), 0.2, coat=0.6)
        membrane = K.glass(f"{pre}_Wing", (0.7, 0.62, 0.45), rough=0.25) if E["a"].get("wings") == "wasp" else None
        plate = chitin_mat(f"{pre}_Elytra", base, dark, pale, rough=0.22, coat=0.9) if E["a"].get("wings") == "elytra" else None
        arm = K.armature(f"{pre}_Rig", Bg.bones())
        flesh = K.flat(f"{pre}_Flesh", E["flesh"], 0.35, coat=0.5, sss=0.15) if E.get("flesh") else None
        Bg.build(arm, skin, eye, fang, tone=tone, membrane=membrane, plate=plate, flesh=flesh)
        if E.get("spines"):                                       # a remorhaz's glowing dorsal spines
            p = K.Part(f"{pre}_Spines")
            g = K.glow(f"{pre}_Heat", E["spines"], 6.0, base=(0.3, 0.05, 0.0))
            for k in range(14):
                y = Bg.PRO[1] + (k / 13) * (Bg.ABD_END[1] - Bg.PRO[1])
                top = Bg.S.trace(np.array([0, y, Bg.PRO[2] + 0.5 * u]), (0, 0, -1.0), u)
                for sg in (1, -1):
                    b0 = top + np.array([sg * 0.08 * u, 0, -0.02 * u])
                    p.add(K.tube(np.array([b0, b0 + np.array([sg * 0.05, 0.05, 0.2]) * u, b0 + np.array([sg * 0.08, 0.1, 0.32]) * u]),
                                 np.array([0.04, 0.025, 0.003]) * u, 8), g, bone="abdomen")
            p.object(arm)
        if E.get("glands"):
            p = K.Part(f"{pre}_Glands")
            g = K.glow(f"{pre}_Glow", E["glands"], 8.0, base=(0.3, 0.1, 0.0))
            for sg in (1, -1):
                p.add(K.ball(Bg.HEADC + np.array([sg * 0.06 * u, -0.02 * u, Bg.HEADR * 0.85]), 0.035 * u, 14), g, bone="head")
            p.object(arm)
        return arm
    return build, look
