"""Many-legged bodies for creatures built in code: spiders now; insects, scorpions, crabs and centipedes extend it.

    A = Arthropod("Spi", size=1.0, legs=4, ...)          # legs = pairs; see DEFAULTS
    arm = K.armature("Spi_Rig", A.bones())
    A.build(arm, skin, eye, extras=...)

Real size in metres, Z up, facing -Y, the creature's left is +X. Body: a prosoma (head and thorax) and an abdomen on a
narrow waist; legs pairs spread from front to back, each coxa, femur, patella-tibia, metatarsus, tarsus; pedipalps
and chelicerae with fangs in front. Skeleton: root, body, abdomen, fang_l/r, palp_l/r_1..2, leg_<l|r><n>_1..5. The
anim stage finds the legs by their chains reaching the ground (tools/rig_topology.py), so no names are required.
The skin is one mesh (chitin, optionally haired with kit.Fur); `bare` marks the glossy plates, `tone` the markings.
"""
import math
import numpy as np
import kit as K
from kit import A, Shape, Part, sphere, ellipsoid, cone, chain, sstep, unit

MIR = np.array([-1.0, 1.0, 1.0])
DEFAULTS = dict(
    size=1.0,                      # body unit (m): prosoma about 0.5 x size long
    body_h=0.55,                   # prosoma centre height, in size units
    legs=4, leg_len=1.0, leg_r=1.0, knee_up=0.55, spread=1.0,
    abdomen=1.0, abdomen_len=1.0, prosoma=1.0,
    eyes=8, eye_size=1.0, fangs=1.0, palps=1.0,
    hair=0.006, hair_cell=0.012, bristles=1.0,
    line=0.0,                      # >0: legs in pairs along a body this long (size units) behind the prosoma (centipedes, the remorhaz)
    abd_clear=1.0,                 # 0..1: keep the hind legs clear of the spider abdomen (a fused leg tears the skin in motion)
)


class Arthropod:
    def __init__(self, prefix, fast=False, **kw):
        bad = set(kw) - set(DEFAULTS)
        assert not bad, f"unknown arthropod settings {bad}"
        self.__dict__.update(DEFAULTS); self.__dict__.update(kw)
        self.prefix = prefix; self.fast = fast
        u = self.u = self.size
        self.S = Shape(); self.plates = []
        hb = self.body_h * u
        self.PRO = np.array([0.0, -0.2 * u, hb])                           # prosoma centre
        self.PRO_R = np.array([0.24, 0.3, 0.15]) * u * self.prosoma
        self.WAIST = self.PRO + np.array([0, self.PRO_R[1] * 0.95, 0.02 * u])
        L = self.abdomen_len
        # bugs.py (any subclass with a `kind`) drops this abdomen and builds its own: the clearance is for spiders only
        self.clear_k = self.abd_clear if not hasattr(self, "kind") and not self.line else 0.0
        back = np.array([0.0, 0.1, 0.05]) * u * self.abdomen * self.clear_k        # a longer waist: the abdomen sits behind the hind hips
        self.ABD = self.WAIST + np.array([0.0, 0.42 * u * L * self.abdomen, 0.1 * u * self.abdomen]) + back
        self.ABD_R = np.array([0.34, 0.45 * L, 0.32]) * u * self.abdomen
        self._legs_points(); self._shape()

    def _leg_layout(self):
        """Each pair's azimuth (degrees, before `spread`; - forward) and length factor."""
        n = self.legs
        azs = np.linspace(-72, 68, n) if n > 1 else [0.0]
        lens = np.interp(np.linspace(0, 1, n), [0, 0.35, 0.7, 1.0], [1.12, 1.0, 0.92, 1.08]) if n >= 3 else np.ones(n)
        return azs, lens

    def _leg_pts(self, sg, az, lf):
        """hip, coxa, femur, patella-tibia, metatarsus and tarsus ends of a leg at azimuth `az` degrees round the prosoma."""
        u = self.u
        a = math.radians(az)
        d = np.array([sg * math.cos(a), math.sin(a), 0.0])
        Ll = 1.25 * u * self.leg_len * lf
        hip = self.PRO + np.array([sg * self.PRO_R[0] * 0.78 * math.cos(a) ** 0.5, self.PRO_R[1] * 0.75 * math.sin(a), -0.05 * u])
        p1 = hip + d * 0.1 * Ll + np.array([0, 0, 0.02 * u])                         # coxa
        p2 = p1 + d * 0.32 * Ll + np.array([0, 0, self.knee_up * Ll * 0.62])        # femur up to the knee
        p3 = p2 + d * 0.25 * Ll + np.array([0, 0, 0.02 * Ll])                        # patella-tibia, level
        ground = np.array([p3[0], p3[1], 0.0]) + d * 0.32 * Ll
        p4 = p3 + (ground - p3) * 0.72 + np.array([0, 0, 0.02 * u])                  # metatarsus down
        p5 = ground + d * 0.07 * Ll + np.array([0, 0, 0.012 * u])                     # tarsus, the tip on the floor
        return [hip, p1, p2, p3, p4, p5]

    def _legs_points(self):
        u, n = self.u, self.legs
        self.LEGS = []
        azs, lens = self._leg_layout()
        for sg, side in ((1, "l"), (-1, "r")):
            for i in range(n):
                if self.line:                                    # in pairs down a long body, angled a little back
                    t = i / max(1, n - 1)
                    a = math.radians(-8 + 14 * t)
                    d = np.array([sg * math.cos(a), math.sin(a), 0.0])
                    Ll = 1.25 * u * self.leg_len
                    hip = self.PRO + np.array([sg * self.PRO_R[0] * 0.8, (-0.3 + self.line * t) * u, -0.05 * u])
                    p1 = hip + d * 0.1 * Ll + np.array([0, 0, 0.02 * u])
                    p2 = p1 + d * 0.32 * Ll + np.array([0, 0, self.knee_up * Ll * 0.62])
                    p3 = p2 + d * 0.25 * Ll + np.array([0, 0, 0.02 * Ll])
                    ground = np.array([p3[0], p3[1], 0.0]) + d * 0.32 * Ll
                    p4 = p3 + (ground - p3) * 0.72 + np.array([0, 0, 0.02 * u])
                    p5 = ground + d * 0.07 * Ll + np.array([0, 0, 0.012 * u])
                    self.LEGS.append((f"leg_{side}{i + 1}", sg, [hip, p1, p2, p3, p4, p5]))
                    continue
                P = self._leg_pts(sg, azs[i] * self.spread, lens[i])
                if self.clear_k > 0:
                    P = self._clear_abdomen(P, sg, azs[i])
                self.LEGS.append((f"leg_{side}{i + 1}", sg, P))

    def _leg_radii(self):
        r0 = 0.07 * self.u * self.leg_r
        return [r0 * 1.1, r0, r0 * 0.9, r0 * 0.72, r0 * 0.55, r0 * 0.38]

    def _clear_abdomen(self, P, sg, az):
        """Swing a leg's femur out sideways about the hip by the least yaw that keeps femur..tarsus (with their swollen
        segments, hair and a margin) clear of the abdomen ellipsoid; the legs below the knee keep their direction, so
        hind legs still trail back. A leg lying against the abdomen meshes as one surface with it, and that skin tears
        when the leg moves (giant-spider death clip ~8x; no weight rule fixes it)."""
        u = self.u; rs = self._leg_radii(); hip = P[0]
        abd = ellipsoid(self.ABD, self.ABD_R)
        T = np.linspace(0.0, 1.0, 9)
        need = 0.03 * u + 2 * self.hair                                   # past the leg's smooth blend (0.012 u) and both coats of hair
        sgn = -sg if az > 0 else sg                                       # toward straight out sideways

        def swing(deg):
            c, s_ = math.cos(math.radians(deg * sgn)), math.sin(math.radians(deg * sgn))
            Rz = np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]])
            q1 = hip + Rz @ (P[1] - hip); q2 = hip + Rz @ (P[2] - hip)
            return [hip, q1, q2] + [p + (q2 - P[2]) for p in P[3:]]

        def gap(Q):
            g = 9.0
            for k in range(1, 5):
                pts = Q[k][None, :] + T[:, None] * (Q[k + 1] - Q[k])[None, :]
                r = (rs[k] + (rs[k + 1] - rs[k]) * T) * 1.15
                g = min(g, float(np.min(abd(pts.astype(K.F)) - r)))
            return g
        deg = 0.0
        while deg < 45.0 and gap(swing(deg)) < need:
            deg += 1.0
        deg *= self.clear_k
        self.leg_yaw = getattr(self, "leg_yaw", []) + [deg]
        return swing(deg) if deg > 0 else P

    def bones(self):
        u = self.u
        B = [("root", None, (0, 0, 0), (0, -0.3 * u, 0), (0, 0, 1), False),
             ("body", "root", tuple(self.WAIST), tuple(self.PRO - np.array([0, self.PRO_R[1], 0])), (0, 0, 1), True),
             ("abdomen", "body", tuple(self.WAIST), tuple(self.ABD + np.array([0, self.ABD_R[1], 0])), (0, 0, 1), True)]
        for nm, sg, P in self.LEGS:
            par = "body"
            for k in range(5):
                B.append((f"{nm}_{k + 1}", par, tuple(P[k]), tuple(P[k + 1]), (0, 0, 1), True)); par = f"{nm}_{k + 1}"
        for sg, side in ((1, "l"), (-1, "r")):
            f0, f1 = self.FANG[side]
            B.append((f"fang_{side}", "body", tuple(f0), tuple(f1), (sg, 0, 0), True))
            p = self.PALP[side]
            B.append((f"palp_{side}_1", "body", tuple(p[0]), tuple(p[1]), (0, 0, 1), True))
            B.append((f"palp_{side}_2", f"palp_{side}_1", tuple(p[1]), tuple(p[3]), (0, 0, 1), True))
        return B

    def _shape(self):
        s, u = self.S, self.u
        s.add(ellipsoid(self.PRO, self.PRO_R), 0.03 * u, "body", 0.2 * u)
        s.add(ellipsoid(self.PRO + np.array([0, -0.12, 0.06]) * u, self.PRO_R * np.array([0.7, 0.5, 0.85])), 0.05 * u, "body", 0.15 * u)   # the raised head
        s.add(cone(self.WAIST - np.array([0, 0.04, 0]) * u, self.WAIST + np.array([0, 0.06, 0.02]) * u, 0.07 * u, 0.08 * u), 0.03 * u, "abdomen", 0.08 * u)  # pedicel
        s.add(ellipsoid(self.ABD, self.ABD_R), 0.05 * u, "abdomen", 0.3 * u)
        tip = self.ABD + np.array([0, self.ABD_R[1] * 0.92, -self.ABD_R[2] * 0.3])
        for sg in (1, -1):                                                                # spinnerets
            s.add(cone(tip, tip + np.array([sg * 0.03, 0.07, -0.03]) * u, 0.035 * u, 0.012 * u), 0.02 * u, "abdomen", 0.05 * u)
        for nm, sg, P in self.LEGS:
            rs = self._leg_radii()
            for k in range(5):
                a, b = P[k], P[k + 1]
                s.add(cone(a, b, rs[k], rs[k + 1]), 0.012 * u, f"{nm}_{k + 1}", rs[k])
                mid = (a + b) / 2
                if k in (1, 2, 3):                                                         # a swollen segment
                    ax = unit(b - a); R = K.frame(mid, ax)[:3, :3]
                    s.add(ellipsoid(mid, (rs[k] * 1.15, rs[k] * 1.15, np.linalg.norm(b - a) * 0.42), R), 0.02 * u, f"{nm}_{k + 1}", rs[k])
                if k < 4:
                    s.add(sphere(b, rs[k + 1] * 1.12), 0.008 * u, f"{nm}_{k + 2}", rs[k + 1])                       # joint
        # chelicerae, fangs, pedipalps
        self.FANG, self.PALP = {}, {}
        front = self.PRO + np.array([0, -self.PRO_R[1] * 0.95, -0.02 * u])
        for sg, side in ((1, "l"), (-1, "r")):
            c0 = front + np.array([sg * 0.06, 0.02, 0.0]) * u
            c1 = c0 + np.array([sg * 0.01, -0.06, -0.12]) * u * self.fangs
            s.add(cone(c0, c1, 0.055 * u * self.fangs, 0.04 * u * self.fangs), 0.02 * u, "body", 0.06 * u)
            f0 = c1; f1 = c1 + np.array([-sg * 0.04, 0.03, -0.09]) * u * self.fangs
            self.FANG[side] = (f0, f1)
            # low and beside the chelicerae, under the front legs' coxae: a palp inside a coxa is one skin with the leg,
            # which tears when the front legs rise to strike (palp surface within 1 cm of leg 1: 70% -> 6%)
            p0 = front + np.array([sg * 0.08, -0.03, -0.11]) * u
            p1 = p0 + np.array([sg * 0.02, -0.15, 0.0]) * u * self.palps
            p2 = p1 + np.array([sg * 0.01, -0.1, -0.05]) * u * self.palps
            p3 = p2 + np.array([0, -0.05, -0.1]) * u * self.palps
            self.PALP[side] = [p0, p1, p2, p3]
            r = 0.04 * u * self.palps
            s.add(cone(p0, p1, r, r * 0.9), 0.01 * u, f"palp_{side}_1", r)
            s.add(chain(np.array([p1, p2, p3]), [r * 0.9, r * 0.8, r * 0.6]), 0.01 * u, f"palp_{side}_2", r)

    # ------------------------------------------------------------ regions
    def leg_dist(self, P):
        d = np.full(len(P), 9.0, K.F)
        for nm, sg, Pl in self.LEGS:
            for k in range(1, 5):
                d = np.minimum(d, cone(Pl[k], Pl[k + 1], 0.0)(P))
        return d

    def hair_length(self, P):
        """Haired legs and abdomen; the prosoma's top plate, the fangs and the leg tips are bare."""
        return 1.0 - self.bare(P)

    def bare(self, P):
        u = self.u
        top = sstep(0.0, -0.03 * u, ellipsoid(self.PRO + np.array([0, 0.0, 0.02 * u]), self.PRO_R * np.array([0.92, 0.95, 1.0]))(P)) * \
            sstep(self.PRO[2] - 0.02 * u, self.PRO[2] + 0.05 * u, P[:, 2])
        f = np.zeros(len(P), K.F)
        for side in ("l", "r"):
            c0, c1 = self.FANG[side]
            f = np.maximum(f, sstep(0.08 * u, 0.04 * u, np.linalg.norm(P - A((c0 + c1) / 2), axis=1)))
        tips = np.zeros(len(P), K.F)
        for nm, sg, Pl in self.LEGS:
            tips = np.maximum(tips, sstep(0.12 * u, 0.05 * u, np.linalg.norm(P - A(Pl[5]), axis=1)))
        joints = np.zeros(len(P), K.F)
        for nm, sg, Pl in self.LEGS:
            for k in (2, 3, 4):
                joints = np.maximum(joints, sstep(0.05 * u, 0.025 * u, np.linalg.norm(P - A(Pl[k]), axis=1)))
        return np.clip(np.maximum.reduce([top, f, tips, joints * 0.8]), 0, 1)

    def flows(self):
        def along_legs(P):
            return sstep(0.2 * self.u, 0.05 * self.u, self.leg_dist(P))
        return [((0, 1.0, -0.4), None), ((1.0, 0.0, -0.25), along_legs)]

    def weights(self, V, sharp=0.12):
        w = self.S.weights(V.astype(K.F), sharp)
        for bn in w:
            side = "l" if ("_l" in bn) else "r" if ("_r" in bn) else None
            if side == "l":
                w[bn][V[:, 0] < -0.02 * self.u] = 0.0
            elif side == "r":
                w[bn][V[:, 0] > 0.02 * self.u] = 0.0
        tot = sum(w.values()) + 1e-12
        return {bn: v / tot for bn, v in w.items()}

    def box(self):
        P = np.concatenate([np.array(Pl) for _, _, Pl in self.LEGS] + [[self.ABD + self.ABD_R, self.ABD - self.ABD_R, self.PRO - self.PRO_R]])
        pad = 0.12 * self.u + self.hair * 3
        lo = P.min(0) - pad; hi = P.max(0) + pad; lo[2] = -0.02 * self.u
        return lo, hi

    # ------------------------------------------------------------ making it
    def build(self, arm, skin, eye, fang_mat, tone=None):
        import time
        t0 = time.time()
        field = K.Fur(self.S, self.hair, self.hair_cell, 2.8, self.flows(), self.hair_length, soft=2.0) if self.hair > 0 else self.S
        lo, hi = self.box()
        h = (0.012 if self.fast else 0.0045) * self.u
        V, Q = field.mesh(lo, hi, h, band=8)
        Nn = K.vertex_normals(V, Q)
        groove = (1 - field.clump(V.astype(K.F))) * self.hair_length(V.astype(K.F)) if field is not self.S else np.zeros(len(V))
        bare = self.bare(V.astype(K.F))
        tn = tone(V, Nn) if tone else np.full(len(V), 0.5)
        body = K.Part(f"{self.prefix}_Body").add((V, Q), skin, weights=self.weights(V),
                                                 attrs={"tone": np.clip(tn, 0, 1), "groove": groove, "bare": bare, "accent": np.zeros(len(V))}).object(arm)
        print("  body", len(V), "verts", round(time.time() - t0, 1), "s", flush=True)
        if field is not self.S:
            env = K.Fur(self.S, self.hair, self.hair_cell, 2.8, self.flows(), self.hair_length, soft=2.0, envelope=True)
            EV, EQ = env.mesh(lo, hi, h * 1.6, band=8)
            K.game_proxy(body, Part(f"{self.prefix}_Body_GameProxy").add((EV, EQ), skin, weights=self.weights(EV)).object(arm))
        u = self.u
        p = Part(f"{self.prefix}_Fangs")
        for sg, side in ((1, "l"), (-1, "r")):
            f0, f1 = self.FANG[side]
            path = K.smooth_path([f0, f0 + (f1 - f0) * 0.5 + np.array([sg * 0.01, -0.02, 0]) * u, f1], 10)
            p.add(K.tube(path, np.linspace(0.028, 0.002, 10) * u * self.fangs, 12), fang_mat, bone=f"fang_{side}")
        for nm, sg, Pl in self.LEGS:                                                    # claws at the leg tips
            d = unit(Pl[5] - Pl[4])
            p.add(K.tube(K.smooth_path([Pl[5] - d * 0.02 * u, Pl[5] + d * 0.035 * u + np.array([0, 0, -0.012]) * u], 5), np.linspace(0.016, 0.002, 5) * u, 8), fang_mat, bone=f"{nm}_5")
        p.object(arm, sharp=45)
        # eyes: two big in front, the rest in two rows above them
        p = Part(f"{self.prefix}_Eyes")
        if self.eyes <= 0:
            spots_ok = False
        else:
            spots_ok = True
        head = self.PRO + np.array([0, -0.12, 0.06]) * u
        hr = self.PRO_R * np.array([0.7, 0.5, 0.85])
        spots = [(0.05, -0.02, 0.045), (0.12, 0.02, 0.03), (0.08, 0.05, 0.03), (0.15, 0.06, 0.022)][: max(1, self.eyes // 2)]
        for sx, up, r in (spots if spots_ok else []):
            for sg in (1, -1):
                d = unit(np.array([sg * sx * 3.0, -1.0, up * 6.0 + 0.4]))
                c = self.S.trace(head + np.array([sg * sx, 0, up]) * u, d, 0.5 * u)
                rr = r * u * self.eye_size
                p.add(K.ball(c - d * rr * 0.35, rr, 18), eye, bone="body")
        if spots_ok:
            p.object(arm)
        rng = np.random.default_rng(5)
        if self.bristles > 0:                                                           # long spiky bristles on the legs
            p = Part(f"{self.prefix}_Bristles")
            for nm, sg, Pl in self.LEGS:
                for k in (1, 2, 3, 4):
                    a, b = Pl[k], Pl[k + 1]; ax = unit(b - a)
                    n = int(16 * self.bristles * np.linalg.norm(b - a) / u)
                    for _ in range(n):
                        t = rng.uniform(0.1, 0.95); base = a + (b - a) * t
                        side = unit(np.cross(ax, rng.normal(size=3)))
                        root = self.S.trace(base, side, 0.3 * u)
                        dirn = unit(side * 0.7 + ax * 0.75 + np.array([0, 0, 0.1]))
                        L = rng.uniform(0.05, 0.11) * u
                        p.add(K.tube(np.array([root - side * 0.005 * u, root + dirn * L]), np.array([0.0055, 0.0006]) * u, 4, caps=False), skin, bone=f"{nm}_{k + 1}",
                              attrs={"tone": np.full(8, 0.6), "groove": np.zeros(8), "bare": np.zeros(8), "accent": np.zeros(8)})
            p.object(arm)
        print("  fangs, eyes, bristles", round(time.time() - t0, 1), "s", flush=True)
