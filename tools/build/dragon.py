"""Dragons for creatures built in code: a four-legged scaled body (quadruped.Quad), a long neck and tail, a horned
reptile head, membrane wings, spikes along the spine. Chromatic and metallic dragons at every age, wyverns and
pseudodragons are settings of it.

    D = Dragon("Red", height=1.5, neck=1.4, wings=1.0, horns="swept", ...)     # see DEFAULTS (and quadruped's)
    arm = K.armature("Red_Rig", D.bones())
    D.build(arm, M)          # M: dict of materials: skin, membrane, horn, claw, teeth, eye

Real size in metres, Z up, facing -Y, the creature's left is +X. Skeleton: the standard quadruped one (neck_01..N,
tail_01..N) plus wing_l/r_01 (humerus), _02 (forearm), _03 (hand) and fingers wing_l/r_f1..f4; the anim stage
renames extras (tools/quadcanon.py) and beats the wing chain in `fly`; walk, bite, breath and death come from the
dragon mocap (tools/anim_quad.py).
"""
import math
import numpy as np
import kit as K
from kit import A, Shape, Part, sphere, ellipsoid, cone, chain, torus, sstep, unit
from quadruped import Quad, MIR

DRAGON = dict(
    neck_bones=5, neck_curve=0.35,          # S-curve of the neck: rises, then reaches forward
    snout=1.0, jaw=1.0, brow=1.0,
    horns="swept", horn_len=1.0, horn_r=1.0, horn_count=2, frill=0.0, cheek_spikes=1.0, chin_spikes=0.0,
    wings=1.0, wing_span=1.0, fingers=4, wing_fold=0.45, wing_arms=False,   # wing_arms: the forelegs are the wings (wyvern)
    spikes=1.0, spike_rows=1, tail_tip="spikes",                             # "spikes" | "spade" | "club" | "none"
    teeth=1.0, plates=1.0, scale_size=1.0,
)


class Dragon(Quad):
    def __init__(self, prefix, fast=False, **kw):
        dk = {k: kw.pop(k) for k in list(kw) if k in DRAGON}
        self.__dict__.update(DRAGON); self.__dict__.update(dk)
        kw.setdefault("fur", 0.0); kw.setdefault("head_style", "none"); kw.setdefault("legs", "digitigrade")
        kw.setdefault("tail_bones", 9); kw.setdefault("toes", 4)
        super().__init__(prefix, fast, **kw)
        self._dragon_neck(); self._dragon_head(); self._wings_points(); self._dragon_body()

    # ------------------------------------------------------------ skeleton points
    def _dragon_neck(self):
        u, n = self.u, self.neck_bones
        pts = [self.N0.copy()]
        L = self.neck / n
        for i in range(n):
            t = i / max(1, n - 1)
            ang = math.radians(self.neck_up + 25 * self.neck_curve - 70 * self.neck_curve * t)   # steep at the base, level at the head
            pts.append(pts[-1] + np.array([0, -math.cos(ang), math.sin(ang)]) * L)
        self.NECK = np.array(pts)
        self.N1 = self.NECK[len(self.NECK) // 2]; self.N2 = self.NECK[-1]

    def bones(self):
        B = [b for b in super().bones() if not b[0].startswith(("neck_", "head"))]
        par = "chest"
        for i in range(self.neck_bones):
            B.append((f"neck_{i + 1:02d}", par, tuple(self.NECK[i]), tuple(self.NECK[i + 1]), (0, 0, 1), True)); par = f"neck_{i + 1:02d}"
        B.append(("head", par, tuple(self.N2), tuple(self.hp(1.6, 0, 0.1)), tuple(self.HU), True))
        B.append(("jaw", "head", tuple(self.hp(0.55, 0, -0.25)), tuple(self.hp(2.2 * self.snout, 0, -0.42)), tuple(self.HU), True))
        if self.wings:
            for sg, side in ((1, "l"), (-1, "r")):
                m = MIR if sg < 0 else np.ones(3)
                W = self.WING
                # the canonical dragon wing chain (as the fly mocap has it): humerus, forearm, hand, then the leading
                # finger in two; the other fingers hang off the hand as extras
                mid = W["hand"] + (W["tips"][0] - W["hand"]) * 0.5
                par_ = "chest"
                for k, (a, b) in enumerate(((W["root"], W["elbow"]), (W["elbow"], W["wrist"]), (W["wrist"], W["hand"]),
                                            (W["hand"], mid), (mid, W["tips"][0]))):
                    nm = f"wing_{side}_{k + 1:02d}"
                    B.append((nm, par_, tuple(a * m), tuple(b * m), (0, 0, 1), True)); par_ = nm
                for j, tip in enumerate(W["tips"][1:], 2):
                    B.append((f"wing_{side}_f{j}", f"wing_{side}_03", tuple(W["hand"] * m), tuple(tip * m), (0, 0, 1), True))
        return B

    def _wings_points(self):
        if not self.wings:
            return
        u, s_ = self.u, self.wing_span * self.u
        f = self.wing_fold                                   # 0 spread flat .. 1 folded along the back
        root = np.array([0.1 * u, self.Ys + 0.12 * u, self.height - 0.02 * u])
        if self.wing_arms:
            root = self.F["sh"] + np.array([0, 0, 0.1 * u])
        elbow = root + np.array([0.5 * (1 - 0.4 * f), 0.22 + 0.15 * f, 0.38 + 0.25 * f]) * s_ * 0.5
        wrist = elbow + np.array([0.32 * (1 - 0.5 * f), 0.62, 0.02 + 0.12 * f]) * s_ * 0.5
        hand = wrist + np.array([0.06, 0.04, 0.1]) * s_ * 0.5
        tips = []
        nfg = self.fingers
        for j in range(nfg):
            t = j / max(1, nfg - 1)
            a = math.radians(-35 + 115 * t)                 # from the leading edge (out and a little forward) back toward the tail
            L = (1.35 - 0.4 * t) * s_ * 0.5 * (1.0 - 0.35 * f)
            d = np.array([math.cos(a) * (1 - 0.5 * f), math.sin(a) * 0.9 + 0.35, 0.15 * (1 - t) - 0.45 * t - 0.15 * f])
            tips.append(hand + unit(d) * L)
        self.WING = {"root": root, "elbow": elbow, "wrist": wrist, "hand": hand, "tips": tips,
                     "body": [root + np.array([-0.04, 0.05, -0.05]) * u, np.array([0.11 * u, self.Yh + 0.05 * u, self.height - 0.1 * u])]}

    # ------------------------------------------------------------ the shape
    def _neck_head(self):
        """Quad's neck and head are replaced: see _dragon_neck / _dragon_head."""
        self.EYES, self.MOUTH = [], []
        self.NOSE = self.N2

    def _dragon_head(self):
        s, u = self.S, self.u
        nr = self.neck_r * math.sqrt(self.bulk)
        n = self.neck_bones
        rad = np.linspace(0.12, 0.075, n + 1) * u * nr
        for i in range(n):
            s.add(cone(self.NECK[i], self.NECK[i + 1], rad[i], rad[i + 1]), 0.04 * u, f"neck_{i + 1:02d}", 0.1 * u)
        hp = self.hp; H = self.HS
        Rh = np.stack([np.array([1.0, 0, 0]), self.HF, self.HU], 1)

        def e(f, x, up, r, k=0.1, bone="head"):
            s.add(ellipsoid(hp(f, x, up), np.array(r) * H, Rh), k * H, bone, 0.5 * H)
        sn, jw = self.snout, self.jaw
        e(0.55, 0, 0.12, (0.5, 0.65, 0.46), 0.2)                                         # skull
        s.add(cone(hp(0.9, 0, 0.08), hp(2.55 * sn, 0, -0.02), 0.4 * H, 0.2 * H), 0.16 * H, "head", 0.5 * H)        # snout
        e(1.6 * sn, 0, 0.2, (0.28, 0.9 * sn, 0.12), 0.12)                                # flat top of the snout
        s.add(cone(hp(0.45, 0, -0.3), hp(2.4 * sn, 0, -0.34), 0.3 * H * jw, 0.15 * H * jw), 0.1 * H, "jaw", 0.5 * H)   # lower jaw
        for sg in (1, -1):
            e(0.55, sg * 0.38, -0.22, (0.22, 0.38, 0.26), 0.12, "jaw")                   # jaw muscles
            e(1.05, sg * 0.3, 0.38, (0.2, 0.42, 0.14 * self.brow), 0.08)                # brow ridges
            e(2.45 * sn, sg * 0.12, 0.08, (0.12, 0.14, 0.1), 0.06)                      # nostril bumps
            s.cut(sphere(hp(2.6 * sn, sg * 0.13, 0.1), 0.06 * H), 0.03 * H)
        self.NOSE = hp(2.6 * sn, 0, 0.05)
        self.MOUTH = []
        for sg in (1, -1):
            pts = [s.trace(hp(t, 0, -0.18 - 0.02 * t), np.array([sg * 1.0, 0, 0]), 0.5 * u) for t in np.linspace(0.6, 2.45 * sn, 14)]
            self.MOUTH.append(np.array(pts))
            s.cut(chain(np.array(pts), list(np.linspace(0.035, 0.02, 14) * H)), 0.01 * H)
        self.EYES = []
        for sg in (1, -1):
            look = unit(self.HF * 0.75 + np.array([sg * 0.65, 0, 0]) + self.HU * 0.1)
            er = 0.11 * H
            surf = s.trace(hp(1.0, sg * 0.1, 0.24), look, 1.0 * u)
            c = surf - look * er * 0.5
            s.cut(sphere(c, er * 1.1), 0.02 * H)
            s.add(torus(c + look * er * 0.3, look, er * 1.0, er * 0.22), 0.02 * H, "head", 0.5 * H)
            self.EYES.append((c, look, er))

    def _dragon_body(self):
        s, u = self.S, self.u
        # a heavier chest and shoulders for the wings, a thick tail root
        s.add(ellipsoid((0, self.Ys + 0.05 * u, self.height - 0.12 * u), (0.15 * u * math.sqrt(self.bulk), 0.22 * u, 0.12 * u)), 0.06 * u, "chest", 0.15 * u)
        T = self.TAIL
        rr = np.geomspace(0.11, 0.02, len(T)) * u * self.tail_r
        for i in range(len(T) - 1):
            s.add(cone(T[i], T[i + 1], rr[i], rr[i + 1]), 0.04 * u, f"tail_{i + 1:02d}", 0.06 * u)
        if self.wings:
            W = self.WING
            for sg, side in ((1, "l"), (-1, "r")):
                m = MIR if sg < 0 else np.ones(3)
                r0 = 0.055 * u * self.wings
                s.add(cone(W["root"] * m, W["elbow"] * m, r0, r0 * 0.7), 0.03 * u, f"wing_{side}_01", r0)
                s.add(cone(W["elbow"] * m, W["wrist"] * m, r0 * 0.7, r0 * 0.5), 0.02 * u, f"wing_{side}_02", r0)
                s.add(cone(W["wrist"] * m, W["hand"] * m, r0 * 0.5, r0 * 0.45), 0.015 * u, f"wing_{side}_03", r0)
                s.add(sphere(W["root"] * m - np.array([sg * 0.03, 0, 0.03]) * u, 0.09 * u), 0.08 * u, "chest", 0.1 * u)   # wing shoulder

    # ------------------------------------------------------------ regions
    def fur_length(self, P):
        return np.zeros(len(P), K.F)

    def flows(self):
        return [((0, 1.0, -0.2), None)]

    def box(self, pad=None):
        lo, hi = super().box(pad)
        P = [self.NECK.min(0), self.NECK.max(0), self.hp(2.8 * self.snout, 0, 0), self.hp(0, 0, 1.5)]
        if self.wings:
            P += [self.WING["elbow"], self.WING["wrist"], self.WING["hand"]]
        P = np.array(P)
        lo = np.minimum(lo, P.min(0) - 0.1 * self.u); hi = np.maximum(hi, P.max(0) + 0.1 * self.u)
        lo[0] = -max(-lo[0], hi[0]); hi[0] = -lo[0]; lo[2] = -0.01
        return lo, hi

    # ------------------------------------------------------------ making it
    def build(self, arm, M, tone=None):
        import time
        t0 = time.time()
        u = self.u
        lo, hi = self.box()
        h = (0.009 if self.fast else 0.0038) * u
        V, Q = self.S.mesh(lo, hi, h, band=8)
        Nn = K.vertex_normals(V, Q)
        belly = sstep(-0.15, -0.6, Nn[:, 2]) * sstep(self.height * 0.75, self.height * 0.45, V[:, 2])
        tn = tone(V, Nn) if tone else 0.5 + 0.45 * sstep(0.2, 0.9, Nn[:, 2]) - 0.5 * belly
        mouth = self._near_mouth(V.astype(K.F))
        attrs = {"tone": np.clip(tn, 0, 1), "belly": belly, "bare": np.clip(mouth, 0, 1)}
        Part(f"{self.prefix}_Body").add((V, Q), M["skin"], weights=self.weights(V), attrs=attrs).object(arm)
        print("  body", len(V), "verts", round(time.time() - t0, 1), "s", flush=True)
        self._eyes(arm, M["eye"])
        self._horns(arm, M["horn"])
        self._spikes(arm, M["horn"])
        self._teeth(arm, M["teeth"])
        self._claws(arm, M["claw"])
        if self.wings:
            self._membranes(arm, M["membrane"])
        print("  horns, spikes, teeth, claws, wings", round(time.time() - t0, 1), "s", flush=True)

    def _eyes(self, arm, eye):
        p = Part(f"{self.prefix}_Eyes")
        for c, look, er in self.EYES:
            t = np.linspace(0, np.pi, 18)[1:-1]
            EV, EF = K.lathe(np.stack([np.sin(t) * er, np.cos(t) * er], 1)[::-1], 22)
            EV[-2] = (0, 0, -er); EV[-1] = (0, 0, er)
            ang = np.arccos(np.clip(EV[:, 2] / er, -1, 1))
            p.add((K.xf(EV, K.frame(c, look, (0, 0, 1))), EF), eye, bone="head", attrs={"eye": ang})
        p.object(arm)

    def _horn(self, p, mat, base, pts, r0, bone, n=24, ring=10):
        path = K.smooth_path([base] + pts, n)
        rr = r0 * np.linspace(1.0, 0.04, n) ** 0.8
        V, Fs = K.tube(path, rr, ring)
        along = np.concatenate([np.repeat(np.linspace(0, 1, n), ring), [0.0, 1.0]])
        p.add((V, Fs), mat, bone=bone, attrs={"along": along})

    def _horns(self, arm, mat):
        if self.horns == "none":
            return
        hp, H = self.hp, self.HS
        p = Part(f"{self.prefix}_Horns")
        L = self.horn_len; r = 0.2 * H * self.horn_r * min(1.0, 0.45 + 0.55 * L)
        for sg in (1, -1):
            for k in range(self.horn_count // 2 if self.horn_count > 1 else 1):
                off = 0.12 * k
                base = self.S.trace(hp(0.45 - off, sg * (0.22 + off), 0.2), unit(self.HU + np.array([sg * 0.5, 0, 0]) - self.HF * 0.3), 1.0 * self.u)
                if self.horns == "swept":
                    pts = [hp(-0.25 - off, sg * (0.42 + off), 0.5), hp(-1.2 * L - off, sg * (0.52 + off), 0.55 * L), hp(-2.3 * L - off, sg * (0.58 + off), 0.25 * L)]
                elif self.horns == "curled":
                    pts = [hp(0.0, sg * 0.6, 0.6), hp(-0.6 * L, sg * 0.95, 0.1), hp(-0.2 * L, sg * 1.05, -0.45 * L), hp(0.35 * L, sg * 0.95, -0.35 * L)]
                elif self.horns == "straight":
                    pts = [hp(-0.3, sg * 0.35, 0.8 * L), hp(-1.0 * L, sg * 0.42, 1.6 * L)]
                elif self.horns == "forward":
                    pts = [hp(0.6, sg * 0.4, 0.8), hp(1.0 * L, sg * 0.45, 1.3 * L), hp(1.4 * L, sg * 0.4, 1.4 * L)]
                else:                                                      # "crown": many short horns round the skull
                    pts = [hp(0.1, sg * 0.5, 0.6), hp(-0.4 * L, sg * 0.65, 0.95 * L)]
                self._horn(p, mat, base - self.HU * 0.05 * H, pts, r * (1 - 0.3 * k), "head")
            if self.cheek_spikes:
                for j in range(3):
                    base = self.S.trace(hp(0.4 - 0.12 * j, sg * 0.3, -0.3 - 0.1 * j), np.array([sg * 1.0, 0.3, -0.1]), 1.0 * self.u)
                    d = unit(np.array([sg * 0.6, 0.8, -0.1 - 0.15 * j]))
                    self._horn(p, mat, base - d * 0.03 * H, [base + d * (0.45 - 0.1 * j) * H * self.cheek_spikes], 0.07 * H, "jaw" if j else "head", 8, 8)
            if self.frill:
                for j in range(5):
                    a = math.radians(-30 + 25 * j)
                    base = hp(0.15, sg * (0.42 + 0.05 * j), 0.3 - 0.18 * j)
                    tip = base + (np.array([sg * math.cos(a) * 0.6, 0.55, math.sin(a) * 0.5])) * H * self.frill
                    self._horn(p, mat, base, [tip], 0.06 * H, "head", 8, 8)
        if self.chin_spikes:
            for j in range(3):
                base = self.S.trace(hp(1.6 - 0.35 * j, (j - 1) * 0.12, -0.3), np.array([0, 0, -1.0]), 1.0 * self.u)
                self._horn(p, mat, base, [base + (-self.HU * 0.35 + self.HF * 0.1) * H * self.chin_spikes], 0.05 * H, "jaw", 8, 8)
        p.object(arm, sharp=50)

    def _spikes(self, arm, mat):
        if not self.spikes:
            return
        u = self.u
        p = Part(f"{self.prefix}_Spikes")
        line = [(self.N2 + self.HU * 0.5 * self.HS, "head")]
        for i in range(len(self.NECK) - 1, 0, -1):
            line.append((self.NECK[i], f"neck_{i:02d}"))
        mid = (self.Ys + self.Yh) / 2
        line += [(np.array([0, self.Ys + 0.05 * u, self.spine_z]), "chest"), (np.array([0, mid - 0.1 * u, self.spine_z]), "spine_02"),
                 (np.array([0, mid + 0.15 * u, self.spine_z]), "spine_01"), (np.array([0, self.Yh + 0.05 * u, self.spine_z]), "pelvis")]
        for i in range(1, len(self.TAIL)):
            line.append((self.TAIL[i], f"tail_{i:02d}"))
        pts = np.array([q for q, _ in line]); bones = [b for _, b in line]
        dense = K.smooth_path(pts, 46)
        for k, q in enumerate(dense[1:-1], 1):
            t = k / len(dense)
            bone = bones[min(len(bones) - 1, int(round(t * (len(bones) - 1))))]
            top = self.S.trace(q, np.array([0, 0, 1.0]), 0.6 * u)
            back = unit(dense[min(k + 1, len(dense) - 1)] - dense[k - 1])
            size = (0.05 + 0.09 * math.sin(math.pi * min(1.0, t * 1.4)) ** 0.7) * u * self.spikes * (0.7 if k % 2 else 1.0)
            tip = top + unit(np.array([0, 0, 1.0]) * 0.8 + back * 0.6) * size
            self._horn(p, mat, top - np.array([0, 0, 0.02 * u]), [tip], size * 0.32, bone, 6, 8)
        T = self.TAIL
        if self.tail_tip == "spikes":
            for sg in (1, -1):
                for j in (1, 2):
                    q = T[-1 - j]; d = unit(np.array([sg * 0.9, 0.4, 0.35]))
                    self._horn(p, mat, q, [q + d * 0.14 * u * self.spikes], 0.035 * u * self.spikes, f"tail_{len(T) - 1 - j:02d}", 6, 8)
        elif self.tail_tip == "spade":
            q = T[-1]; d = unit(T[-1] - T[-2])
            G = np.array([[q + d * 0.0 + np.array([x, 0, 0]) * (1 - abs(v)) * 0.2 * u + d * v * 0.25 * u for v in np.linspace(-0.2, 1, 8)] for x in np.linspace(-1, 1, 9)])
            p.add(K.sheet(G, 0.012 * u), mat, bone=f"tail_{len(T) - 1:02d}", attrs={"along": np.full(9 * 8 * 2, 0.5)})
        p.object(arm, sharp=50)

    def _teeth(self, arm, mat):
        if not self.teeth or not self.MOUTH:
            return
        H = self.HS
        p = Part(f"{self.prefix}_Teeth")
        for M in self.MOUTH:
            for i, q in enumerate(M[1:-1], 1):
                for up, bone in ((1.0, "head"), (-1.0, "jaw")):
                    big = 1.6 if i in (len(M) - 3, len(M) - 4) else 1.0
                    base = q + self.HU * up * 0.02 * H - (q - self.hp(1.5, 0, -0.2)) * 0.03
                    tip = base - self.HU * up * 0.16 * H * big * self.teeth
                    p.add(K.tube(np.array([base, tip]), np.array([0.035, 0.004]) * H * big * self.teeth, 6), mat, bone=bone)
        p.object(arm)

    def _claws(self, arm, mat):
        p = Part(f"{self.prefix}_Claws")
        for leg, tp, d in getattr(self, "toe_tips", []):
            a = tp + d * 0.008 * self.u + np.array([0, 0, 0.003]) * self.u
            b = a + d * 0.06 * self.u * self.paws + np.array([0, 0, -0.022]) * self.u
            self._horn(p, mat, a, [(a + b) / 2 + np.array([0, 0, 0.008]) * self.u, b], 0.012 * self.u * self.paws, f"{leg}_foot", 8, 8)
        if self.wings:
            for sg, side in ((1, "l"), (-1, "r")):
                m = MIR if sg < 0 else np.ones(3)
                q = self.WING["hand"] * m
                self._horn(p, mat, q, [q + np.array([sg * 0.02, -0.05, 0.1]) * self.u * self.wings], 0.018 * self.u, f"wing_{side}_03", 8, 8)
        p.object(arm, sharp=50)

    def _membranes(self, arm, mat):
        """Panels between the body and the arm, and between neighbouring fingers; the trailing edge scallops in.
        Weights blend from bone to bone across each panel, so the membrane stretches with the wing."""
        u = self.u
        p = Part(f"{self.prefix}_Wings")
        W = self.WING
        nu, nv = 18, 14
        for sg, side in ((1, "l"), (-1, "r")):
            m = MIR if sg < 0 else np.ones(3)
            arm_line = [W["root"] * m, W["elbow"] * m, W["wrist"] * m, W["hand"] * m]
            ribs = [(np.array([W["hand"] * m, t * m]), f"wing_{side}_f{j + 1}" if j else "lead") for j, t in enumerate(W["tips"])]
            body = (np.array(W["body"]) * m)
            # finger panels
            for j in range(len(ribs) - 1):
                (ra, ba), (rb, bb) = ribs[j], ribs[j + 1]
                G = np.zeros((nu, nv, 3)); wa = np.zeros((nu, nv))
                for i, s_ in enumerate(np.linspace(0, 1, nu)):
                    a = ra[0] + (ra[1] - ra[0]) * s_; b = rb[0] + (rb[1] - rb[0]) * s_
                    for k, v in enumerate(np.linspace(0, 1, nv)):
                        q = a + (b - a) * v
                        scallop = math.sin(math.pi * v) * s_ ** 2 * 0.34
                        G[i, k] = q - (q - W["hand"] * m) * scallop
                        wa[i, k] = 1 - v
                wts = {bb: 1 - wa}
                if ba == "lead":                                    # the leading finger is two bones
                    sl = sstep(0.35, 0.65, np.linspace(0, 1, nu))[:, None]
                    wts[f"wing_{side}_04"] = wa * (1 - sl); wts[f"wing_{side}_05"] = wa * sl
                else:
                    wts[ba] = wa
                self._panel(p, mat, G, wts)
            # the inner panel: the last finger and the forearm back to the body side
            last, bl = ribs[-1]
            G = np.zeros((nu, nv, 3)); wb = np.zeros((nu, nv)); warm = np.zeros((nu, nv))
            inner = K.resample(np.array([last[1], W["hand"] * m, W["wrist"] * m, W["elbow"] * m, W["root"] * m]), nu, closed=False)
            back = K.resample(np.array([last[1] + (body[1] - last[1]) * 0.3, body[1] + np.array([0, 0.25 * u, -0.05 * u]), body[1], (body[0] + body[1]) / 2, body[0]]), nu, closed=False)
            for i in range(nu):
                for k, v in enumerate(np.linspace(0, 1, nv)):
                    q = inner[i] + (back[i] - inner[i]) * v
                    G[i, k] = q + np.array([0, 0, -0.08 * u]) * math.sin(math.pi * v) * (0.3 + 0.7 * (1 - abs(2 * i / (nu - 1) - 1)))
                    warm[i, k] = (1 - v)
            arm_bones = [bl if i < nu * 0.2 else f"wing_{side}_03" if i < nu * 0.35 else f"wing_{side}_02" if i < nu * 0.65 else f"wing_{side}_01" for i in range(nu)]
            wts = {}
            for i in range(nu):
                wts.setdefault(arm_bones[i], np.zeros((nu, nv)))[i] = warm[i]
            trunk = np.zeros((nu, nv))
            for i in range(nu):
                trunk[i] = 1 - warm[i]
            ys = back[:, 1]
            mid = (self.Ys + self.Yh) / 2
            wts["chest"] = trunk * (ys < self.Ys + 0.25 * u)[:, None]
            wts["spine_02"] = trunk * ((ys >= self.Ys + 0.25 * u) & (ys < mid + 0.1 * u))[:, None]
            wts["pelvis"] = trunk * (ys >= mid + 0.1 * u)[:, None]
            self._panel(p, mat, G, wts)
        p.object(arm)

    def _panel(self, p, mat, G, wts):
        V, Fs = K.sheet(G, 0.006 * self.u)
        n = G.shape[0] * G.shape[1]
        w = {b: np.concatenate([a.ravel(), a.ravel()]) for b, a in wts.items()}
        tot = sum(w.values()) + 1e-9
        w = {b: v / tot for b, v in w.items()}
        vv = np.concatenate([np.repeat(np.linspace(0, 1, G.shape[0]), G.shape[1])] * 2)
        p.add((V, Fs), mat, weights=w, attrs={"span": vv})


def scale_mat(name, base, dark, pale, accent=None, size=1.0, metal=0.15, rough=0.38, scale=1.0, sheen_col=None):
    """Dragon hide: small domed scales (voronoi), larger on the back; `tone` 0 pale .. 0.5 base .. 1 dark, `belly` 0..1
    (transverse belly plates, pale), `bare` (the mouth line: dark). Metallic dragons pass metal ~0.7."""
    m, nt, b = K._new(name); N = K.Nodes(nt)
    P = N.rest()
    mp = N.node("ShaderNodeMapping"); mp.inputs["Scale"].default_value = (1.0, 1.0, 1.0); N.link(P, mp.inputs[0])
    dens = 38.0 / (size * scale)                      # scales per metre: ~2.5 cm on a wyrmling, ~16 cm on an ancient
    vo = N.voronoi(mp.outputs[0], dens, "DISTANCE_TO_EDGE"); cell = N.voronoi(mp.outputs[0], dens, "F1")
    dist = vo.outputs["Distance"]
    col = N.ramp(N.attr("tone"), [(0.0, pale), (0.5, base), (1.0, dark)])
    shade = N.ramp(K._o(cell, "Color"), [(0.2, (0, 0, 0)), (0.9, (1, 1, 1))])
    col = N.mix(N.math("MULTIPLY", shade, 0.35), col, N.mix(1.0, col, (1.4, 1.4, 1.4), "MULTIPLY"))
    if accent:
        col = N.mix(N.attr("accent"), col, accent)
    plates_raw = N.math("SINE", N.math("MULTIPLY", _y(N, P), 52.0 / scale))
    plate_edge = N.ramp(plates_raw, [(0.85, (1, 1, 1)), (0.95, (0, 0, 0))])
    belly = N.attr("belly")
    col = N.mix(belly, col, N.mix(plate_edge, (pale[0] * 0.55, pale[1] * 0.55, pale[2] * 0.55), pale))
    edge = N.ramp(dist, [(0.0, (0, 0, 0)), (0.12, (1, 1, 1))])
    col = N.mix(N.math("MULTIPLY", N.math("SUBTRACT", 1.0, edge), N.math("SUBTRACT", 1.0, belly)), col, N.mix(1.0, col, (0.35, 0.33, 0.32), "MULTIPLY"))
    col = N.mix(N.attr("bare"), col, (0.05, 0.02, 0.02))
    col = N.grime(col, 0.35, dirt=tuple(c * 0.25 for c in base))
    N.link(col, b.inputs["Base Color"])
    K._set(b, metal=metal, rough=rough)
    N.link(N.bump(N.math("ADD", N.math("MULTIPLY", N.ramp(dist, [(0.0, (0, 0, 0)), (0.3, (1, 1, 1))]), N.math("SUBTRACT", 1.0, belly)),
                         N.math("MULTIPLY", plate_edge, belly)), 0.5, 0.004 * scale), b.inputs["Normal"])
    b.inputs["Coat Weight"].default_value = 0.25
    return m


def _y(N, P):
    sep = N.node("ShaderNodeSeparateXYZ"); N.link(P, sep.inputs[0])
    return sep.outputs["Y"]


def membrane_mat(name, color, veins, scale=1.0):
    m, nt, b = K._new(name); N = K.Nodes(nt)
    P = N.rest()
    vo = N.voronoi(P, 9.0 / scale, "DISTANCE_TO_EDGE")
    vein = N.ramp(vo.outputs["Distance"], [(0.0, (1, 1, 1)), (0.04, (0, 0, 0))])
    col = N.mix(vein, color, veins)
    col = N.mix(N.math("MULTIPLY", N.ramp(N.noise(P, 4.0 / scale, 3.0, 0.6), [(0.3, (0, 0, 0)), (0.8, (1, 1, 1))]), 0.4), col, tuple(c * 0.6 for c in color))
    N.link(col, b.inputs["Base Color"])
    K._set(b, rough=0.55, sss=0.25)
    b.inputs["Subsurface Radius"].default_value = (0.4 * scale, 0.1 * scale, 0.05 * scale)
    N.link(N.bump(vein, 0.4, 0.003 * scale), b.inputs["Normal"])
    return m


def horn_mat(name, root, tip, rough=0.35):
    m, nt, b = K._new(name); N = K.Nodes(nt)
    col = N.ramp(N.attr("along"), [(0.0, root), (1.0, tip)])
    P = N.rest()
    mp = N.node("ShaderNodeMapping"); mp.inputs["Scale"].default_value = (30, 30, 30); N.link(P, mp.inputs[0])
    streak = N.noise(mp.outputs[0], 1.0, 4.0, 0.6)
    col = N.mix(N.math("MULTIPLY", N.ramp(streak, [(0.3, (0, 0, 0)), (0.7, (1, 1, 1))]), 0.4), col, N.mix(1.0, col, (0.6, 0.6, 0.6), "MULTIPLY"))
    N.link(N.edges(col, 0.4, 1.4), b.inputs["Base Color"])
    K._set(b, rough=rough, coat=0.3)
    N.link(N.bump(streak, 0.3, 0.002), b.inputs["Normal"])
    return m
