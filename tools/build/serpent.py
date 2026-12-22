"""Legless long bodies for creatures built in code: snakes, worms (and the tails of nagas later).

    S = Serpent("Con", length=4.0, girth=0.11, head="constrictor", ...)     # see DEFAULTS
    arm = K.armature("Con_Rig", S.bones())
    S.build(arm, skin, eye, teeth, tone=..., belly=...)

Real size in metres, Z up, the head toward -Y, lying in a loose S on the floor with the head and neck raised. The
skeleton is the forge's serpentine canon: spine_00 (tail tip) .. spine_NN (neck), then head (and jaw); the anim stage
reads that chain (tools/blender_clips.py find_body) and slithers it.
"""
import math
import numpy as np
import kit as K
from kit import A, Shape, Part, sphere, ellipsoid, cone, chain, torus, sstep, unit

DEFAULTS = dict(
    length=3.0,          # nose to tail tip along the body (m)
    girth=0.08,          # the thickest radius (m)
    segments=16, waves=1.25, sway=0.16,          # S-curve: number of half-waves and their amplitude (x length)
    rise=0.12, neck_up=35.0,                  # how much of the length is raised at the front, and its angle
    head="viper",        # viper (broad triangular) | constrictor (narrow, long) | worm (round lamprey mouth)
    head_size=1.0, eye_size=1.0, tail_taper=0.35, neck=0.75,
)


class Serpent:
    def __init__(self, prefix, fast=False, **kw):
        bad = set(kw) - set(DEFAULTS)
        assert not bad, f"unknown serpent settings {bad}"
        self.__dict__.update(DEFAULTS); self.__dict__.update(kw)
        self.prefix, self.fast = prefix, fast
        self.S = Shape()
        self._path(); self._body(); self._head()

    # ------------------------------------------------------------ the curve
    def radius(self, t):
        """Body radius at t (0 tail tip .. 1 neck end)."""
        t = np.asarray(t, float)
        tail = sstep(0.0, self.tail_taper, t)
        neck = 1.0 - (1.0 - self.neck) * sstep(0.82, 1.0, t)
        return self.girth * (0.08 + 0.92 * tail ** 0.8) * neck

    def _path(self):
        L, n = self.length, 600
        t = np.linspace(0.0, 1.0, n)
        rise0 = 1.0 - self.rise
        # plan view: an S along -Y, flattened near the head so the raised neck points forward
        amp = self.sway * L * (1.0 - 0.7 * sstep(rise0 - 0.1, 1.0, t))
        x = amp * np.sin(np.pi * self.waves * t * 2.0 * 0.5 * 2.0 + 0.3)
        y = -t * L * 0.8
        z = np.zeros(n)
        pts = np.stack([x, y, z], 1)
        # rescale to arc length L, then raise the front
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1); s = np.concatenate([[0], np.cumsum(seg)])
        pts = pts * (L / s[-1])
        up = sstep(rise0, 1.0, t)
        ang = math.radians(self.neck_up)
        dz = np.cumsum(np.concatenate([[0], np.linalg.norm(np.diff(pts, axis=0), axis=1)])) 
        z = np.zeros(n)
        for i in range(1, n):
            z[i] = z[i - 1] + np.linalg.norm(pts[i] - pts[i - 1]) * math.sin(ang) * up[i]
        pts[:, 2] = z
        r = self.radius(t)
        pts[:, 2] += r                                            # resting on the floor
        pts[:, 1] -= pts[:, 1].min() * 0 + pts[0, 1]              # tail at y ~ 0
        pts[:, 1] -= (pts[:, 1].max() + pts[:, 1].min()) / 2      # centred
        self.T, self.P, self.R = t, pts, r
        # bone joints at equal arc length
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1); s = np.concatenate([[0], np.cumsum(seg)])
        js = np.linspace(0, s[-1], self.segments + 1)
        self.J = np.array([pts[np.searchsorted(s, v, side="left").clip(0, n - 1)] for v in js])
        self.HF = unit(self.J[-1] - self.J[-2])                   # head forward
        self.HF = unit(self.HF * np.array([1, 1, 0.35]))          # the head itself more level than the neck
        side = unit(np.cross(self.HF, (0, 0, 1.0)))
        self.HU = unit(np.cross(side, self.HF))
        self.HS = self.girth * 1.25 * self.head_size              # head unit

    def hp(self, f, x, up):
        """A point in the head frame from the back of the skull: f forward, x left, up; in head units."""
        side = unit(np.cross(self.HU, self.HF))
        return self.J[-1] + (self.HF * f + side * x + self.HU * up) * self.HS

    def bones(self):
        B = []
        for i in range(self.segments):
            B.append((f"spine_{i:02d}", f"spine_{i - 1:02d}" if i else None, tuple(self.J[i]), tuple(self.J[i + 1]), (0, 0, 1), True))
        B.append(("head", f"spine_{self.segments - 1:02d}", tuple(self.J[-1]), tuple(self.hp(1.6, 0, 0)), tuple(self.HU), True))
        B.append(("jaw", "head", tuple(self.hp(0.3, 0, -0.3)), tuple(self.hp(1.7, 0, -0.45)), tuple(self.HU), True))
        return B

    def bone_at(self, t):
        return f"spine_{min(self.segments - 1, int(t * self.segments)):02d}"

    def _body(self):
        s = self.S
        idx = np.linspace(0, len(self.P) - 1, int(self.length / max(self.girth * 0.5, 1e-3)) + 24).astype(int)
        for a, b in zip(idx[:-1], idx[1:]):
            tm = (self.T[a] + self.T[b]) / 2
            s.add(cone(self.P[a], self.P[b], self.R[a], self.R[b]), self.girth * 0.3, self.bone_at(tm), self.girth * 0.8)

    def _head(self):
        s, hp, H = self.S, self.hp, self.HS
        side = unit(np.cross(self.HU, self.HF))
        Rh = np.stack([side, self.HF, self.HU], 1)

        def e(f, x, up, r, k=0.15, bone="head"):
            s.add(ellipsoid(hp(f, x, up), np.array(r) * H, Rh), k * H, bone, 0.6 * H)
        self.EYES, self.MOUTH = [], []
        if self.head == "worm":                                  # a blunt round head with a huge ringed mouth
            e(0.6, 0, 0, (1.15, 0.9, 1.15), 0.3)
            mc = hp(1.35, 0, 0)
            s.cut(sphere(mc + self.HF * 0.2 * H, 0.85 * H), 0.1 * H)
            self.MOUTH_C = mc
            return
        wide = 1.0 if self.head == "viper" else 0.62
        e(0.55, 0, 0.05, (0.62 * wide + 0.1, 0.75, 0.42), 0.25)                     # skull
        e(1.2, 0, 0.02, (0.45 * wide + 0.08, 0.7, 0.32), 0.2)                       # snout
        e(0.75, 0, -0.28, (0.55 * wide + 0.1, 0.9, 0.2), 0.15, "jaw")              # lower jaw
        for sg in (1, -1):
            if self.head == "viper":
                e(0.35, sg * 0.55, -0.05, (0.35, 0.45, 0.32), 0.2)                  # venom glands: the triangle
            e(0.95, sg * 0.32 * wide, 0.28, (0.16, 0.35, 0.1), 0.1)                 # brow scales
        for sg in (1, -1):
            pts = [s.trace(hp(f, 0, -0.15), side * sg, 2 * H) for f in np.linspace(0.2, 1.75, 12)]
            self.MOUTH.append(np.array(pts))
            s.cut(chain(np.array(pts), [0.03 * H] * 12), 0.01 * H)
        for sg in (1, -1):
            look = unit(self.HF * 0.55 + side * sg * 0.85 + self.HU * 0.2)
            er = 0.17 * H * self.eye_size
            c = s.trace(hp(1.0, sg * 0.15, 0.15), look, 2 * H) - look * er * 0.45
            s.cut(sphere(c, er * 1.08), 0.015 * H)
            self.EYES.append((c, look, er))
        self.NOSE = hp(1.85, 0, 0.05)
        for sg in (1, -1):
            s.cut(sphere(hp(1.8, sg * 0.18, 0.12), 0.05 * H), 0.02 * H)

    # ------------------------------------------------------------ making it
    def weights(self, V):
        return self.S.weights(V.astype(K.F), 0.12)

    def box(self):
        P = np.concatenate([self.P, [self.hp(2.2, 0, 0), self.hp(0, 1.3, 1.3), self.hp(0, -1.3, -1.3)]])
        pad = self.girth * 1.6
        lo = P.min(0) - pad; hi = P.max(0) + pad; lo[2] = -0.01
        return lo, hi

    def build(self, arm, skin, eye, teeth, tone=None, tongue=None):
        import time
        t0 = time.time()
        lo, hi = self.box()
        h = self.girth * (0.09 if self.fast else 0.035)
        V, Q = self.S.mesh(lo, hi, h, band=8)
        Nn = K.vertex_normals(V, Q)
        # t along the body for each vertex: nearest path point
        ii = np.empty(len(V), int)
        Pp = self.P.astype(np.float32)
        for k in range(0, len(V), 20000):                              # nearest path point, in chunks
            d = ((V[k:k + 20000, None, :].astype(np.float32) - Pp[None]) ** 2).sum(-1)
            ii[k:k + 20000] = d.argmin(1)
        tv = self.T[ii]
        rel = V - self.P[ii]
        tang = np.gradient(self.P, axis=0)[ii]; tang /= np.linalg.norm(tang, axis=1)[:, None] + 1e-9
        lat = np.cross(tang, np.array([0, 0, 1.0]))
        lat /= np.linalg.norm(lat, axis=1)[:, None] + 1e-9
        across = (rel * lat).sum(1) / (self.R[ii] + 1e-6)              # -1 .. 1 round the body
        updown = rel[:, 2] / (self.R[ii] + 1e-6)
        belly = sstep(-0.2, -0.6, updown) * (tv < 0.995)
        tn = tone(V, Nn, tv, across, updown) if tone else np.full(len(V), 0.5)
        mouth = np.zeros(len(V))
        for M in self.MOUTH:
            d = np.min([np.linalg.norm(V - A(p), axis=1) for p in M], axis=0)
            mouth = np.maximum(mouth, sstep(0.08 * self.HS, 0.03 * self.HS, d))
        Part(f"{self.prefix}_Body").add((V, Q), skin, weights=self.weights(V),
                                        attrs={"tone": np.clip(tn, 0, 1), "belly": belly, "bare": mouth}).object(arm)
        print("  body", len(V), "verts", round(time.time() - t0, 1), "s", flush=True)
        p = Part(f"{self.prefix}_Eyes")
        for c, look, er in self.EYES:
            tt = np.linspace(0, np.pi, 18)[1:-1]
            EV, EF = K.lathe(np.stack([np.sin(tt) * er, np.cos(tt) * er], 1)[::-1], 22)
            EV[-2] = (0, 0, -er); EV[-1] = (0, 0, er)
            ang = np.arccos(np.clip(EV[:, 2] / er, -1, 1))
            p.add((K.xf(EV, K.frame(c, look, (0, 0, 1))), EF), eye, bone="head", attrs={"eye": ang})
        if self.EYES:
            p.object(arm)
        H = self.HS
        p = Part(f"{self.prefix}_Teeth")
        if self.head == "worm":                                    # rings of teeth inside the mouth
            side = unit(np.cross(self.HU, self.HF))
            gullet = K.flat(f"{self.prefix}_Throat", (0.02, 0.003, 0.008), 0.7)       # the dark, wet throat
            GV, GF = K.ball(np.zeros(3), 0.7 * H, 18, squash=(1.0, 1.0, 0.4))                # a disc across the mouth axis
            GV = np.asarray(GV) @ np.stack([side, self.HU, self.HF]) + (self.MOUTH_C - self.HF * 0.45 * H)   # local z -> mouth axis
            p.add((GV, GF), gullet, bone="head")
            for k, rr in enumerate((0.78, 0.62, 0.46, 0.32)):      # rings receding down the throat, hooked inward and back
                nn = int(14 - 2.5 * k)
                for j in range(nn):
                    a = 2 * np.pi * (j + 0.5 * (k % 2)) / nn
                    rad = side * math.cos(a) + self.HU * math.sin(a)
                    rim = self.MOUTH_C + self.HF * (0.2 - 0.28 * k) * H + rad * rr * H
                    mid = rim - rad * 0.16 * H - self.HF * 0.02 * H
                    tip = rim - rad * 0.26 * H - self.HF * 0.2 * H
                    p.add(K.tube(K.smooth_path([rim, mid, tip], 8), np.linspace(0.085 - 0.012 * k, 0.003, 8) * H, 8), teeth, bone="head")
        else:
            for M, sg in zip(self.MOUTH, (1, -1)):
                if self.head == "viper":                              # two fangs folded back along the palate, tips just showing
                    b0 = M[-3] + self.HU * 0.03 * H - unit(np.cross(self.HU, self.HF)) * sg * 0.05 * H
                    p.add(K.tube(K.smooth_path([b0, b0 - self.HU * 0.12 * H - self.HF * 0.1 * H, b0 - self.HU * 0.2 * H - self.HF * 0.25 * H], 8),
                                 np.linspace(0.045, 0.004, 8) * H, 8), teeth, bone="head")
                for q in M[2:-2:2]:                                   # small recurved teeth
                    p.add(K.tube(np.array([q + self.HU * 0.03 * H, q - self.HU * 0.04 * H - self.HF * 0.03 * H]), np.array([0.012, 0.002]) * H, 6), teeth, bone="head")
        p.object(arm)
        if tongue is not None and self.head != "worm":
            p = Part(f"{self.prefix}_Tongue")
            b0 = self.hp(1.6, 0, -0.22)
            for sg in (1, -1):
                pts = [b0, b0 + self.HF * 0.45 * H, b0 + self.HF * 0.75 * H + unit(np.cross(self.HU, self.HF)) * sg * 0.1 * H - self.HU * 0.06 * H]
                p.add(K.tube(K.smooth_path(pts, 10), np.linspace(0.03, 0.006, 10) * H, 8), tongue, bone="jaw")
            p.object(arm)
        print("  eyes, teeth", round(time.time() - t0, 1), "s", flush=True)
