"""Swimmers for creatures built in code: sharks, whales, fish, seahorses, plesiosaurs, sea turtles.

    Sw = Swimmer("Shk", length=4.0, path=..., width=..., fins=[...])     # see DEFAULTS
    arm = K.armature("Shk_Rig", Sw.bones())
    Sw.build(arm, M)          # M: skin, eye, teeth[, shell]

Real size in metres, Z up, the head toward -Y. The body is lofted along a spine curve (`path`, tail tip first, as
fractions of `length`) with a radius profile across (width) and up (depth) at each point along it; fins are thin
SDF blades so they weld into the body. Skeleton: the forge's aquatic canon, spine_00 (tail) .. spine_NN then head
(tools/blender_clips.py find_body swims it with a wave growing toward the tail).
"""
import math
import numpy as np
import kit as K
from kit import A, Shape, Part, sphere, ellipsoid, cone, chain, sstep, unit

DEFAULTS = dict(
    length=3.0,                     # nose to tail tip (m)
    path=((0, 1, 0.5), (0, 0, 0.5)),  # spine curve, tail tip -> snout, in units of length (x, y, z)
    width=((0.0, 0.01), (0.25, 0.06), (0.7, 0.09), (1.0, 0.02)),     # (s along tail->snout, half width) x length
    depth=((0.0, 0.015), (0.25, 0.07), (0.7, 0.11), (1.0, 0.02)),    # (s, half depth) x length
    segments=10, fins=(), eyes_at=0.93, eye_size=1.0, eye_side=0.85, mouth=0.0, mouth_at=0.95, teeth=0, gills=0, tooth=1.0,
    shell=None,                     # (s centre, half length, half width, height) x length: a turtle's domed shell
    belly=(0.25, -0.45),            # countershading: the normal's Z where the back colour ends and the belly colour is full
)


def prof(table, s):
    t = np.array(table, float)
    return np.interp(s, t[:, 0], t[:, 1])


class Swimmer:
    def __init__(self, prefix, fast=False, **kw):
        bad = set(kw) - set(DEFAULTS)
        assert not bad, f"unknown swimmer settings {bad}"
        self.__dict__.update(DEFAULTS); self.__dict__.update(kw)
        self.prefix, self.fast = prefix, fast
        L = self.length
        self.curve = K.smooth_path(np.array(self.path, float) * L, 200)
        seg = np.linalg.norm(np.diff(self.curve, axis=0), axis=1)
        self.arc = np.concatenate([[0], np.cumsum(seg)]) / max(seg.sum(), 1e-9)
        self.S = Shape()
        self.J = np.array([self.at(s) for s in np.linspace(0, 0.86, self.segments + 1)])
        self._shape()

    def at(self, s):
        return np.array([np.interp(s, self.arc, self.curve[:, i]) for i in range(3)])

    def tangent(self, s):
        return unit(self.at(min(1, s + 0.01)) - self.at(max(0, s - 0.01)))

    def bone_at(self, s):
        k = int(np.clip(s / 0.86 * self.segments, 0, self.segments - 1))
        return "head" if s > 0.86 else f"spine_{k:02d}"

    def frame(self, s):
        """(forward, side, up) at s: forward toward the snout, up as close to world Z as the curve allows."""
        f = self.tangent(s)
        up = np.array([0, 0, 1.0]) if abs(f[2]) < 0.9 else np.array([0, 1.0, 0])
        side = unit(np.cross(f, up)); up = unit(np.cross(side, f))
        return f, side, up

    def bones(self):
        B = []
        for i in range(self.segments):
            B.append((f"spine_{i:02d}", f"spine_{i - 1:02d}" if i else None, tuple(self.J[i]), tuple(self.J[i + 1]), (0, 0, 1), True))
        B.append(("head", f"spine_{self.segments - 1:02d}", tuple(self.J[-1]), tuple(self.at(1.0)), (0, 0, 1), True))
        return B

    def _shape(self):
        s, L = self.S, self.length
        for t in np.linspace(0, 1, 34):
            f, side, up = self.frame(t)
            R = np.stack([side, f, up], 1)
            w, d = prof(self.width, t) * L, prof(self.depth, t) * L
            step = L / 34 * 0.9
            s.add(ellipsoid(self.at(t), (max(w, 0.004 * L), step + 0.3 * min(w, d), max(d, 0.004 * L)), R), 0.03 * L, self.bone_at(t), 0.06 * L)
        for fin in self.fins:
            self._fin(**fin)
        if self.shell:
            c, hl, hw, hh = self.shell
            f, side, up = self.frame(c)
            R = np.stack([side, f, up], 1)
            s.add(ellipsoid(self.at(c) + up * 0.02 * L, (hw * L, hl * L, hh * L), R), 0.04 * L, self.bone_at(c), 0.2 * L)
        if self.mouth:                                            # the gape: a wedge cut under the snout
            f, side, up = self.frame(self.mouth_at)
            c = self.at(self.mouth_at) - up * prof(self.depth, self.mouth_at) * L * 0.35 + f * 0.02 * L
            R = np.stack([side, f, up], 1)
            s.cut(ellipsoid(c, (prof(self.width, self.mouth_at) * L * 0.85 * self.mouth, 0.05 * L * self.mouth, 0.008 * L), R), 0.003 * L)
        for k in range(self.gills):                               # gill slits
            t = 0.8 - 0.012 * k
            f, side, up = self.frame(t)
            for sg in (1, -1):
                c = self.at(t) + side * sg * prof(self.width, t) * L
                s.cut(ellipsoid(c, (0.004 * L, 0.0025 * L, prof(self.depth, t) * L * 0.45), np.stack([side, f, up], 1)), 0.001 * L)
        self.EYES = []
        if self.eye_size:
            f, side, up = self.frame(self.eyes_at)
            er = 0.012 * L * self.eye_size
            for sg in (1, -1):
                look = unit(side * sg * self.eye_side + f * (1 - self.eye_side) + up * 0.1)
                c = s.trace(self.at(self.eyes_at) + up * prof(self.depth, self.eyes_at) * L * 0.2, look, L) - look * er * 0.45
                s.cut(sphere(c, er * 1.05), 0.002 * L)
                self.EYES.append((c, look, er))

    def _fin(self, kind, at, size, angle=0.0, side=0, sweep=0.5, thick=0.012, lobe=1.0):
        """A blade fin rooted on the body at s=`at`: kind dorsal | anal | pectoral | pelvic | caudal | flukes | flipper."""
        s, L = self.S, self.length
        f, sd, up = self.frame(at)
        base = self.at(at)
        w, d = prof(self.width, at) * L, prof(self.depth, at) * L
        sz = size * L
        sides = (1, -1) if kind in ("pectoral", "pelvic", "flukes", "flipper") else (0,)
        for sg in sides:
            if kind == "dorsal":
                root, out = base + up * d * 0.8, unit(up - f * sweep)
            elif kind == "anal":
                root, out = base - up * d * 0.8, unit(-up - f * sweep)
            elif kind == "caudal":                                # two lobes, the upper larger (sharks), or even (fish)
                for lo_, ang in ((1.0, 55), (-lobe, -55)):
                    o = unit(-f * math.cos(math.radians(ang)) + up * math.sin(math.radians(ang)))
                    tip = base + o * sz * abs(lo_)
                    s.add(chain(np.array([base + f * 0.02 * L, (base + tip) / 2 - f * 0.03 * sz, tip]), [thick * L * 2, thick * L * 1.2, 0.002 * L]),
                          0.02 * L, self.bone_at(at), 0.05 * L)
                    s.add(cone(base, tip - o * 0.25 * sz + f * 0.15 * sz, thick * L * 1.5, thick * L * 0.6), 0.02 * L, self.bone_at(at), 0.05 * L)
                continue
            elif kind == "flukes":                                 # whales: horizontal
                root, out = base + sd * sg * w * 0.5, unit(sd * sg - f * sweep)
            elif kind == "flipper":                                # paddles (plesiosaur, turtle): long and flat, swept back
                root, out = base + sd * sg * w * 0.85 - up * d * 0.3, unit(sd * sg * math.cos(math.radians(angle)) - f * sweep - up * math.sin(math.radians(angle)))
            else:                                                  # pectoral / pelvic: out, down and back
                root, out = base + sd * sg * w * 0.8 - up * d * 0.45, unit(sd * sg * math.cos(math.radians(angle)) - up * math.sin(math.radians(angle)) - f * sweep)
            tip = root + out * sz
            # the blade: a fat leading edge tapering to the tip, filled back toward the body with a flattened ellipsoid
            nrm = unit(np.cross(out, f)) if abs(out @ f) < 0.95 else up
            R = np.stack([unit(np.cross(nrm, out)), out, nrm], 1)
            ln = np.linalg.norm(tip - root)
            s.add(ellipsoid((root + tip) / 2 - f * 0.12 * ln, (0.32 * ln * (0.7 if kind == "flipper" else 1.0), 0.52 * ln, thick * L), R), 0.015 * L, self.bone_at(at), 0.05 * L)
            s.add(cone(root + f * 0.05 * ln, tip, thick * L * 1.6, 0.003 * L), 0.015 * L, self.bone_at(at), 0.05 * L)

    def s_of(self, V):
        """Arc position (0 tail .. 1 snout) of the nearest spine point, per vertex."""
        C = self.curve[::2]; ar = self.arc[::2]
        out = np.empty(len(V))
        for i in range(0, len(V), 20000):
            d = ((V[i:i + 20000, None, :] - C[None, :, :]) ** 2).sum(-1)
            out[i:i + 20000] = ar[d.argmin(1)]
        return out

    def weights(self, V):
        w = self.S.weights(V.astype(K.F), 0.12)
        tot = sum(w.values()) + 1e-12
        return {b: v / tot for b, v in w.items()}

    def box(self):
        P = self.curve
        L = self.length
        body = max(np.array(self.width)[:, 1].max(), np.array(self.depth)[:, 1].max(), (self.shell[3] + 0.02) if self.shell else 0)
        pad = L * (body + (max(f["size"] for f in self.fins) if self.fins else 0.0) + 0.03)
        lo = P.min(0) - pad; hi = P.max(0) + pad
        lo[2] = min(lo[2], -0.01)
        return lo, hi

    def tone_attrs(self, V, Nn, pattern=None):
        """tone: 0 back (dark) .. 1 belly (pale), countershading by the normal; accent: a pattern mask."""
        tone = sstep(self.belly[0], self.belly[1], Nn[:, 2])
        acc = pattern(V, Nn) if pattern else np.zeros(len(V))
        return {"tone": np.clip(tone, 0, 1), "accent": np.clip(acc, 0, 1)}

    def build(self, arm, M, pattern=None):
        import time
        t0 = time.time()
        L = self.length
        lo, hi = self.box()
        h = L * (0.006 if self.fast else 0.0024)
        V, Q = self.S.mesh(lo, hi, h, band=8)
        Nn = K.vertex_normals(V, Q)
        Part(f"{self.prefix}_Body").add((V, Q), M["skin"], weights=self.weights(V), attrs=self.tone_attrs(V, Nn, pattern)).object(arm)
        print("  body", len(V), "verts", round(time.time() - t0, 1), "s", flush=True)
        p = Part(f"{self.prefix}_Eyes")
        for c, look, er in self.EYES:
            tt = np.linspace(0, np.pi, 18)[1:-1]
            EV, EF = K.lathe(np.stack([np.sin(tt) * er, np.cos(tt) * er], 1)[::-1], 22)
            EV[-2] = (0, 0, -er); EV[-1] = (0, 0, er)
            p.add((K.xf(EV, K.frame(c, look, (0, 0, 1))), EF), M["eye"], bone="head", attrs={"eye": np.arccos(np.clip(EV[:, 2] / er, -1, 1))})
        if self.EYES:
            p.object(arm)
        if self.teeth and self.mouth:
            p = Part(f"{self.prefix}_Teeth")
            f, sd, up = self.frame(self.mouth_at)
            c = self.at(self.mouth_at) - up * prof(self.depth, self.mouth_at) * L * 0.35 + f * 0.02 * L
            hw = prof(self.width, self.mouth_at) * L * 0.8 * self.mouth
            for jaw in (1, -1):
                for k in range(self.teeth):
                    a = math.pi * (k + 0.5) / self.teeth
                    q = c + sd * math.cos(a) * hw + f * math.sin(a) * 0.045 * L * self.mouth + up * jaw * 0.006 * L
                    tl = 0.012 * L * (0.6 + 0.4 * math.sin(a)) * self.tooth
                    p.add(K.tube(np.array([q + up * jaw * 0.004 * L, q, q - up * jaw * tl]), np.array([0.004, 0.003, 0.0004]) * L * self.tooth, 6), M["teeth"], bone="head")
            p.object(arm)
        print("  eyes, teeth", round(time.time() - t0, 1), "s", flush=True)


def fish_mat(name, back, belly, accent=(0.9, 0.9, 0.88), scales=0.0, rough=0.35, spots=0.0, coat=0.12):
    """Countershaded skin: `tone` 0 back .. 1 belly; `accent` 0..1 toward the accent colour (orca patches, stripes)."""
    m, nt, b = K._new(name); N = K.Nodes(nt)
    P = N.rest()
    col = N.mix(N.attr("tone"), back, belly)
    if spots:
        sp = N.ramp(N.noise(P, 9.0, 2.0, 0.5), [(0.62, (0, 0, 0)), (0.66, (1, 1, 1))])
        col = N.mix(N.math("MULTIPLY", sp, spots), col, tuple(c * 0.35 for c in back))
    col = N.mix(N.attr("accent"), col, accent)
    mott = N.ramp(N.noise(P, 30.0, 3.0, 0.6), [(0.3, (0, 0, 0)), (0.7, (1, 1, 1))])
    col = N.mix(N.math("MULTIPLY", mott, 0.25), col, N.mix(1.0, col, (0.6, 0.6, 0.6), "MULTIPLY"))
    N.link(col, b.inputs["Base Color"])
    K._set(b, rough=rough, coat=coat)
    if scales:
        vor = N.node("ShaderNodeTexVoronoi"); vor.inputs["Scale"].default_value = scales
        N.link(P, vor.inputs["Vector"])
        N.link(N.bump(K._o(vor, "Distance", "Distance"), 0.3, 0.0015), b.inputs["Normal"])
    else:
        N.link(N.bump(N.noise(P, 120.0, 3.0, 0.5), 0.12, 0.0008), b.inputs["Normal"])
    return m
