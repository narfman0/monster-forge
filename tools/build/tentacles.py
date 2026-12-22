"""Tentacled creatures for creatures built in code, on the forge's tentacle-hub skeleton: root, body, then tent_<j>_<k>
chains (tools/blender_clips.py TENTS swings, curls and pulses them).

A recipe is two lines:   from tentacles import make;  build, LOOK = make("giant-octopus")

Real size in metres, Z up, facing -Y. Each creature is a body shape (mantle / fish body / cone / round maw on legs) plus
tentacles that leave the body at given angles, droop to the floor and curl at the tips. Tentacle undersides are pale with
sucker rings (the `under` attribute drives the material).
"""
import math
import numpy as np
import kit as K
from kit import A, Shape, Part, sphere, ellipsoid, cone, chain, torus, sstep, unit

CREATURES = {
    "octopus": dict(look="a common octopus: a soft red-brown mottled mantle, big golden eyes with bar pupils, eight curling arms with "
                         "pale suckers", size=0.5, kind="octopus", n=8, tl=1.3, tr=0.07, col=((0.3, 0.08, 0.04), (0.08, 0.02, 0.01), (0.75, 0.55, 0.45)),
                    eye=(0.8, 0.6, 0.1)),
    "giant-octopus": dict(look="a giant octopus 5 m across: a bulbous dark red mantle with warty skin, huge golden eyes, eight thick "
                               "arms with rows of pale suckers", size=2.4, kind="octopus", n=8, tl=1.4, tr=0.07,
                          col=((0.28, 0.06, 0.04), (0.07, 0.015, 0.01), (0.8, 0.55, 0.45)), eye=(0.85, 0.6, 0.1)),
    "kraken": dict(look="a kraken: a colossal squid-like horror 30 m long: a long armoured dark mantle with fins, a ring of eight arms "
                        "and two great barbed feeding tentacles, a hooked beak, vast malevolent eyes",
                   size=14.0, kind="squid", n=10, tl=1.6, tr=0.045, col=((0.08, 0.04, 0.06), (0.02, 0.01, 0.015), (0.45, 0.3, 0.35)),
                   eye=(0.9, 0.75, 0.15)),
    "aboleth": dict(look="an aboleth: a 6 m primeval fish-like aberration with blue-grey slimy skin, three red slit eyes stacked on its "
                         "head, a fin along the back, a tail fin, and four long tentacles from its sides",
                    size=4.0, kind="aboleth", n=4, tl=0.9, tr=0.05, col=((0.14, 0.2, 0.25), (0.04, 0.06, 0.08), (0.45, 0.5, 0.45)),
                    eye=(0.9, 0.1, 0.05)),
    "roper": dict(look="a roper: a 2.7 m stalagmite-like mass of knobbly grey-brown rocky flesh, a single great yellow eye, a fanged "
                       "maw, and six long sticky tendrils", size=2.7, kind="roper", n=6, tl=1.6, tr=0.025,
                  col=((0.18, 0.15, 0.12), (0.05, 0.04, 0.035), (0.4, 0.36, 0.3)), eye=(0.9, 0.7, 0.1)),
    "otyugh": dict(look="an otyugh: a bloated 2.4 m round body of filthy mottled brown hide on three stumpy legs, a huge mouth of "
                        "jagged teeth, an eye stalk, and two long tentacles ending in spiked leafy pads",
                   size=2.4, kind="otyugh", n=2, tl=1.6, tr=0.05, col=((0.17, 0.12, 0.07), (0.05, 0.035, 0.02), (0.35, 0.3, 0.2)),
                   eye=(0.8, 0.7, 0.2)),
    "xorn": dict(look="a xorn: a 1.5 m barrel-shaped creature of pebbly stone-grey hide, a wide toothed mouth on top of its head, three "
                      "eyes around its body, three thick clawed arms and three stubby legs set radially", size=1.5, kind="xorn", n=6, tl=0.5, tr=0.07,
                 col=((0.2, 0.19, 0.17), (0.06, 0.055, 0.05), (0.4, 0.38, 0.34)), eye=(0.8, 0.7, 0.3)),
    "cloaker": dict(look="a cloaker: a 2.4 m manta-like creature of black leathery hide spread like a cloak, a pale face-like underside "
                         "with red eyes and fangs, a whip tail", size=2.4, kind="cloaker", n=5, tl=0.6, tr=0.02,
                    col=((0.02, 0.02, 0.025), (0.008, 0.008, 0.01), (0.4, 0.37, 0.35)), eye=(0.9, 0.08, 0.04)),
    "darkmantle": dict(look="a darkmantle: a small squid-like cave predator with a black domed mantle that hangs like a stalactite, "
                            "a skirt of webbing between its tentacles", size=0.7, kind="darkmantle", n=8, tl=0.9, tr=0.05,
                       col=((0.03, 0.03, 0.035), (0.01, 0.01, 0.012), (0.2, 0.18, 0.2)), eye=(0.5, 0.05, 0.05)),
}


def tent_mat(name, top, dark, under):
    m, nt, b = K._new(name); N = K.Nodes(nt)
    P = N.rest()
    mott = N.ramp(N.noise(P, 6.0, 4.0, 0.6), [(0.35, (0, 0, 0)), (0.7, (1, 1, 1))])
    col = N.mix(mott, top, dark)
    vo = N.node("ShaderNodeTexVoronoi"); vo.inputs["Scale"].default_value = 40.0
    N.link(P, vo.inputs["Vector"])
    ring = N.ramp(K._o(vo, "Distance", "Distance"), [(0.12, (0, 0, 0)), (0.18, (1, 1, 1)), (0.3, (0, 0, 0))])
    und = N.attr("under")
    col = N.mix(und, col, under)
    col = N.mix(N.math("MULTIPLY", ring, und), col, tuple(c * 0.6 for c in under))
    N.link(col, b.inputs["Base Color"])
    K._set(b, rough=0.32, coat=0.5, sss=0.15)
    N.link(N.bump(N.math("ADD", N.noise(P, 30.0, 3.0, 0.6), N.math("MULTIPLY", ring, und)), 0.3, 0.004), b.inputs["Normal"])
    return m


class Tentacled:
    def __init__(self, prefix, E, fast=False):
        self.prefix, self.E, self.fast = prefix, E, fast
        self.u = u = E["size"]
        self.S = Shape(); self.EYES = []; self.tents = []
        k = E["kind"]
        s = self.S
        if k == "octopus":
            self.C = np.array([0, 0.05 * u, 0.35 * u])
            s.add(ellipsoid(self.C + np.array([0, 0.25, 0.25]) * u, (0.28 * u, 0.4 * u, 0.32 * u)), 0.1 * u, "body", 0.3 * u)   # the mantle, tipped back
            s.add(ellipsoid(self.C, (0.24 * u, 0.24 * u, 0.2 * u)), 0.12 * u, "body", 0.3 * u)   # the head
            self._eyes([(sg, np.array([sg * 0.18, -0.12, 0.1]) * u, 0.07 * u) for sg in (1, -1)])
            self._ring(self.C - np.array([0, 0, 0.08 * u]), 0.16 * u, E["n"], 0.0)
        elif k == "squid":
            self.C = np.array([0, 0, 0.12 * u])
            s.add(ellipsoid(self.C + np.array([0, 0.45, 0.03]) * u, (0.13 * u, 0.5 * u, 0.12 * u)), 0.08 * u, "body", 0.3 * u)
            s.add(ellipsoid(self.C, (0.12 * u, 0.12 * u, 0.1 * u)), 0.08 * u, "body", 0.3 * u)
            for sg in (1, -1):                                       # the tail fins
                s.add(ellipsoid(self.C + np.array([sg * 0.16, 0.8, 0.03]) * u, (0.14 * u, 0.12 * u, 0.012 * u)), 0.04 * u, "body", 0.2 * u)
            self._eyes([(sg, np.array([sg * 0.11, -0.03, 0.04]) * u, 0.04 * u) for sg in (1, -1)])
            self._ring(self.C - np.array([0, 0.1 * u, 0.02 * u]), 0.08 * u, 8, 0.0, forward=True)
            self._ring(self.C - np.array([0, 0.1 * u, 0.02 * u]), 0.05 * u, 2, 0.5, forward=True, long=1.8)
        elif k == "aboleth":
            self.C = np.array([0, 0, 0.32 * u])
            path = np.array([[0, -0.45, 0.32], [0, -0.15, 0.36], [0, 0.2, 0.3], [0, 0.5, 0.2], [0, 0.75, 0.15]]) * u
            P = K.smooth_path(path, 24)
            rr = np.interp(np.linspace(0, 1, 24), [0, 0.15, 0.4, 0.8, 1.0], [0.12, 0.2, 0.2, 0.08, 0.03]) * u
            s.add(chain(P, rr), 0.06 * u, "body", 0.3 * u)
            s.add(ellipsoid(np.array([0, 0.84, 0.18]) * u, (0.02 * u, 0.12 * u, 0.18 * u)), 0.03 * u, "body", 0.2 * u)    # tail fin
            s.add(ellipsoid(np.array([0, 0.05, 0.55]) * u, (0.015 * u, 0.35 * u, 0.08 * u)), 0.04 * u, "body", 0.2 * u)  # dorsal fin
            self._eyes([(0, np.array([0, -0.3 + 0.08 * i, 0.12 - 0.01 * i]) * u, 0.035 * u) for i in range(3)], look=(0, -0.3, 1.0))
            for j, (sg, y) in enumerate(((1, -0.05), (-1, -0.05), (1, 0.12), (-1, 0.12))):
                self._tent(np.array([sg * 0.16, y, 0.22]) * u, unit(np.array([sg * 1.0, -0.4 + 0.3 * j / 3, -0.4])), E["tl"] * u, E["tr"] * u)
        elif k == "roper":
            self.C = np.array([0, 0, 0.5 * u])
            s.add(cone(np.array([0, 0, 0.0]), np.array([0, 0, 0.95 * u]), 0.22 * u, 0.04 * u), 0.08 * u, "body", 0.3 * u)
            s.cut(ellipsoid(np.array([0, -0.18, 0.28]) * u, (0.09 * u, 0.06 * u, 0.04 * u)), 0.02 * u)                   # the maw
            self._eyes([(0, np.array([0, -0.15, 0.08]) * u, 0.05 * u)], look=(0, -1.0, 0.1))
            for j in range(E["n"]):
                a = 2 * math.pi * j / E["n"]
                d = np.array([math.sin(a), -math.cos(a), 0])
                self._tent(np.array([0, 0, 0.45 * u]) + d * 0.12 * u, unit(d + np.array([0, 0, 0.3])), E["tl"] * u, E["tr"] * u)
        elif k == "otyugh":
            self.C = np.array([0, 0, 0.55 * u])
            s.add(ellipsoid(self.C, (0.38 * u, 0.36 * u, 0.32 * u)), 0.1 * u, "body", 0.4 * u)
            s.cut(ellipsoid(self.C + np.array([0, -0.32, 0.02]) * u, (0.22 * u, 0.1 * u, 0.1 * u)), 0.03 * u)           # the mouth
            for j, a in enumerate((0, 2.1, -2.1)):                         # three stumpy legs
                d = np.array([math.sin(a), -math.cos(a) * 0.6 + 0.3, 0])
                self._tent(self.C + d * 0.2 * u - np.array([0, 0, 0.2 * u]), unit(d * 0.5 + np.array([0, 0, -1.0])), 0.32 * u, 0.09 * u, segs=3, taper=0.7, curl=0.0)
            self.legs = 3
            stalk0 = self.C + np.array([0, -0.05, 0.28]) * u
            self._tent(stalk0, unit(np.array([0, -0.4, 1.0])), 0.45 * u, 0.03 * u, segs=3, taper=0.6, curl=-0.4)                # eye stalk
            self._eyes([(0, self.tents[-1][2][-1] - self.C + np.array([0, -0.02, 0.02]) * u, 0.05 * u)])
            for sg in (1, -1):
                self._tent(self.C + np.array([sg * 0.34, -0.05, 0.1]) * u, unit(np.array([sg * 1.0, -0.3, 0.2])), E["tl"] * u, E["tr"] * u)
        elif k == "xorn":                                          # three legs and three arms round a barrel, the mouth on top
            self.C = np.array([0, 0, 0.5 * u])
            s.add(ellipsoid(self.C, (0.3 * u, 0.3 * u, 0.36 * u)), 0.1 * u, "body", 0.3 * u)
            s.cut(ellipsoid(self.C + np.array([0, 0, 0.36]) * u, (0.14 * u, 0.14 * u, 0.06 * u)), 0.03 * u)
            self._eyes([(0, np.array([math.sin(a) * 0.27, -math.cos(a) * 0.27, 0.18]) * u, 0.04 * u) for a in (0, 2.094, 4.189)], look=None)
            self.EYES = [(c, unit(np.array([c[0], c[1], 0.1 * u])), er) for c, _, er in self.EYES]
            for j in range(3):
                a = 2 * math.pi * j / 3 + math.pi / 3
                d = np.array([math.sin(a), -math.cos(a), 0])
                self._tent(self.C + d * 0.22 * u - np.array([0, 0, 0.25 * u]), unit(d * 0.4 + np.array([0, 0, -1.0])), 0.3 * u, 0.09 * u, segs=2, taper=0.4, curl=0.0)
            for j in range(3):
                a = 2 * math.pi * j / 3
                d = np.array([math.sin(a), -math.cos(a), 0])
                self._tent(self.C + d * 0.28 * u + np.array([0, 0, 0.1 * u]), unit(d + np.array([0, 0, 0.3])), 0.55 * u, 0.07 * u, segs=3, taper=0.5, curl=-0.3)
        elif k == "cloaker":                                       # a flat leathery cloak spread over the floor, four corners and a tail
            self.C = np.array([0, 0, 0.12 * u])
            s.add(ellipsoid(self.C, (0.18 * u, 0.25 * u, 0.06 * u)), 0.05 * u, "body", 0.2 * u)
            self._eyes([(sg, np.array([sg * 0.06, -0.18, -0.02]) * u, 0.02 * u) for sg in (1, -1)], look=(0, -0.6, -0.4))
            for j, (dx, dy) in enumerate(((1, -0.6), (-1, -0.6), (1, 0.7), (-1, 0.7))):
                self._tent(self.C + np.array([dx * 0.12, dy * 0.15, 0]) * u, unit(np.array([dx, dy, -0.1])), 0.45 * u, 0.04 * u, segs=3, taper=0.8, curl=0.0)
            self._tent(self.C + np.array([0, 0.25, 0]) * u, unit(np.array([0, 1.0, -0.1])), 0.6 * u, 0.025 * u, segs=4, taper=0.9, curl=0.6)
            self.CLOAK = True
        elif k == "darkmantle":
            self.C = np.array([0, 0, 0.45 * u])
            s.add(ellipsoid(self.C + np.array([0, 0, 0.15]) * u, (0.28 * u, 0.28 * u, 0.3 * u)), 0.1 * u, "body", 0.3 * u)
            self._eyes([(sg, np.array([sg * 0.2, -0.17, 0.06]) * u, 0.04 * u) for sg in (1, -1)])
            self._ring(self.C - np.array([0, 0, 0.05 * u]), 0.2 * u, E["n"], 0.0, droop=1.4)
        for j, (root, d, P, R, bones_) in enumerate(self.tents):
            for i in range(len(P) - 1):
                s.add(cone(P[i], P[i + 1], R[i], R[i + 1]), 0.3 * R[i], f"tent_{j + 1:02d}_{i + 1:02d}", 2 * R[i])
            s.add(sphere(root, R[0] * 1.15), 0.5 * R[0], "body", 3 * R[0])

    def _eyes(self, spec, look=None):
        for sg, off, er in spec:
            c = self.C + off
            lk = unit(np.array(look if look is not None else (sg * 0.8, -0.6, 0.1)))
            self.S.add(sphere(c, er * 1.35), 0.5 * er, "body", 3 * er)                          # the bulge it sits in
            self.S.cut(sphere(c + lk * er * 0.7, er * 1.05), 0.2 * er)
            self.EYES.append((c + lk * er * 0.25, lk, er))

    def _ring(self, c, rad, n, phase, forward=False, droop=1.0, long=1.0):
        E, u = self.E, self.u
        for j in range(n):
            a = 2 * math.pi * (j + 0.5 + phase) / n
            d = np.array([math.sin(a), -math.cos(a), 0.0])
            if forward:
                d = unit(np.array([0, -1.0, 0]) * 1.2 + d * 0.5)
            self._tent(c + np.array([d[0], d[1], 0]) * rad, unit(d + np.array([0, 0, -0.5 * droop])), E["tl"] * u * long, E["tr"] * u)

    def _tent(self, root, d, L, r0, segs=6, taper=0.92, curl=1.0):
        """A tentacle: out along d, down to the floor, along it, curling up at the tip. Returns its joint points."""
        n = segs * 4
        pts = []
        p = A(root).copy(); dd = unit(d)
        step = L / n
        for i in range(n + 1):
            pts.append(p.copy())
            t = i / n
            dd = unit(dd + np.array([0, 0, -0.18 if p[2] > r0 * 1.2 else 0.0]) + np.array([0, 0, 0.12 * curl * sstep(0.7, 1.0, t)]))
            if p[2] + dd[2] * step < r0 * (1 - taper * t) * 0.9:
                dd = unit(np.array([dd[0], dd[1], 0.0]) + np.array([0, 0, 0.02]))
            p = p + dd * step
            side = unit(np.cross(dd, (0, 0, 1.0)) + 1e-9)
            p = p + side * curl * 0.06 * step * sstep(0.75, 1.0, t) * 6
        P = np.array(pts)
        R = r0 * (1 - taper * np.linspace(0, 1, n + 1)) + 0.002 * self.u
        J = P[::4]; RJ = R[::4]
        self.tents.append((A(root), d, J, RJ, segs))

    def bones(self):
        u = self.u
        B = [("root", None, (0, 0, 0), (0, -0.2 * u, 0), (0, 0, 1), False),
             ("body", "root", tuple(self.C - np.array([0, 0, 0.1 * u])), tuple(self.C + np.array([0, 0, 0.2 * u])), (0, -1, 0), True)]
        for j, (root, d, J, R, segs) in enumerate(self.tents):
            par = "body"
            for i in range(len(J) - 1):
                nm = f"tent_{j + 1:02d}_{i + 1:02d}"
                B.append((nm, par, tuple(J[i]), tuple(J[i + 1]), (0, 0, 1), True)); par = nm
        return B

    def box(self):
        P = np.concatenate([J for _, _, J, _, _ in self.tents] + [self.C[None, :]])
        pad = 0.75 * self.u
        lo = np.minimum(P.min(0), self.C - pad) - 0.1 * self.u; hi = np.maximum(P.max(0), self.C + pad) + 0.1 * self.u
        lo[2] = -0.01
        return lo, hi

    def build(self, arm, M):
        u = self.u
        lo, hi = self.box()
        V, Q = self.S.mesh(lo, hi, u * (0.008 if self.fast else 0.003), band=8)
        V = V + K.vertex_normals(V, Q) * (0.006 * u * K.lumps(V / u, 18, 3, 5))[:, None]
        Nn = K.vertex_normals(V, Q)
        w = self.S.weights(V.astype(K.F), 0.12); tot = sum(w.values()) + 1e-12
        w = {k_: v / tot for k_, v in w.items()}
        tentw = sum(v for k_, v in w.items() if k_.startswith("tent"))
        under = np.clip(sstep(0.1, -0.5, Nn[:, 2]) * tentw, 0, 1)
        Part(f"{self.prefix}_Body").add((V, Q), M["skin"], weights=w, attrs={"under": under}).object(arm)
        if getattr(self, "CLOAK", False):                          # the cloak: a skin stretched between the body and the four corners
            corners = [self.tents[i][2] for i in (0, 2, 3, 1)]      # front-l, back-l, back-r, front-r round the body
            pc = Part(f"{self.prefix}_Cloak")
            for a_, b_, (ja, jb) in zip(corners, corners[1:] + corners[:1], ((0, 2), (2, 3), (3, 1), (1, 0))):
                nu, nv = len(a_), 8
                G = np.zeros((nu, nv, 3))
                for i in range(nu):
                    for jj, v in enumerate(np.linspace(0, 1, nv)):
                        G[i, jj] = a_[i] * (1 - v) + b_[i] * v - np.array([0, 0, 0.01 * u * math.sin(math.pi * v)])
                CV, CF = K.sheet(G, 0.006 * u)
                n_ = len(CV)
                wa = np.tile(1 - np.linspace(0, 1, nv), nu); wa = np.concatenate([wa, wa])[:n_]
                pc.add((CV, CF), M["skin"], weights={f"tent_{ja + 1:02d}_01": wa * 0.5, f"tent_{jb + 1:02d}_01": (1 - wa) * 0.5, "body": np.full(n_, 0.5)},
                       attrs={"under": np.zeros(n_)})
            pc.object(arm)
        p = Part(f"{self.prefix}_Eyes")
        for c, look, er in self.EYES:
            tt = np.linspace(0, np.pi, 18)[1:-1]
            EV, EF = K.lathe(np.stack([np.sin(tt) * er, np.cos(tt) * er], 1)[::-1], 22)
            EV[-2] = (0, 0, -er); EV[-1] = (0, 0, er)
            p.add((K.xf(EV, K.frame(c, look, (0, 0, 1))), EF), M["eye"], bone="body", attrs={"eye": np.arccos(np.clip(EV[:, 2] / er, -1, 1))})
        p.object(arm)


def make(mid):
    E = CREATURES[mid]
    look = f"{mid.replace('-', ' ').capitalize()} (SRD 5.2.1), built in Blender: {E['look']}."

    def build(fast):
        pre = "".join(w[0].upper() for w in mid.split("-"))[:3]
        T = Tentacled(pre, E, fast)
        top, dark, under = E["col"]
        M = {"skin": tent_mat(f"{pre}_Skin", top, dark, under), "eye": K.eye(f"{pre}_Eye", E["eye"], white=tuple(c * 0.6 for c in E["eye"]), size=1.6)}
        arm = K.armature(f"{pre}_Rig", T.bones())
        T.build(arm, M)
        return arm
    return build, look
