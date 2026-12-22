"""Plants and animated objects for creatures built in code, on the forge's plant/object rig: a stalk chain spine_00
(base) .. spine_NN and limb chains branch_<j>_<k> hanging off it (tools/blender_clips.py find_plant sways the stalk and
lifts the limbs; a rug is a cloth grid along the chain, a sword a rigid prop).

A recipe is two lines:   from plants import make;  build, LOOK = make("awakened-tree")
"""
import math
import numpy as np
import kit as K
from kit import A, Shape, Part, sphere, ellipsoid, cone, chain, rbox, unit

PLANTS = {
    "awakened-tree": dict(look="an awakened tree: a 6 m gnarled oak with a thick furrowed trunk, root feet, two great branch arms and a "
                                "leafy crown, a face of knots and hollows in the bark", kind="tree", h=6.0),
    "awakened-shrub": dict(look="an awakened shrub: a knee-to-waist-high bush, a gnarled woody core with a knot-hole face and glowing "
                                 "eyes, short roots for feet, two twiggy arms and stems fanning up, clumps of small green leaves on "
                                 "the twig tips", kind="shrub", h=1.0),
    "shrieker-fungus": dict(look="a shrieker: a 1.5 m mushroom with a pale ridged stalk and a broad purple-brown cap", kind="mushroom", h=1.5,
                            cap=(0.2, 0.08, 0.15)),
    "violet-fungus": dict(look="a violet fungus: a 1.5 m purple mushroom with a mottled cap and four whip-like rotting tendrils",
                          kind="mushroom", h=1.5, cap=(0.2, 0.05, 0.25), tendrils=4),
    "troll-limb": dict(look="a severed troll arm crawling on its own: mottled green rubbery skin, a ragged stump, long clawed fingers",
                       kind="limb", h=0.9),
    "animated-flying-sword": dict(look="an animated longsword floating point-down: a steel blade with a fuller, a brass crossguard, a "
                                       "leather-wrapped grip and a round pommel", kind="sword", h=1.2),
    "animated-rug-of-smothering": dict(look="an animated rug: a 3 m woven carpet with a deep red field, gold and blue border patterns and "
                                            "fringed ends, rippling as it moves", kind="rug", h=3.0),
}


def bark_mat(name, col=(0.12, 0.08, 0.05)):
    return K.scales(name, col, tuple(c * 0.3 for c in col), size=5.0, metal=0.0, rough=0.85)


class Plant:
    def __init__(self, prefix, E, fast):
        self.prefix, self.E, self.fast = prefix, E, fast
        self.S = Shape(); self.parts = []; self.EYES = []
        self.h = h = E["h"]; k = E["kind"]
        self.stalk = []; self.limbs = []
        if k == "tree":
            r0 = 0.18 * h
            pts = np.array([[0, 0, 0.0], [0.02 * h, 0, 0.3 * h], [-0.02 * h, 0.02 * h, 0.55 * h], [0, 0, 0.75 * h], [0, 0, 0.9 * h]])
            self.stalk = pts
            self._chain_shape(pts, [r0, r0 * 0.8, r0 * 0.65, r0 * 0.45, r0 * 0.3], "spine")
            for j, a in enumerate(np.linspace(0, 2 * math.pi, 6, endpoint=False)):          # roots splayed as feet
                d = np.array([math.cos(a), math.sin(a), 0])
                root = [np.array([0, 0, 0.12 * h]) + d * r0 * 0.6, d * (0.25 * h) + np.array([0, 0, 0.04 * h]), d * 0.4 * h + np.array([0, 0, 0.01 * h])]
                self.S.add(chain(np.array(root), [r0 * 0.45, r0 * 0.25, r0 * 0.06]), 0.04 * h, "spine_00", r0)
            for sg in (1, -1):                                                              # two branch arms
                base = pts[2] + np.array([sg * r0 * 0.6, 0, 0.05 * h])
                arm = [base, base + np.array([sg * 0.25, -0.05, 0.12]) * h, base + np.array([sg * 0.42, -0.12, 0.02]) * h, base + np.array([sg * 0.5, -0.2, -0.15]) * h]
                self.limbs.append((arm, [r0 * 0.4, r0 * 0.3, r0 * 0.2, r0 * 0.08], 2))
            if k == "tree":                                                                 # the face in the bark
                fc = pts[2] + np.array([0, -r0 * 0.75, 0.04 * h])
                for sg in (1, -1):
                    self.S.cut(sphere(fc + np.array([sg * 0.06 * h, -0.01 * h, 0.03 * h]), 0.03 * h), 0.01 * h)
                    self.EYES.append((fc + np.array([sg * 0.06 * h, 0.0, 0.03 * h]), np.array([0, -1.0, 0]), 0.018 * h))
                self.S.cut(ellipsoid(fc - np.array([0, 0.01 * h, 0.07 * h]), (0.06 * h, 0.03 * h, 0.02 * h)), 0.01 * h)
            self.leaves = [pts[-1] + np.array([0, 0, 0.05 * h])] + [l[0][-1] for l in self.limbs]
        elif k == "shrub":                                         # a knee-high bush: a woody core with a face, twig arms, stems
            rng = np.random.default_rng(7)
            pts = np.array([[0, 0, 0.0], [0, 0.0, 0.15 * h], [0, 0.01 * h, 0.32 * h], [0, 0.0, 0.48 * h], [0, 0, 0.6 * h]])
            self.stalk = pts
            self._chain_shape(pts, [0.1 * h, 0.09 * h, 0.08 * h, 0.06 * h, 0.04 * h], "spine")
            self.S.add(ellipsoid((0, 0.01 * h, 0.38 * h), (0.15 * h, 0.13 * h, 0.17 * h)), 0.06 * h, "spine_02", 0.15 * h)   # the tangle of stems
            for j in range(9):                                     # woody ridges twisting up the core
                a = 2 * math.pi * j / 9 + rng.uniform(-0.2, 0.2)
                d = np.array([math.cos(a), math.sin(a), 0])
                st = [d * 0.06 * h + np.array([0, 0, 0.12 * h]), d * 0.15 * h + np.array([0, 0, 0.3 * h]) + np.array([-d[1], d[0], 0]) * 0.04 * h,
                      d * 0.13 * h + np.array([0, 0, 0.5 * h])]
                self.S.add(chain(np.array(st), [0.022 * h, 0.026 * h, 0.016 * h]), 0.02 * h, "spine_02", 0.05 * h)
            for j, a in enumerate(np.linspace(0, 2 * math.pi, 5, endpoint=False) + 0.3):   # short roots as feet
                d = np.array([math.cos(a), math.sin(a), 0])
                root = [np.array([0, 0, 0.1 * h]) + d * 0.06 * h, d * 0.16 * h + np.array([0, 0, 0.03 * h]), d * 0.24 * h + np.array([0, 0, 0.008 * h])]
                self.S.add(chain(np.array(root), [0.04 * h, 0.025 * h, 0.008 * h]), 0.03 * h, "spine_00", 0.05 * h)
            fc = np.array([0, -0.13 * h, 0.42 * h])                # the face in the front of the core
            for sg in (1, -1):
                e = fc + np.array([sg * 0.05 * h, 0.0, 0.04 * h])
                self.S.cut(sphere(e, 0.03 * h), 0.008 * h)
                self.EYES.append((e + np.array([0, 0.012 * h, 0]), np.array([0, -1.0, 0]), 0.016 * h))
            self.S.cut(ellipsoid(fc + np.array([0, -0.01 * h, -0.05 * h]), (0.05 * h, 0.04 * h, 0.018 * h)), 0.008 * h)
            self.FACE = fc
            for sg in (1, -1):                                     # two twiggy arms
                base = np.array([sg * 0.11 * h, 0.0, 0.42 * h])
                arm = [base, base + np.array([sg * 0.18, -0.04, 0.06]) * h, base + np.array([sg * 0.3, -0.1, 0.0]) * h, base + np.array([sg * 0.36, -0.17, -0.1]) * h]
                self.limbs.append((arm, [0.035 * h, 0.026 * h, 0.016 * h, 0.006 * h], 2))
            for j, a in enumerate(np.radians([35, 90, 145, 215, 270, 325]) + 0.15):   # stems fanning up and out of the top
                d = np.array([math.cos(a), math.sin(a), 0])
                lean = 0.6 if math.sin(a) > -0.5 else 0.25          # the front stems stay low and clear of the face
                base = d * 0.06 * h + np.array([0, 0, 0.52 * h])
                arm = [base, base + (d * 0.1 * lean + np.array([0, 0, 0.1])) * h + d * 0.04 * h, base + (d * 0.2 * lean + np.array([0, 0, 0.18])) * h + d * 0.08 * h,
                       base + (d * 0.26 * lean + np.array([0, 0, 0.24])) * h + d * 0.1 * h]
                self.limbs.append((arm, [0.03 * h, 0.022 * h, 0.012 * h, 0.005 * h], 2))
            self.leaves = []
        elif k == "mushroom":
            pts = np.array([[0, 0, 0.0], [0.02, 0, 0.25], [0.0, 0.02, 0.5], [-0.02, 0, 0.72]]) * h
            self.stalk = pts
            self._chain_shape(pts, [0.12 * h, 0.08 * h, 0.07 * h, 0.065 * h], "spine")
            cap = pts[-1] - np.array([0, 0, 0.02 * h])
            self.S.add(ellipsoid(cap + np.array([0, 0, 0.06 * h]), (0.38 * h, 0.38 * h, 0.17 * h)), 0.05 * h, "spine_02", 0.3 * h)
            self.S.cut(ellipsoid(cap - np.array([0, 0, 0.06 * h]), (0.34 * h, 0.34 * h, 0.08 * h)), 0.03 * h)
            self.S.add(cone(pts[-2], cap + np.array([0, 0, 0.08 * h]), 0.07 * h, 0.08 * h), 0.04 * h, "spine_02", 0.1 * h)   # stalk into the cap
            self.CAP = cap
            for j in range(self.E.get("tendrils", 0)):
                a = 2 * math.pi * j / self.E["tendrils"]
                d = np.array([math.cos(a), math.sin(a), 0])
                b0 = pts[1] + d * 0.08 * h
                arm = [b0, b0 + d * 0.25 * h + np.array([0, 0, 0.1 * h]), b0 + d * 0.5 * h + np.array([0, 0, -0.05 * h]), b0 + d * 0.65 * h + np.array([0, 0, -0.2 * h])]
                self.limbs.append((arm, [0.035 * h, 0.03 * h, 0.02 * h, 0.006 * h], 3))
        elif k == "limb":                                          # lying along -Y: the stump behind, the hand in front
            pts = np.array([[0, 0.45, 0.08], [0, 0.2, 0.09], [0, -0.05, 0.08], [0, -0.22, 0.07]]) * h
            self.stalk = pts
            self._chain_shape(pts, [0.09 * h, 0.075 * h, 0.06 * h, 0.07 * h], "spine")
            self.S.add(ellipsoid(pts[-1] + np.array([0, -0.06 * h, 0]), (0.09 * h, 0.08 * h, 0.04 * h)), 0.03 * h, "spine_02", 0.1 * h)
            for j in range(5):
                a = math.radians(-50 + 25 * j)
                d = np.array([math.sin(a), -math.cos(a), 0])
                b0 = pts[-1] + np.array([0, -0.1 * h, 0]) + d * 0.05 * h
                arm = [b0, b0 + d * 0.12 * h + np.array([0, 0, 0.03 * h]), b0 + d * 0.22 * h + np.array([0, 0, 0.0]), b0 + d * 0.28 * h + np.array([0, 0, -0.06 * h])]
                self.limbs.append((arm, [0.022 * h, 0.018 * h, 0.012 * h, 0.004 * h], 3))
        elif k == "sword":                                         # floating point-down, the hilt at the top
            pts = np.array([[0, 0, 0.12], [0, 0, 0.5], [0, 0, 0.85], [0, 0, 1.12]]) * h
            self.stalk = pts
        elif k == "rug":                                           # flat on the floor along Y
            pts = np.array([[0, y, 0.01] for y in np.linspace(0.75, -0.75, 6)]) * h
            self.stalk = pts

    def _chain_shape(self, pts, radii, prefix):
        for i in range(len(pts) - 1):
            self.S.add(cone(pts[i], pts[i + 1], radii[i], radii[i + 1]), 0.04 * self.h, f"{prefix}_{min(i, 3):02d}" if len(pts) > 5 else f"{prefix}_{i:02d}",
                       radii[i])

    def bones(self):
        B = []
        n = len(self.stalk) - 1
        for i in range(n):
            B.append((f"spine_{i:02d}", f"spine_{i - 1:02d}" if i else None, tuple(self.stalk[i]), tuple(self.stalk[i + 1]), (0, -1, 0), True))
        self.bone_of = lambda z: f"spine_{min(n - 1, max(0, int(np.searchsorted(self.stalk[:, 2], z)) - 1)):02d}"
        for j, (arm, rr, segs) in enumerate(self.limbs):
            P = K.smooth_path(arm, segs + 1)
            par = self.nearest_spine(arm[0], n)
            for i in range(segs):
                nm = f"branch_{j + 1}_{i + 1}"
                B.append((nm, par, tuple(P[i]), tuple(P[i + 1]), (0, 0, 1), True)); par = nm
        return B

    def nearest_spine(self, p, n):
        mids = (self.stalk[:-1] + self.stalk[1:]) / 2
        return f"spine_{int(np.argmin(np.linalg.norm(mids - p, axis=1))):02d}"

    def limb_shapes(self):
        n = len(self.stalk) - 1
        for j, (arm, rr, segs) in enumerate(self.limbs):
            P = K.smooth_path(arm, segs * 4 + 1)
            R = np.interp(np.linspace(0, 1, len(P)), np.linspace(0, 1, len(rr)), rr)
            for i in range(len(P) - 1):
                self.S.add(cone(P[i], P[i + 1], R[i], R[i + 1]), 0.3 * R[i], f"branch_{j + 1}_{min(segs, i // 4 + 1)}", 2 * R[i])

    def build(self, arm, mats):
        E, h, k = self.E, self.h, self.E["kind"]
        self.limb_shapes()
        if k in ("tree", "shrub", "mushroom", "limb"):
            lo = np.array([-0.9, -0.9, -0.01]) * h; hi = np.array([0.9, 0.9, 1.1]) * h
            V, Q = self.S.mesh(lo, hi, h * (0.008 if self.fast else 0.0032), band=8)
            V = V + K.vertex_normals(V, Q) * (0.004 * h * K.lumps(V / h, 30, 3, 5))[:, None]
            w = self.S.weights(V.astype(K.F), 0.12); tot = sum(w.values()) + 1e-12
            w = {b: v / tot for b, v in w.items()}
            mat = mats["bark"] if k in ("tree", "shrub") else mats["skin"]
            at = None
            if k == "mushroom":                                     # the cap's colour from height (mush_mat reads `cap`)
                at = {"cap": np.clip((V[:, 2] - (self.CAP[2] - 0.08 * h)) / (0.05 * h), 0, 1)}
            Part(f"{self.prefix}_Body").add((V, Q), mat, weights=w, attrs=at).object(arm)
            if k == "shrub":                                        # leaves in clumps on the stem and twig tips, touching the wood
                p = Part(f"{self.prefix}_Leaves")
                rng = np.random.default_rng(3)
                for j, (armp, rr, segs) in enumerate(self.limbs):
                    P = K.smooth_path(armp, 24)
                    arm_ = j < 2
                    for q in range(5 if arm_ else 12):
                        t = rng.uniform(0.6 if arm_ else 0.25, 1.0)
                        r = rng.uniform(0.045, 0.07) * h * (0.75 if arm_ else 1.0)
                        pos = P[int(round(t * 23))] + unit(rng.normal(size=3)) * r * 0.45
                        p.add(K.ball(pos, r, 10, squash=(1, 1, 0.75)), mats["leaves"], bone=f"branch_{j + 1}_{min(segs, int(t * segs) + 1)}")
                top = self.stalk[-1]
                for q in range(8):                                  # a cap of leaves over the top of the core
                    off = unit(rng.normal(size=3) * np.array([1, 1, 0.4]) + np.array([0, 0.25, 0.3])) * 0.08 * h
                    p.add(K.ball(top + off, rng.uniform(0.05, 0.07) * h, 10, squash=(1, 1, 0.75)), mats["leaves"], bone="spine_03")
                for a in np.radians(np.linspace(-20, 200, 9)):            # and round the shoulders of the core, clear of the face
                    d = np.array([math.cos(a), math.sin(a), 0.0])
                    c = self.S.trace(np.array([0, 0.01 * h, 0.5 * h]), d, 0.5 * h)
                    p.add(K.ball(c + d * 0.02 * h + np.array([0, 0, rng.uniform(-0.03, 0.03) * h]), rng.uniform(0.055, 0.075) * h, 10, squash=(1, 1, 0.8)),
                          mats["leaves"], bone="spine_02")
                p.object(arm)
            elif k == "tree":
                p = Part(f"{self.prefix}_Leaves")
                rng = np.random.default_rng(3)
                for c in self.leaves:
                    bn = self.nearest_spine(c, len(self.stalk) - 1)
                    for j, (armp, rr, segs) in enumerate(self.limbs):
                        if np.linalg.norm(armp[-1] - c) < 1e-6:
                            bn = f"branch_{j + 1}_{segs}"
                    sig = 0.07 * h if k == "tree" else 0.06 * h          # dense clumps hugging the branch tips
                    for q in range(40 if k == "tree" else 34):
                        off = rng.normal(0, sig, 3) * np.array([1, 1, 0.75])
                        pos = c + off * min(1.0, 2.2 * sig / (np.linalg.norm(off) + 1e-6))
                        p.add(K.ball(pos, rng.uniform(0.035, 0.065) * h, 10, squash=(1, 1, 0.7)), mats["leaves"], bone=bn)
                p.object(arm)
            if self.EYES:
                p = Part(f"{self.prefix}_Eyes")
                for c, look, er in self.EYES:
                    p.add(K.ball(c, er, 14), mats["eye"], bone="spine_01")
                p.object(arm)
        elif k == "sword":
            p = Part(f"{self.prefix}_Sword")
            st = self.stalk
            path = np.array([[0, 0, z] for z in np.linspace(0.86, 0.02, 24)]) * np.array([1, 1, h])
            rr = np.concatenate([np.full(18, 0.03), np.linspace(0.028, 0.002, 6)]) * h
            p.add(K.tube(path, rr, 8, up=(1.0, 0, 0), squash=0.15), mats["steel"], bone="spine_00")      # the blade, tapering to the point
            p.add(K.superbox((0.12 * h, 0.018 * h, 0.014 * h), K.frame(np.array([0, 0, 0.86 * h]), (0, 0, 1.0), (1.0, 0, 0)), e=0.4, n=10), mats["brass"], bone="spine_02")
            p.add(K.cyl(np.array([0, 0, 0.87 * h]), np.array([0, 0, 1.06 * h]), 0.016 * h, 14), mats["grip"], bone="spine_02")
            p.add(K.ball(np.array([0, 0, 1.09 * h]), 0.028 * h, 16), mats["brass"], bone="spine_02")
            p.object(arm, sharp=40)
        elif k == "rug":
            nu, nv = 40, 24
            G = np.zeros((nu, nv, 3)); wts = {}
            ys = np.linspace(0.75, -0.75, nu) * h
            for i, y in enumerate(ys):
                for j, x in enumerate(np.linspace(-0.5, 0.5, nv) * h):
                    G[i, j] = (x, y, 0.012 * h + 0.004 * h * math.sin(i * 0.9) * math.sin(j * 0.7))
            V, Fs = K.sheet(G, 0.008 * h)
            n = len(self.stalk) - 1
            seg = np.clip(((0.75 * h - V[:, 1]) / (1.5 * h) * n), 0, n - 1e-6)
            for b in range(n):
                wts[f"spine_{b:02d}"] = np.clip(1 - np.abs(seg - (b + 0.5)), 0, 1)
            tot = sum(wts.values()) + 1e-9
            wts = {b: v / tot for b, v in wts.items()}
            uu = np.concatenate([np.repeat(np.linspace(0, 1, nu), nv)] * 2); vv = np.concatenate([np.tile(np.linspace(0, 1, nv), nu)] * 2)
            p = Part(f"{self.prefix}_Rug").add((V, Fs), mats["rug"], weights=wts, attrs={"ru": uu[:len(V)], "rv": vv[:len(V)]})
            for end, y in ((0, 0.75 * h), (n - 1, -0.75 * h)):           # fringe
                for j in range(30):
                    x = (-0.48 + 0.96 * j / 29) * h
                    sgn = 1 if y > 0 else -1
                    p.add(K.tube(np.array([[x, y, 0.012 * h], [x, y + sgn * 0.04 * h, 0.008 * h]]), np.array([0.003, 0.002]) * h, 4), mats["fringe"],
                          bone=f"spine_{end:02d}")
            p.object(arm)


def rug_mat(name):
    m, nt, b = K._new(name); N = K.Nodes(nt)
    u_, v_ = N.attr("ru"), N.attr("rv")
    border = N.math("MAXIMUM", N.math("MAXIMUM", N.ramp(u_, [(0.06, (1, 1, 1)), (0.08, (0, 0, 0)), (0.92, (0, 0, 0)), (0.94, (1, 1, 1))]),
                                     N.ramp(v_, [(0.08, (1, 1, 1)), (0.1, (0, 0, 0)), (0.9, (0, 0, 0)), (0.92, (1, 1, 1))])), 0.0)
    med = N.ramp(N.math("SINE", N.math("MULTIPLY", N.math("ADD", u_, v_), 30.0)), [(0.3, (0, 0, 0)), (0.6, (1, 1, 1))])
    col = N.mix(med, (0.12, 0.008, 0.008), (0.2, 0.02, 0.015))
    col = N.mix(border, col, N.mix(med, (0.35, 0.22, 0.04), (0.015, 0.03, 0.12)))
    N.link(col, b.inputs["Base Color"])
    K._set(b, rough=0.9, sheen=0.6)
    wv = N.node("ShaderNodeTexWave"); wv.inputs["Scale"].default_value = 150.0
    N.link(N.rest(), wv.inputs["Vector"])
    N.link(N.bump(K._o(wv, "Factor", "Fac"), 0.3, 0.001), b.inputs["Normal"])
    return m


def mush_mat(name, stalk, cap):
    m, nt, b = K._new(name); N = K.Nodes(nt)
    P = N.rest()
    spots = N.ramp(N.noise(P, 8.0, 2.0, 0.5), [(0.6, (0, 0, 0)), (0.66, (1, 1, 1))])
    capc = N.mix(spots, cap, tuple(min(1.0, c * 2.5) for c in cap))
    col = N.mix(N.attr("cap"), stalk, capc)
    N.link(col, b.inputs["Base Color"])
    K._set(b, rough=0.55, sss=0.2)
    N.link(N.bump(N.noise(P, 40.0, 3.0, 0.6), 0.25, 0.002), b.inputs["Normal"])
    return m


def make(mid):
    E = PLANTS[mid]
    look = f"{mid.replace('-', ' ').capitalize()} (SRD 5.2.1), built in Blender: {E['look']}."

    def build(fast):
        pre = "".join(w[0].upper() for w in mid.split("-"))[:3]
        P = Plant(pre, E, fast)
        k = E["kind"]
        mats = {}
        if k in ("tree", "shrub"):
            mats = {"bark": bark_mat(f"{pre}_Bark", (0.12, 0.08, 0.05) if k == "tree" else (0.055, 0.038, 0.024)),
                    "leaves": K.cloth(f"{pre}_Leaves", (0.05, 0.13, 0.03)), "eye": K.glow(f"{pre}_Eye", (0.6, 0.8, 0.2), 2.0)}
        elif k == "mushroom":
            mats = {"skin": mush_mat(f"{pre}_Flesh", (0.45, 0.42, 0.36), E["cap"])}
        elif k == "limb":
            mats = {"skin": K.skin(f"{pre}_Skin", (0.07, 0.12, 0.05), wrinkles=1.0, blotch=1.0)}
        elif k == "sword":
            mats = {"steel": K.metal(f"{pre}_Steel", (0.62, 0.62, 0.64), 0.22, scratches=0.4), "brass": K.metal(f"{pre}_Brass", (0.6, 0.42, 0.15), 0.3),
                    "grip": K.leather(f"{pre}_Grip", (0.08, 0.04, 0.02))}
        elif k == "rug":
            mats = {"rug": rug_mat(f"{pre}_Weave"), "fringe": K.cloth(f"{pre}_Fringe", (0.6, 0.5, 0.35))}
        arm = K.armature(f"{pre}_Rig", P.bones())
        P.build(arm, mats)
        return arm
    return build, look
