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
    "kraken": dict(look="a kraken: a colossal squid-like horror 30 m long rearing from the sea floor: a huge ridged mantle with broad "
                        "fins, eight thick arms with pale suckers sprawling and curling round it, two great feeding tentacles raised "
                        "and ending in barbed clubs, a hooked black beak, vast yellow malevolent eyes",
                   size=14.0, kind="kraken", n=10, tl=1.05, tr=0.095, col=((0.075, 0.02, 0.03), (0.018, 0.005, 0.01), (0.5, 0.3, 0.28)),
                   eye=(0.95, 0.75, 0.1), tex=5.0),
    "aboleth": dict(look="an aboleth: a 6 m primeval eel-like fish lying on the floor, blue-green slimy skin glistening with mucus, "
                         "a blunt head with three red eyes stacked one above another on its front, a toothless mouth slit beneath, a "
                         "ragged fin along the back, pectoral fins and a tail fin, and four long tentacles from the sides of its head",
                    size=4.0, kind="aboleth", n=4, tl=1.15, tr=0.07, col=((0.07, 0.16, 0.17), (0.015, 0.04, 0.05), (0.42, 0.45, 0.32)),
                    eye=(0.95, 0.08, 0.04), mat="slime"),
    "roper": dict(look="a roper: a 2.7 m thick stalagmite-like cone of knobbly grey-brown rocky flesh on a ring of short stubby feet, "
                       "a single great yellow eye, a wide fanged maw below it, and six long sticky tendrils hanging and coiling on the floor",
                  size=2.7, kind="roper", n=6, tl=1.25, tr=0.022,
                  col=((0.2, 0.17, 0.13), (0.05, 0.042, 0.035), (0.22, 0.18, 0.13)), eye=(0.95, 0.7, 0.08), mat="stone", pebble=0.065),
    "otyugh": dict(look="an otyugh: a bloated 2.4 m round body of filthy mottled brown hide on three stumpy legs, a huge mouth of "
                        "jagged teeth, an eye stalk, and two long tentacles ending in spiked leafy pads",
                   size=2.4, kind="otyugh", n=2, tl=1.6, tr=0.05, col=((0.17, 0.12, 0.07), (0.05, 0.035, 0.02), (0.35, 0.3, 0.2)),
                   eye=(0.8, 0.7, 0.2)),
    "xorn": dict(look="a xorn: a 1.5 m wide barrel-bodied creature built on threes: pebbled stony grey-brown hide, a big round mouth "
                      "ringed with teeth on top of its body, three heavy-lidded eyes round the top, three thick arms ending in three black "
                      "talons and three short stout legs, arms and legs alternating round it", size=1.5, kind="xorn", n=6, tl=0.5, tr=0.07,
                 col=((0.24, 0.21, 0.17), (0.06, 0.055, 0.05), (0.4, 0.38, 0.34)), eye=(0.85, 0.6, 0.15), mat="stone", pebble=0.045),
    "cloaker": dict(look="a cloaker: a 2.4 m manta-like creature of black leathery hide spread like a cloak, a pale face-like underside "
                         "with red eyes and fangs, a whip tail", size=2.4, kind="cloaker", n=5, tl=0.6, tr=0.02,
                    col=((0.02, 0.02, 0.025), (0.008, 0.008, 0.01), (0.4, 0.37, 0.35)), eye=(0.9, 0.08, 0.04)),
    "darkmantle": dict(look="a darkmantle: a small squid-like cave predator with a black domed mantle that hangs like a stalactite, "
                            "a skirt of webbing between its tentacles", size=0.7, kind="darkmantle", n=8, tl=0.9, tr=0.05,
                       col=((0.03, 0.03, 0.035), (0.01, 0.01, 0.012), (0.2, 0.18, 0.2)), eye=(0.5, 0.05, 0.05)),
}


def vcyl(z0, z1, r0, r1, rnd):
    """A vertical round-edged cylinder from z0 to z1, radius r0 at the bottom to r1 at the top (a cone() is a capsule:
    its round end cap would dome the top)."""
    def f(P):
        z = P[:, 2]; t_ = np.clip((z - z0) / (z1 - z0), 0, 1)
        dr = np.linalg.norm(P[:, :2], axis=1) - (r0 + (r1 - r0) * t_ - rnd)
        dz = np.maximum(z0 - z, z - z1) + rnd
        return (np.sqrt(np.maximum(dr, 0) ** 2 + np.maximum(dz, 0) ** 2) + np.minimum(np.maximum(dr, dz), 0) - rnd).astype(K.F)
    return f


def tent_mat(name, top, dark, under, scale=1.0):
    """`scale`: pattern size (mottles, suckers) for a big creature, 1 = octopus-sized."""
    m, nt, b = K._new(name); N = K.Nodes(nt)
    P = N.rest()
    mott = N.ramp(N.noise(P, 6.0 / scale, 4.0, 0.6), [(0.35, (0, 0, 0)), (0.7, (1, 1, 1))])
    col = N.mix(mott, top, dark)
    vo = N.node("ShaderNodeTexVoronoi"); vo.inputs["Scale"].default_value = 40.0 / scale
    N.link(P, vo.inputs["Vector"])
    ring = N.ramp(K._o(vo, "Distance", "Distance"), [(0.12, (0, 0, 0)), (0.18, (1, 1, 1)), (0.3, (0, 0, 0))])
    und = N.attr("under")
    col = N.mix(und, col, under)
    col = N.mix(N.math("MULTIPLY", ring, und), col, tuple(c * 0.6 for c in under))
    N.link(col, b.inputs["Base Color"])
    K._set(b, rough=0.32, coat=0.5, sss=0.15)
    N.link(N.bump(N.math("ADD", N.noise(P, 30.0 / scale, 3.0, 0.6), N.math("MULTIPLY", ring, und)), 0.3, 0.004 * scale), b.inputs["Normal"])
    return m


def stone_mat(name, top, dark, under, scale=1.0):
    """Stony hide: each pebble (`peb` 0..1) its own shade between dark and top, mineral flecks, dark cracks (`crack`),
    the mouth's inside dark red (`mouth`), tendrils paler and wet (`under`)."""
    m, nt, b = K._new(name); N = K.Nodes(nt)
    P = N.rest()
    col = N.ramp(N.attr("peb"), [(0.0, dark), (0.5, tuple((a + c) / 2 for a, c in zip(top, dark))), (1.0, top)])
    mott = N.ramp(N.noise(P, 3.0 / scale, 4.0, 0.6), [(0.3, (0, 0, 0)), (0.75, (1, 1, 1))])
    col = N.mix(N.math("MULTIPLY", mott, 0.4), col, N.mix(1.0, col, (0.7, 0.72, 0.8), "MULTIPLY"))
    fleck = N.ramp(N.noise(P, 220.0 / scale, 2.0, 0.5), [(0.68, (0, 0, 0)), (0.72, (1, 1, 1))])
    col = N.mix(N.math("MULTIPLY", fleck, 0.5), col, tuple(min(1.0, c * 2.4 + 0.05) for c in top))
    col = N.mix(N.attr("crack"), col, tuple(c * 0.25 for c in dark))
    col = N.mix(N.attr("under"), col, under)
    col = N.mix(N.attr("mouth"), col, (0.06, 0.008, 0.01))
    col = N.grime(col, 0.45, dirt=tuple(c * 0.3 for c in dark))
    N.link(col, b.inputs["Base Color"])
    K._set(b, rough=0.78, coat=0.0, sss=0.0)
    N.link(N.bump(N.math("ADD", N.noise(P, 60.0 / scale, 4.0, 0.6), N.math("MULTIPLY", N.attr("crack"), 0.6)), 0.45, 0.004 * scale), b.inputs["Normal"])
    return m


def slime_mat(name, top, dark, belly, scale=1.0):
    """Slick, mucus-coated skin: dark mottles and paler wet streaks on top, a pale belly (`under`), the mouth dark (`mouth`);
    a glossy coat over everything."""
    m, nt, b = K._new(name); N = K.Nodes(nt)
    P = N.rest()
    mott = N.ramp(N.noise(P, 4.0 / scale, 4.0, 0.65), [(0.35, (0, 0, 0)), (0.7, (1, 1, 1))])
    col = N.mix(mott, top, dark)
    sp = N.node("ShaderNodeMapping"); sp.inputs["Scale"].default_value = (8.0 / scale, 1.2 / scale, 8.0 / scale); N.link(P, sp.inputs[0])
    streak = N.ramp(N.noise(sp.outputs[0], 1.0, 3.0, 0.5), [(0.55, (0, 0, 0)), (0.7, (1, 1, 1))])
    col = N.mix(N.math("MULTIPLY", streak, 0.5), col, tuple(min(1.0, c * 2.2 + 0.03) for c in top))
    col = N.mix(N.attr("under"), col, belly)
    col = N.mix(N.attr("mouth"), col, (0.05, 0.01, 0.015))
    N.link(col, b.inputs["Base Color"])
    K._set(b, rough=0.14, coat=1.0, sss=0.2)
    b.inputs["Coat Roughness"].default_value = 0.05
    N.link(N.bump(N.math("ADD", N.noise(P, 24.0 / scale, 4.0, 0.6), N.math("MULTIPLY", streak, 0.4)), 0.3, 0.004 * scale), b.inputs["Normal"])
    return m


class Tentacled:
    def __init__(self, prefix, E, fast=False):
        self.prefix, self.E, self.fast = prefix, E, fast
        self.u = u = E["size"]
        self.S = Shape(); self.EYES = []; self.tents = []
        self.XP = []; self.BITS = []; self.MOUTHS = []          # extra box points; (mesh, material key, bone) pieces; (centre, radius) of mouths
        self.DENSE = {}                                          # tent index -> (points, radii, segment of each): a smooth curve between the joints
        k = E["kind"]
        s = self.S
        if k == "octopus":
            self.C = np.array([0, 0.05 * u, 0.35 * u])
            s.add(ellipsoid(self.C + np.array([0, 0.25, 0.25]) * u, (0.28 * u, 0.4 * u, 0.32 * u)), 0.1 * u, "body", 0.3 * u)   # the mantle, tipped back
            s.add(ellipsoid(self.C, (0.24 * u, 0.24 * u, 0.2 * u)), 0.12 * u, "body", 0.3 * u)   # the head
            self._eyes([(sg, np.array([sg * 0.18, -0.12, 0.1]) * u, 0.07 * u) for sg in (1, -1)])
            self._ring(self.C - np.array([0, 0, 0.08 * u]), 0.16 * u, E["n"], 0.0)
        elif k == "kraken":                                        # a colossal squid rearing from the floor, its arms sprawled round it
            self.C = C = np.array([0, 0, 0.17 * u])
            s.add(ellipsoid(C, (0.16 * u, 0.15 * u, 0.14 * u)), 0.08 * u, "body", 0.3 * u)                       # the head
            mp = np.array([[0, 0.06, 0.2], [0, 0.2, 0.3], [0, 0.36, 0.45], [0, 0.5, 0.62], [0, 0.6, 0.78], [0, 0.65, 0.88]]) * u
            P = K.smooth_path(mp, 30)
            rr = np.interp(np.linspace(0, 1, 30), [0, 0.2, 0.5, 0.8, 1.0], [0.17, 0.25, 0.24, 0.15, 0.03]) * u
            s.add(chain(P, rr), 0.08 * u, "body", 0.4 * u)                                                     # the mantle
            fc = P[23]; ax = unit(P[26] - P[20])
            for sg in (1, -1):                                                                                  # the fins: broad, wrapped round the tip
                R_ = np.stack([np.array([1.0, 0, 0]), ax, unit(np.cross(np.array([1.0, 0, 0]), ax))], 1)
                s.add(ellipsoid(fc + np.array([sg * 0.14 * u, 0, 0]), (0.27 * u, 0.2 * u, 0.025 * u), R_), 0.05 * u, "body", 0.2 * u)
            self.XP += [P[-1] + np.array([0, 0, 0.05 * u]), fc + np.array([0.35 * u, 0, 0]), fc - np.array([0.35 * u, 0, 0])]
            for sg in (1, -1):                                                                                  # vast eyes
                q = s.trace(C + np.array([0, -0.02 * u, 0.04 * u]), np.array([sg * 1.0, -0.35, 0.25]), 0.5 * u)
                self._eye_at(q, unit(np.array([sg * 1.0, -0.45, 0.2])), 0.06 * u)
            # the beak in the middle of the arms
            bc = C + np.array([0, -0.15 * u, -0.05 * u])
            s.add(sphere(bc, 0.06 * u), 0.04 * u, "body", 0.2 * u)
            for up, ln in ((1.0, 0.13), (-1.0, 0.09)):
                b0 = bc + np.array([0, -0.04 * u, up * 0.025 * u])
                path = K.smooth_path(np.array([b0, b0 + np.array([0, -0.06 * u, up * 0.01 * u]), b0 + np.array([0, -ln * u, -up * 0.04 * u - 0.04 * u])]), 10)
                self.BITS.append((K.tube(path, np.linspace(0.04 * u, 0.004 * u, 10), 10, squash=0.7), "beak", "body"))
            # eight arms fanned forward and to the sides, two raised feeding tentacles with clubs
            for j, a in enumerate(np.radians(np.linspace(-115, 115, 8))):
                d = np.array([math.sin(a), -math.cos(a), 0.0])
                root = C + np.array([d[0] * 0.09 * u, -0.08 * u + d[1] * 0.06 * u, -0.06 * u])
                if j in (2, 5):                                                                                 # two arms reared up, coiling
                    sg = 1 if j == 5 else -1
                    ctrl = np.array([root, root + np.array([sg * 0.12, -0.3, 0.05]) * u, root + np.array([sg * 0.3, -0.5, 0.3]) * u,
                                     root + np.array([sg * 0.38, -0.5, 0.55]) * u, root + np.array([sg * 0.3, -0.38, 0.62]) * u,
                                     root + np.array([sg * 0.26, -0.33, 0.5]) * u])
                    self._limb(self._path(ctrl, 6), np.linspace(E["tr"], E["tr"] * 0.15, 7) * u)
                    continue
                self._tent(root, unit(d + np.array([0, 0, -0.25])), E["tl"] * u * (0.85 + 0.15 * math.cos(a)), E["tr"] * u, taper=0.9,
                           curl=1.0 + 0.5 * ((j % 3) - 1), smooth=True)
            for sg in (1, -1):
                root = C + np.array([sg * 0.04 * u, -0.12 * u, 0.0])
                ctrl = np.array([root, root + np.array([sg * 0.1, -0.25, 0.3]) * u, root + np.array([sg * 0.22, -0.32, 0.72]) * u,
                                 root + np.array([sg * 0.42, -0.28, 0.98]) * u, root + np.array([sg * 0.62, -0.4, 0.9]) * u,
                                 root + np.array([sg * 0.7, -0.55, 0.72]) * u])
                J = self._path(ctrl, 6)
                R = np.linspace(0.045, 0.028, 7) * u
                R[-2:] = np.array([0.065, 0.04]) * u                                                           # the club
                self._limb(J, R)
                jn = len(self.tents)
                cl = J[-2] + (J[-1] - J[-2]) * 0.3
                for k_ in range(7):                                                                              # barbs on the club
                    a = 2 * math.pi * k_ / 7
                    ax = unit(J[-1] - J[-2]); sd = unit(np.cross(ax, (0, 0, 1.0)))
                    nrm = sd * math.cos(a) + np.cross(ax, sd) * math.sin(a)
                    q = cl + ax * (k_ - 3) * 0.012 * u + nrm * 0.04 * u
                    self.BITS.append((K.tube(np.array([q, q + nrm * 0.05 * u - ax * 0.02 * u]), np.array([0.012, 0.001]) * u, 6), "beak", f"tent_{jn:02d}_06"))
        elif k == "aboleth":                                      # a massive eel-like fish lying on the floor, tentacles from its head
            self.C = C = np.array([0, -0.4 * u, 0.28 * u])
            sp = np.array([[0, -0.62, 0.27], [0, -0.42, 0.3], [0, -0.15, 0.31], [0.05, 0.15, 0.26], [-0.08, 0.45, 0.18], [0.0, 0.72, 0.12], [0.1, 0.95, 0.09]]) * u
            P = K.smooth_path(sp, 40)
            rr = np.interp(np.linspace(0, 1, 40), [0, 0.08, 0.25, 0.5, 0.8, 1.0], [0.1, 0.21, 0.21, 0.15, 0.08, 0.03]) * u
            body = chain(P, rr)
            yz = P[np.argsort(P[:, 1])]

            def deep(Pt, sx=0.85, sz=1.3):                     # a fish's section: deeper than wide
                zc = np.interp(Pt[:, 1], yz[:, 1], yz[:, 2]).astype(K.F)
                Q_ = Pt.copy(); Q_[:, 0] = Pt[:, 0] / sx; Q_[:, 2] = zc + (Pt[:, 2] - zc) / sz
                return body(Q_) * sx
            s.add(deep, 0.08 * u, "body", 0.4 * u)
            s.add(ellipsoid(np.array([0, -0.47, 0.29]) * u, (0.2 * u, 0.2 * u, 0.24 * u)), 0.1 * u, "body", 0.3 * u)      # blunt deep head
            s.add(ellipsoid(np.array([0, -0.44, 0.48]) * u, (0.09 * u, 0.15 * u, 0.07 * u)), 0.06 * u, "body", 0.2 * u)      # ridge the eyes sit in
            for i in range(5, 36):                                                                                            # ragged dorsal fin: one webbed sheet
                q = P[i] + np.array([0, 0, rr[i] * 1.2])
                hgt = (0.05 + 0.08 * math.sin(math.pi * (i - 5) / 31) + 0.025 * math.sin(i * 1.7)) * u
                s.add(ellipsoid(q + np.array([0, 0, hgt * 0.5]), (0.01 * u, 0.035 * u, hgt * 0.75)), 0.02 * u, "body", 0.1 * u)
            for sg in (1, -1):                                                                                                # tail fluke
                ca, sa = math.cos(math.radians(sg * 40)), math.sin(math.radians(sg * 40))
                R_ = np.array([[1.0, 0, 0], [0, ca, -sa], [0, sa, ca]])
                s.add(ellipsoid(P[-1] + np.array([0, 0.06 * u, sg * 0.06 * u]), (0.012 * u, 0.06 * u, 0.13 * u), R_), 0.03 * u, "body", 0.1 * u)
                s.add(ellipsoid(np.array([sg * 0.24, -0.2, 0.1]) * u, (0.14 * u, 0.09 * u, 0.014 * u)), 0.04 * u, "body", 0.1 * u)   # pectoral fins
            self.XP += [P[-1] + np.array([0, 0.15 * u, 0.15 * u]), P[0] - np.array([0, 0.1 * u, 0])]
            s.cut(ellipsoid(np.array([0, -0.665, 0.17]) * u, (0.13 * u, 0.05 * u, 0.02 * u)), 0.01 * u)                       # mouth slit
            self.MOUTHS.append((np.array([0, -0.64, 0.17]) * u, 0.1 * u))
            for i, el in enumerate((14, 34, 54)):                                                                             # three eyes stacked
                e_ = math.radians(el)
                q = s.trace(np.array([0, -0.4, 0.3]) * u, np.array([0, -math.cos(e_), math.sin(e_)]), 0.7 * u)
                self._eye_at(q, unit(np.array([0, -math.cos(e_) * 1.0, math.sin(e_) * 0.6])), 0.04 * u)
            for sg in (1, -1):                                                                                                # four tentacles from the head
                q = s.trace(np.array([0, -0.47, 0.4]) * u, np.array([sg, 0.1, 0.25]), 0.7 * u) - np.array([sg * 0.03 * u, 0, 0])
                ctrl = np.array([q, q + np.array([sg * 0.2, -0.05, 0.06]) * u, q + np.array([sg * 0.38, 0.12, 0.02]) * u,
                                 q + np.array([sg * 0.45, 0.38, -0.18]) * u, q + np.array([sg * 0.58, 0.62, -0.33]) * u, q + np.array([sg * 0.75, 0.72, -0.34]) * u,
                                 q + np.array([sg * 0.82, 0.62, -0.3]) * u])
                J = self._path(ctrl, 6)
                J[:, 2] = np.maximum(J[:, 2], 0.035 * u)
                self._limb(J, np.linspace(E["tr"], E["tr"] * 0.3, 7) * u)
                q = s.trace(np.array([0, -0.4, 0.14]) * u, np.array([sg, 0.0, -0.1]), 0.7 * u) - np.array([sg * 0.03 * u, 0, 0])
                self._tent(q, unit(np.array([sg * 1.0, -0.55, -0.15])), E["tl"] * u, E["tr"] * u * 0.9, taper=0.9, curl=0.9, smooth=True)
        elif k == "roper":                                         # a thick stalagmite on stubby feet: one eye, a maw, six tendrils
            self.C = C = np.array([0, 0, 0.5 * u])
            zz = np.linspace(0, 1.0, 11)
            rad = np.interp(zz, [0, 0.12, 0.45, 0.75, 0.92, 1.0], [0.3, 0.29, 0.23, 0.14, 0.07, 0.03]) * u
            ax = np.stack([0.01 * np.sin(zz * 7), 0.04 * zz ** 2, zz], 1) * u                    # leaning back a little
            s.add(chain(ax, rad), 0.1 * u, "body", 0.35 * u)
            rng = np.random.default_rng(4)
            for k_ in range(16):                                                                   # rocky knobs
                z_ = rng.uniform(0.08, 0.85); a = rng.uniform(0, 2 * math.pi)
                if z_ > 0.3 and z_ < 0.75 and abs(math.atan2(math.sin(a), -math.cos(a))) < 0.7:
                    continue                                                                       # keep the face clear
                r_ = float(np.interp(z_, zz, rad / u)) * u
                q = np.array([math.sin(a) * r_ * 0.9, -math.cos(a) * r_ * 0.9, z_ * u])
                s.add(ellipsoid(q, np.array([rng.uniform(0.05, 0.09), rng.uniform(0.05, 0.09), rng.uniform(0.06, 0.12)]) * u), 0.04 * u, "body", 0.2 * u)
            for z_ in (0.2, 0.36, 0.82):                                                           # drip-stone rings
                r_ = float(np.interp(z_, zz, rad / u)) * u
                s.add(torus(np.array([0, 0.04 * z_ ** 2 * u, z_ * u]), (0, 0, 1), r_ * 0.96, 0.025 * u), 0.03 * u, "body", 0.1 * u)
            for k_ in range(9):                                                                    # short stubby feet round the base
                a = 2 * math.pi * (k_ + 0.5) / 9
                q = np.array([math.sin(a) * 0.3 * u, -math.cos(a) * 0.3 * u, 0.035 * u])
                s.add(ellipsoid(q, (0.075 * u, 0.075 * u, 0.045 * u)), 0.04 * u, "body", 0.15 * u)
            # the maw: a wide fanged mouth across the front, the eye above it
            mz = 0.4 * u
            mq = s.trace(np.array([0, 0, mz]), np.array([0, -1.0, 0]), u)
            s.cut(ellipsoid(mq + np.array([0, 0.03 * u, 0]), (0.15 * u, 0.08 * u, 0.06 * u)), 0.02 * u)
            for up in (1, -1):                                                                     # lips
                arc = np.array([mq + np.array([x * 0.16 * u, 0.04 * u * (x * x) + 0.01 * u, up * 0.065 * u * math.sqrt(max(0.0, 1 - x * x)) + up * 0.01 * u]) for x in np.linspace(-1, 1, 9)])
                s.add(chain(arc, [0.025 * u] * 9), 0.02 * u, "body", 0.1 * u)
                for x in np.linspace(-0.8, 0.8, 8):
                    b0 = mq + np.array([x * 0.15 * u, 0.04 * u * x * x + 0.015 * u, up * 0.055 * u * math.sqrt(max(0.0, 1 - x * x))])
                    self.BITS.append((K.tube(np.array([b0, b0 - np.array([0, 0.01 * u, up * 0.05 * u])]), np.array([0.013, 0.001]) * u, 6), "teeth", "body"))
            self.MOUTHS.append((mq + np.array([0, 0.04 * u, 0]), 0.14 * u))
            eq = s.trace(np.array([0, 0, 0.63 * u]), np.array([0, -1.0, 0.1]), u)
            self._eye_at(eq, unit(np.array([0, -1.0, 0.15])), 0.075 * u)
            for j in range(E["n"]):
                a = 2 * math.pi * (j + 0.5) / E["n"]
                d = np.array([math.sin(a), -math.cos(a), 0])
                z_ = 0.6 + 0.05 * (j % 2)
                r_ = float(np.interp(z_, zz, rad / u)) * u
                root = np.array([d[0] * r_ * 0.85, d[1] * r_ * 0.85, z_ * u])
                if j in (0, E["n"] - 1):                                                           # the two front ones raised, coiling
                    sg = 1 if j == 0 else -1
                    ctrl = np.array([root, root + np.array([sg * 0.25, -0.12, 0.12]) * u, root + np.array([sg * 0.5, -0.3, 0.0]) * u,
                                     root + np.array([sg * 0.62, -0.45, -0.25]) * u, root + np.array([sg * 0.52, -0.58, -0.35]) * u,
                                     root + np.array([sg * 0.45, -0.5, -0.28]) * u])
                    J = self._path(ctrl, 6)
                    self._limb(J, np.linspace(E["tr"], E["tr"] * 0.35, 7) * u)
                else:
                    self._tent(root, unit(d + np.array([0, 0, 0.45])), E["tl"] * u, E["tr"] * u, taper=0.6, curl=1.2, smooth=True)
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
        elif k == "xorn":                                          # built on threes: arms and legs alternate round a wide barrel, the mouth on top
            self.C = C = np.array([0, 0, 0.5 * u])
            s.add(vcyl(0.12 * u, 0.7 * u, 0.42 * u, 0.38 * u, 0.1 * u), 0.12 * u, "body", 0.35 * u)   # the barrel
            s.add(ellipsoid(np.array([0, 0, 0.44 * u]), (0.46 * u, 0.46 * u, 0.24 * u)), 0.12 * u, "body", 0.35 * u)
            s.add(ellipsoid(np.array([0, 0, 0.66 * u]), (0.37 * u, 0.37 * u, 0.12 * u)), 0.08 * u, "body", 0.3 * u)
            s.add(ellipsoid(np.array([0, 0, 0.22 * u]), (0.38 * u, 0.38 * u, 0.12 * u)), 0.08 * u, "body", 0.3 * u)
            mc = np.array([0, 0, 0.77 * u])                                                        # the mouth: a wide crater ringed by a thick lip
            s.add(torus(mc, (0, 0, 1), 0.24 * u, 0.075 * u), 0.06 * u, "body", 0.2 * u)
            s.cut(ellipsoid(mc + np.array([0, 0, 0.06 * u]), (0.22 * u, 0.22 * u, 0.16 * u)), 0.03 * u)
            self.MOUTHS.append((mc + np.array([0, 0, -0.02 * u]), 0.24 * u))
            for ring, n_, rz, ln, lean in ((0.235, 16, 0.06, 0.13, 0.3), (0.17, 11, 0.0, 0.09, 0.8)):
                for k_ in range(n_):
                    a = 2 * math.pi * (k_ + 0.5 * (ring < 0.2)) / n_
                    rd = np.array([math.cos(a), math.sin(a), 0])
                    b0 = mc + rd * ring * u + np.array([0, 0, rz * u])
                    tip = b0 + unit(-rd * lean + np.array([0, 0, 1.0])) * ln * u
                    self.BITS.append((K.tube(np.array([b0, tip]), np.array([0.03, 0.003]) * u, 6), "teeth", "body"))
            for a in np.radians((0, 120, 240)):                                                    # three eyes between the arms, one to the front
                d = np.array([math.sin(a), -math.cos(a), 0.0])
                q = s.trace(np.array([0, 0, 0.62 * u]), d + np.array([0, 0, 0.3]), u)
                self._eye_at(q, unit(d + np.array([0, 0, 0.2])), 0.055 * u, lid=True)
            for j, a in enumerate(np.radians((60, 180, 300))):                                     # three arms
                d = np.array([math.sin(a), -math.cos(a), 0.0])
                Z = np.array([0, 0, 1.0])
                sd = unit(np.cross(d, Z))
                J = np.array([d * 0.34 * u + Z * 0.5 * u, d * 0.56 * u + Z * 0.6 * u, d * 0.74 * u + Z * 0.6 * u + sd * 0.04 * u,
                              d * 0.84 * u + Z * 0.42 * u + sd * 0.06 * u, d * 0.87 * u + Z * 0.31 * u + sd * 0.06 * u])
                self._limb(J, np.array([0.13, 0.11, 0.095, 0.08, 0.07]) * u)
                jn = len(self.tents)
                s.add(ellipsoid((J[1] + J[2]) / 2 + Z * 0.03 * u, (0.12 * u, 0.12 * u, 0.1 * u)), 0.04 * u, f"tent_{jn:02d}_02", 0.1 * u)   # upper-arm bulk
                s.add(ellipsoid(J[-1] - Z * 0.01 * u, (0.09 * u, 0.09 * u, 0.06 * u)), 0.03 * u, f"tent_{jn:02d}_04", 0.08 * u)                # the hand
                sd = unit(np.cross(d, Z))
                for k_ in (-1, 0, 1):                                                              # three talons
                    b0 = J[-1] + sd * k_ * 0.045 * u - Z * 0.04 * u + d * 0.03 * u
                    path = K.smooth_path(np.array([b0, b0 + (d * 0.6 + sd * k_ * 0.3 - Z) * 0.08 * u, b0 + (d * 1.1 + sd * k_ * 0.5 - Z * 0.9) * 0.14 * u]), 8)
                    self.BITS.append((K.tube(path, np.linspace(0.028, 0.003, 8) * u, 8), "claw", f"tent_{jn:02d}_04"))
            for j, a in enumerate(np.radians((0, 120, 240))):                                      # three short stout legs, under the eyes
                d = np.array([math.sin(a), -math.cos(a), 0.0])
                Z = np.array([0, 0, 1.0])
                J = np.array([d * 0.26 * u + Z * 0.22 * u, d * 0.42 * u + Z * 0.17 * u, d * 0.5 * u + Z * 0.07 * u, d * 0.55 * u + Z * 0.04 * u])
                self._limb(J, np.array([0.13, 0.11, 0.1, 0.09]) * u)
                jn = len(self.tents)
                s.add(ellipsoid(J[-1] + d * 0.03 * u - Z * 0.005 * u, (0.11 * u, 0.11 * u, 0.045 * u)), 0.03 * u, f"tent_{jn:02d}_03", 0.08 * u)   # foot pad
                sd = unit(np.cross(d, Z))
                for k_ in (-1, 0, 1):
                    b0 = J[-1] + d * 0.1 * u + sd * k_ * 0.05 * u
                    self.BITS.append((K.tube(K.smooth_path(np.array([b0, b0 + d * 0.03 * u - Z * 0.01 * u, b0 + d * 0.05 * u - Z * 0.035 * u]), 6),
                                             np.linspace(0.02, 0.003, 6) * u, 8), "claw", f"tent_{jn:02d}_03"))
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
            if j in self.DENSE:
                Pd, Rd, seg = self.DENSE[j]
                for i in range(len(Pd) - 1):
                    s.add(cone(Pd[i], Pd[i + 1], Rd[i], Rd[i + 1]), 0.3 * Rd[i], f"tent_{j + 1:02d}_{seg[i] + 1:02d}", 2 * Rd[i])
                s.add(sphere(root, R[0] * 1.15), 0.5 * R[0], "body", 3 * R[0])
                continue
            for i in range(len(P) - 1):
                s.add(cone(P[i], P[i + 1], R[i], R[i + 1]), 0.3 * R[i], f"tent_{j + 1:02d}_{i + 1:02d}", 2 * R[i])
            s.add(sphere(root, R[0] * 1.15), 0.5 * R[0], "body", 3 * R[0])
        if k in ("xorn", "roper", "aboleth", "kraken"):                # flat on the floor, nothing under it
            s.cut(K.below(0.0), 0.004 * u)

    def _eyes(self, spec, look=None):
        for sg, off, er in spec:
            c = self.C + off
            lk = unit(np.array(look if look is not None else (sg * 0.8, -0.6, 0.1)))
            self.S.add(sphere(c, er * 1.35), 0.5 * er, "body", 3 * er)                          # the bulge it sits in
            self.S.cut(sphere(c + lk * er * 0.7, er * 1.05), 0.2 * er)
            self.EYES.append((c + lk * er * 0.25, lk, er))

    def _eye_at(self, q, look, er, lid=False):
        """An eye sunk into the surface point q, looking along `look`; `lid`: a heavy brow over it."""
        lk = unit(look); c = q - lk * er * 0.35
        self.S.add(sphere(c, er * 1.35), 0.5 * er, "body", 3 * er)
        self.S.cut(sphere(c + lk * er * 0.7, er * 1.05), 0.2 * er)
        if lid:
            sd = unit(np.cross(lk, (0, 0, 1.0)) + 1e-9); up = unit(np.cross(sd, lk))
            self.S.add(cone(c + up * er * 1.0 - sd * er * 1.1 + lk * er * 0.4, c + up * er * 1.0 + sd * er * 1.1 + lk * er * 0.4, er * 0.45, er * 0.45), 0.3 * er, "body", 2 * er)
        self.EYES.append((c + lk * er * 0.25, lk, er))

    def _path(self, ctrl, segs):
        """segs + 1 joints evenly spaced along a smooth path through the control points."""
        P = K.smooth_path(np.asarray(ctrl, float), 200)
        L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
        return np.array([P[np.searchsorted(L, x).clip(0, len(P) - 1)] for x in np.linspace(0, L[-1], segs + 1)])

    def _limb(self, J, R, smooth=True):
        """A chain with given joints and radii (arms, legs, raised tentacles): one tent_<j> bone chain like any tentacle.
        `smooth`: the shape follows a curve through the joints (straight capsules between them read as a crane's jib)."""
        J = np.asarray(J, float); R = np.asarray(R, float)
        n = len(J) - 1
        if smooth and n >= 2:
            k = 4
            Pd = K.smooth_path(J, n * k + 1)
            Rd = np.interp(np.linspace(0, n, n * k + 1), np.arange(n + 1), R)
            self.DENSE[len(self.tents)] = (Pd, Rd, np.minimum(np.arange(n * k) // k, n - 1))
        self.tents.append((J[0].copy(), unit(J[1] - J[0]), J, R, n))

    def _ring(self, c, rad, n, phase, forward=False, droop=1.0, long=1.0):
        E, u = self.E, self.u
        for j in range(n):
            a = 2 * math.pi * (j + 0.5 + phase) / n
            d = np.array([math.sin(a), -math.cos(a), 0.0])
            if forward:
                d = unit(np.array([0, -1.0, 0]) * 1.2 + d * 0.5)
            self._tent(c + np.array([d[0], d[1], 0]) * rad, unit(d + np.array([0, 0, -0.5 * droop])), E["tl"] * u * long, E["tr"] * u)

    def _tent(self, root, d, L, r0, segs=6, taper=0.92, curl=1.0, smooth=False):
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
        if smooth:                                              # the shape follows every traced point, not just the joints
            Pd = K.smooth_path(P, len(P)); Rd = np.interp(np.linspace(0, 1, len(Pd)), np.linspace(0, 1, len(R)), R)
            self.DENSE[len(self.tents)] = (Pd, Rd, np.minimum(np.arange(len(Pd) - 1) * segs // (len(Pd) - 1), segs - 1))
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
        P = np.concatenate([J for _, _, J, _, _ in self.tents] + [self.C[None, :]] + [np.array(self.XP).reshape(-1, 3)])
        pad = 0.75 * self.u
        lo = np.minimum(P.min(0), self.C - pad) - 0.1 * self.u; hi = np.maximum(P.max(0), self.C + pad) + 0.1 * self.u
        lo[2] = -0.01
        return lo, hi

    def build(self, arm, M):
        u = self.u
        lo, hi = self.box()
        V, Q = self.S.mesh(lo, hi, u * (0.008 if self.fast else 0.003), band=8)
        V = V + K.vertex_normals(V, Q) * (0.006 * u * K.lumps(V / u, 18, 3, 5))[:, None]
        attrs = {}
        mouth = np.zeros(len(V))
        for c_, r_ in self.MOUTHS:
            mouth = np.maximum(mouth, sstep(r_, r_ * 0.75, np.linalg.norm(V - c_, axis=1)))
        if self.E.get("pebble"):                                    # pebbled hide: rounded stones with cracks between, as geometry
            cell = self.E["pebble"] * u
            Nn = K.vertex_normals(V, Q)
            f1, f2, v1 = K.worley((V / cell).astype(K.F), 7)
            peb = K._hash3(np.floor(V / cell - v1), 3)[:, 0]          # one shade per pebble (its feature point's cell)
            crack = sstep(0.14, 0.0, f2 - f1) * (1 - mouth)
            bump = np.sqrt(np.clip(1 - (f1 / 0.85) ** 2, 0, 1))
            V = V + Nn * ((0.22 * bump - 0.12 * crack) * cell * (1 - mouth))[:, None]
            attrs.update(peb=peb, crack=crack)
        Nn = K.vertex_normals(V, Q)
        w = self.S.weights(V.astype(K.F), 0.12); tot = sum(w.values()) + 1e-12
        w = {k_: v / tot for k_, v in w.items()}
        tentw = sum(v for k_, v in w.items() if k_.startswith("tent"))
        under = np.clip(sstep(0.1, -0.5, Nn[:, 2]) * tentw, 0, 1)
        if self.E.get("mat") == "slime":                          # a pale belly as well
            under = np.maximum(under, sstep(-0.2, -0.75, Nn[:, 2]) * (1 - tentw))
        if self.E.get("kind") == "roper":                         # the tendrils pale and sticky all round
            under = np.clip(tentw * 1.5, 0, 1)
        attrs.update(under=under, mouth=mouth)
        Part(f"{self.prefix}_Body").add((V, Q), M["skin"], weights=w, attrs=attrs).object(arm)
        if self.BITS:                                              # teeth, talons, the beak
            pb = Part(f"{self.prefix}_Bits")
            for VF, key, bone in self.BITS:
                pb.add(VF, M[key], bone=bone, attrs={"along": np.linspace(0, 1, len(VF[0]))})
            pb.object(arm, sharp=50)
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
        mat = {"stone": stone_mat, "slime": slime_mat}.get(E.get("mat"), tent_mat)
        M = {"skin": mat(f"{pre}_Skin", top, dark, under, scale=E.get("tex", 1.0)),
             "eye": K.eye(f"{pre}_Eye", E["eye"], white=tuple(c * 0.6 for c in E["eye"]), size=1.6),
             "teeth": K.flat(f"{pre}_Teeth", (0.4, 0.36, 0.26), 0.35), "claw": K.flat(f"{pre}_Claw", (0.025, 0.022, 0.02), 0.3),
             "beak": K.flat(f"{pre}_Beak", (0.02, 0.015, 0.012), 0.25)}
        arm = K.armature(f"{pre}_Rig", T.bones())
        T.build(arm, M)
        return arm
    return build, look
