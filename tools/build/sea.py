"""The SRD's swimmers as settings of tools/build/swimmer.py.

A recipe is two lines:   from sea import make;  build, LOOK = make("hunter-shark")
"""
import numpy as np
import kit as K
from kit import sstep, A
from swimmer import Swimmer, fish_mat

SHARK_W = ((0, 0.008), (0.12, 0.022), (0.35, 0.055), (0.6, 0.08), (0.82, 0.07), (0.95, 0.042), (1, 0.01))
SHARK_D = ((0, 0.01), (0.12, 0.03), (0.35, 0.07), (0.6, 0.095), (0.82, 0.08), (0.95, 0.045), (1, 0.012))


# a reef shark: slim, a long pointed snout, tall slender fins
REEF_W = ((0, 0.007), (0.12, 0.018), (0.35, 0.045), (0.6, 0.064), (0.82, 0.056), (0.95, 0.032), (1, 0.008))
REEF_D = ((0, 0.009), (0.12, 0.025), (0.35, 0.06), (0.6, 0.079), (0.82, 0.066), (0.95, 0.036), (1, 0.009))
# a giant (megalodon-like) shark: a deep barrel body, a short blunt snout, a thick tail stock
MEG_W = ((0, 0.01), (0.12, 0.03), (0.35, 0.075), (0.6, 0.105), (0.8, 0.1), (0.92, 0.078), (0.97, 0.055), (1, 0.024))
MEG_D = ((0, 0.012), (0.12, 0.04), (0.35, 0.09), (0.6, 0.12), (0.8, 0.11), (0.92, 0.08), (0.97, 0.052), (1, 0.022))


def _shark(L, back, belly, dorsal=0.14, width=SHARK_W, depth=SHARK_D, caudal=0.22, lobe=0.6, pectoral=0.17, mouth=1.0, teeth=13,
           eye=0.55, countershade=(0.25, -0.45), thick=0.012, tooth=1.0):
    return dict(length=L, path=((0, 1, 0.1), (0, 0.5, 0.105), (0, 0, 0.1)), width=width, depth=depth, mouth=mouth, mouth_at=0.94,
                teeth=teeth, gills=5, eyes_at=0.9, eye_size=eye, belly=countershade, tooth=tooth,
                fins=[dict(kind="caudal", at=0.02, size=caudal, lobe=lobe, thick=thick), dict(kind="dorsal", at=0.6, size=dorsal, sweep=0.7, thick=thick),
                      dict(kind="dorsal", at=0.3, size=0.04, sweep=0.6, thick=thick),
                      dict(kind="pectoral", at=0.73, size=pectoral, angle=28, sweep=0.65, thick=thick),
                      dict(kind="pelvic", at=0.38, size=0.06, angle=40, sweep=0.7, thick=thick), dict(kind="anal", at=0.27, size=0.04, sweep=0.7, thick=thick)]), (back, belly)


def fin_reach(Sw, V):
    """How far (x length) each vertex stands out beyond the body's own profile: 0 on the trunk, growing out along a fin."""
    from swimmer import prof
    C = Sw.curve[::2]; ar = Sw.arc[::2]; L = Sw.length
    out = np.empty(len(V))
    for i in range(0, len(V), 20000):
        d = ((V[i:i + 20000, None, :] - C[None, :, :]) ** 2).sum(-1)
        k = d.argmin(1)
        s_ = ar[k]
        body = np.maximum(prof(Sw.width, s_), prof(Sw.depth, s_)) * L
        out[i:i + 20000] = (np.sqrt(d[np.arange(len(k)), k]) - body) / L
    return out


SEA = {
    "reef-shark": ("a 1.9 m reef shark: slim and sleek, a long pointed snout, grey-bronze back, white belly, tall slender fins with "
                   "sharp black tips, rows of small teeth",
                   _shark(1.9, (0.07, 0.058, 0.04), (0.7, 0.7, 0.68), 0.15, REEF_W, REEF_D, caudal=0.23, lobe=0.55, pectoral=0.18, mouth=0.85,
                          teeth=11, eye=0.7, thick=0.009), "tips"),
    "hunter-shark": ("a 4.5 m hunter shark: a classic grey torpedo body with a crisp white belly line, a conical snout, a tall "
                     "triangular dorsal fin, a gaping toothed mouth",
                     _shark(4.5, (0.075, 0.08, 0.085), (0.74, 0.74, 0.72), 0.16, countershade=(0.02, -0.22)), "hunter"),
    "giant-shark": ("a 9 m giant megalodon-like shark: a massive deep barrel body, a short blunt snout over a huge gaping mouth of "
                    "serrated teeth, a tall crescent tail, broad fins, dark blue-grey hide criss-crossed with pale scars, white belly",
                    _shark(9.0, (0.022, 0.03, 0.04), (0.68, 0.68, 0.66), 0.15, MEG_W, MEG_D, caudal=0.25, lobe=0.92, pectoral=0.2,
                           mouth=1.35, teeth=15, eye=0.38, countershade=(0.0, -0.4), thick=0.016, tooth=1.5), "scars"),
    "killer-whale": ("a 7.5 m orca: glossy black back, white belly and eye patch, grey saddle, a tall dorsal fin, broad paddle flippers",
                     (dict(length=7.5, path=((0, 1, 0.12), (0, 0.5, 0.125), (0, 0, 0.11)),
                           width=((0, 0.01), (0.1, 0.02), (0.35, 0.07), (0.6, 0.11), (0.85, 0.1), (0.97, 0.06), (1, 0.025)),
                           depth=((0, 0.012), (0.1, 0.028), (0.35, 0.085), (0.6, 0.12), (0.85, 0.1), (0.97, 0.055), (1, 0.025)),
                           mouth=0.7, mouth_at=0.96, teeth=10, eyes_at=0.88, eye_size=0.35, belly=(-0.35, -0.7),
                           fins=[dict(kind="flukes", at=0.03, size=0.14, sweep=0.55, thick=0.008), dict(kind="dorsal", at=0.55, size=0.22, sweep=0.12, thick=0.01),
                                 dict(kind="pectoral", at=0.76, size=0.11, angle=35, sweep=0.45, thick=0.012)]),
                      ((0.008, 0.008, 0.01), (0.8, 0.8, 0.78))), "orca"),
    "piranha": ("a piranha: a deep-bodied silver fish with a red-orange belly and throat, a blunt jaw of triangular teeth",
                (dict(length=0.35, path=((0, 1, 0.22), (0, 0, 0.22)),
                      width=((0, 0.01), (0.15, 0.02), (0.5, 0.075), (0.85, 0.06), (1, 0.02)),
                      depth=((0, 0.02), (0.15, 0.05), (0.5, 0.2), (0.8, 0.17), (1, 0.05)), mouth=1.3, mouth_at=0.96, teeth=9,
                      eyes_at=0.86, eye_size=2.2, eye_side=0.95,
                      fins=[dict(kind="caudal", at=0.02, size=0.2, lobe=1.0), dict(kind="dorsal", at=0.45, size=0.1, sweep=0.5),
                            dict(kind="anal", at=0.35, size=0.12, sweep=0.4), dict(kind="pectoral", at=0.75, size=0.08, angle=20)]),
                 ((0.25, 0.27, 0.28), (0.45, 0.06, 0.02))), "piranha"),
    "seahorse": ("a seahorse: an armoured little yellow-orange body in ridged rings, a horse-like head with a tube snout, a "
                 "coiled tail, a fluttering back fin",
                 (dict(length=0.2, path=((0, 0.06, 0.14), (0, 0.13, 0.06), (0, 0.19, 0.13), (0, 0.13, 0.27), (0, 0.06, 0.42), (0, 0.05, 0.6),
                                         (0, 0.01, 0.74), (0, -0.07, 0.79), (0, -0.27, 0.73)),
                       width=((0, 0.008), (0.3, 0.02), (0.5, 0.06), (0.66, 0.05), (0.76, 0.03), (0.82, 0.045), (0.88, 0.016), (1, 0.014)),
                       depth=((0, 0.008), (0.3, 0.025), (0.5, 0.085), (0.66, 0.06), (0.76, 0.035), (0.82, 0.055), (0.88, 0.018), (1, 0.016)),
                       eyes_at=0.83, eye_size=2.2, segments=10,
                       fins=[dict(kind="dorsal", at=0.55, size=0.08, sweep=0.0, thick=0.004)]),
                  ((0.45, 0.25, 0.03), (0.6, 0.45, 0.15))), "rings"),
    "giant-seahorse": ("a 3 m giant seahorse mount: armoured ridged rings in sea-green and gold, a horse-like head with a tube "
                       "snout and a crest of spines, a coiled tail",
                       (dict(length=3.0, path=((0, 0.06, 0.14), (0, 0.13, 0.06), (0, 0.19, 0.13), (0, 0.13, 0.27), (0, 0.06, 0.42), (0, 0.05, 0.6),
                                               (0, 0.01, 0.74), (0, -0.07, 0.79), (0, -0.27, 0.73)),
                             width=((0, 0.008), (0.3, 0.02), (0.5, 0.06), (0.66, 0.05), (0.76, 0.03), (0.82, 0.045), (0.88, 0.016), (1, 0.014)),
                             depth=((0, 0.008), (0.3, 0.025), (0.5, 0.085), (0.66, 0.06), (0.76, 0.035), (0.82, 0.055), (0.88, 0.018), (1, 0.016)),
                             eyes_at=0.83, eye_size=2.0, segments=10,
                             fins=[dict(kind="dorsal", at=0.55, size=0.08, sweep=0.0, thick=0.004), dict(kind="dorsal", at=0.83, size=0.04, sweep=0.5, thick=0.004)]),
                        ((0.05, 0.2, 0.14), (0.45, 0.35, 0.08))), "rings"),
    "plesiosaurus": ("a 6 m plesiosaurus: a broad flat body with four long paddle flippers, a long snaking neck, a small head with "
                     "needle teeth, mottled grey-green back and pale belly",
                     (dict(length=6.0, path=((0, 1, 0.08), (0, 0.65, 0.1), (0, 0.4, 0.1), (0, 0.22, 0.17), (0, 0.08, 0.3), (0, -0.02, 0.34)),
                           width=((0, 0.008), (0.15, 0.025), (0.3, 0.075), (0.42, 0.09), (0.52, 0.06), (0.6, 0.028), (0.9, 0.02), (0.95, 0.03), (1, 0.01)),
                           depth=((0, 0.008), (0.15, 0.02), (0.3, 0.055), (0.42, 0.065), (0.52, 0.045), (0.6, 0.025), (0.9, 0.02), (0.95, 0.025), (1, 0.01)),
                           mouth=0.8, mouth_at=0.975, teeth=10, eyes_at=0.95, eye_size=0.5, segments=12,
                           fins=[dict(kind="flipper", at=0.47, size=0.22, angle=10, sweep=0.45, thick=0.008),
                                 dict(kind="flipper", at=0.27, size=0.18, angle=10, sweep=0.55, thick=0.008)]),
                      ((0.07, 0.09, 0.07), (0.55, 0.55, 0.5))), "mottle"),
    "archelon": ("a 4.5 m archelon: a giant prehistoric sea turtle with a ridged leathery dark shell, huge front flippers, a hooked "
                 "beak on a thick head",
                 (dict(length=4.5, path=((0, 1, 0.11), (0, 0.5, 0.13), (0, 0.1, 0.13), (0, -0.02, 0.12)),
                       width=((0, 0.01), (0.12, 0.03), (0.3, 0.12), (0.7, 0.12), (0.82, 0.05), (0.88, 0.04), (0.95, 0.05), (1, 0.015)),
                       depth=((0, 0.01), (0.12, 0.025), (0.3, 0.07), (0.7, 0.07), (0.82, 0.04), (0.88, 0.035), (0.95, 0.04), (1, 0.015)),
                       shell=(0.5, 0.33, 0.3, 0.1), mouth=0.6, mouth_at=0.97, eyes_at=0.92, eye_size=0.5,
                       fins=[dict(kind="flipper", at=0.7, size=0.42, angle=5, sweep=0.35, thick=0.012),
                             dict(kind="flipper", at=0.28, size=0.17, angle=10, sweep=0.6, thick=0.01)]),
                  ((0.07, 0.07, 0.06), (0.45, 0.42, 0.35))), "shell"),
}
SHARK_SKIN = {"tips", "hunter", "scars"}      # sharkskin: matte (dermal denticles), not the silver sheen of a fish


def make(mid):
    look_s, (kw, (back, belly)), pat = SEA[mid]
    look = f"{mid.replace('-', ' ').capitalize()} (SRD 5.2.1), built in Blender: {look_s}."

    def build(fast):
        pre = "".join(w[0].upper() for w in mid.split("-"))[:3]
        Sw = Swimmer(pre, fast=fast, **kw)
        L = Sw.length

        def pattern(V, N):
            s = Sw.s_of(V)
            if pat == "orca":                                     # eye patch, white flank sweep, grey saddle
                eye = sstep(0.03, 0.0, np.abs(s - 0.86) - 0.04) * sstep(-0.1, 0.4, N[:, 2]) * sstep(0.3, 0.6, np.abs(N[:, 0]))
                flank = sstep(0.03, 0.0, np.abs(s - 0.4) - 0.08) * sstep(0.2, -0.3, N[:, 2]) * sstep(0.4, 0.7, np.abs(N[:, 0]))
                return np.maximum(eye, flank)
            if pat == "tips":                                     # black fin tips: the outer third of each fin
                return sstep(0.045, 0.065, fin_reach(Sw, V))
            if pat == "hunter":                                   # a darker trailing edge on the fins, nothing else
                return 0.6 * sstep(0.07, 0.11, fin_reach(Sw, V))
            if pat == "scars":                                    # pale scratches over the back and flanks, in a few patches
                top = sstep(-0.3, 0.2, N[:, 2]) * sstep(0.02, 0.0, fin_reach(Sw, V))
                Vs = V / L * np.array([0.35, 1.0, 1.0])               # two sets of thin curving scratches
                line = np.maximum(sstep(0.08, 0.03, np.abs(K.lumps(Vs, 20, 5, 3))), sstep(0.08, 0.03, np.abs(K.lumps(Vs, 26, 17, 3))))
                dash = sstep(-0.3, -0.05, K.lumps(V / L, 30, 13, 2))        # broken into slashes
                return 0.85 * line * top * dash
            if pat == "rings":
                return 0.6 * sstep(0.6, 0.9, np.sin(s * 160.0))
            if pat == "shell":
                c, hl, hw, hh = kw["shell"]
                return sstep(0.6, 0.9, N[:, 2]) * sstep(hl * 1.05, hl * 0.8, np.abs(s - c))
            return np.zeros(len(V))
        acc = {"orca": (0.85, 0.85, 0.83), "tips": (0.008, 0.008, 0.008), "hunter": (0.03, 0.032, 0.035), "scars": (0.3, 0.32, 0.33), "rings": tuple(c * 1.4 for c in back), "shell": (0.12, 0.1, 0.07)}.get(pat, (0.5, 0.5, 0.5))
        M = {"skin": fish_mat(f"{pre}_Skin", back, belly, accent=acc, scales=(400.0 / L) if pat in ("piranha",) else 0.0,
                              spots=0.6 if pat == "mottle" else 0.0, rough=0.62 if pat in SHARK_SKIN else 0.42,
                              coat=0.0 if pat in SHARK_SKIN else 0.12),
             "eye": K.eye(f"{pre}_Eye", (0.02, 0.02, 0.02), white=(0.03, 0.03, 0.03), size=1.0) if pat not in ("piranha", "rings") else K.eye(f"{pre}_Eye", (0.6, 0.4, 0.05)),
             "teeth": K.flat(f"{pre}_Teeth", (0.8, 0.78, 0.7), 0.3, coat=0.3)}
        arm = K.armature(f"{pre}_Rig", Sw.bones())
        Sw.build(arm, M, pattern=pattern)
        return arm
    return build, look
