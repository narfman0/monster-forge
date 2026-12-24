"""The SRD's reptiles and amphibians as settings of tools/build/sprawler.py.

A recipe is two lines:   from reptiles import make;  build, LOOK = make("crocodile")
"""
import numpy as np
import kit as K
from kit import sstep
from sprawler import Sprawler
from dragon import scale_mat

CROC_W = ((0, 0.006), (0.2, 0.03), (0.38, 0.065), (0.55, 0.075), (0.68, 0.06), (0.76, 0.04), (0.8, 0.045), (0.9, 0.028), (1, 0.014))
CROC_D = ((0, 0.01), (0.2, 0.03), (0.38, 0.045), (0.55, 0.05), (0.68, 0.04), (0.76, 0.03), (0.8, 0.03), (0.9, 0.014), (1, 0.008))
LIZ_W = ((0, 0.005), (0.25, 0.024), (0.42, 0.065), (0.58, 0.07), (0.7, 0.05), (0.78, 0.032), (0.84, 0.042), (0.94, 0.024), (1, 0.007))
LIZ_D = ((0, 0.004), (0.25, 0.018), (0.42, 0.04), (0.58, 0.042), (0.7, 0.032), (0.78, 0.022), (0.84, 0.028), (0.94, 0.016), (1, 0.006))
BAS_W = ((0, 0.008), (0.1, 0.032), (0.25, 0.08), (0.4, 0.1), (0.6, 0.098), (0.7, 0.075), (0.75, 0.058), (0.8, 0.06), (0.88, 0.056),
         (0.95, 0.044), (1, 0.024))
BAS_D = ((0, 0.01), (0.1, 0.03), (0.25, 0.065), (0.4, 0.078), (0.6, 0.074), (0.7, 0.058), (0.75, 0.045), (0.8, 0.048), (0.88, 0.042),
         (0.95, 0.03), (1, 0.016))
FROG_W = ((0, 0.04), (0.1, 0.14), (0.35, 0.22), (0.6, 0.21), (0.78, 0.2), (0.9, 0.17), (1, 0.06))
FROG_D = ((0, 0.04), (0.1, 0.11), (0.35, 0.16), (0.6, 0.15), (0.78, 0.12), (0.9, 0.1), (1, 0.04))


def _croc(L):
    return dict(length=L, path=((0, 1, 0.06), (0, 0.5, 0.075), (0, 0, 0.065)), width=CROC_W, depth=CROC_D, s_hip=0.42, s_sh=0.6,
                s_neck=0.68, s_head=0.78, leg_len=0.13, leg_r=0.024, eyes_at=0.84, eye_size=0.45, eye_side=0.45, mouth=1.6, mouth_at=0.9,
                teeth=16, ridges=1.0, tail_bones=7)


def _frog(L, warts=False):
    return dict(length=L, path=((0, 0.5, 0.26), (0, 0.0, 0.33), (0, -0.5, 0.3)), width=FROG_W, depth=FROG_D, s_hip=0.12, s_sh=0.66,
                s_neck=0.76, s_head=0.8, legs="frog", leg_len=0.6, leg_r=0.05, feet=1.5, toes=4, tail_bones=1,
                eyes_at=0.86, eye_size=4.0, eye_side=0.75, mouth=1.4, mouth_at=0.95, ridges=0.0)


REPTILES = {
    "crocodile": ("a 4 m crocodile: a long low armoured body of olive-brown ridged scales, rows of scutes down the back, a long "
                  "toothy snout, sprawling short legs, a heavy tail", _croc(4.0), ((0.06, 0.065, 0.03), (0.015, 0.017, 0.01), (0.35, 0.33, 0.2)), "bands"),
    "giant-crocodile": ("a 15 m giant crocodile: an immense low body of dark ridged armour, a huge long jaw of jagged teeth, "
                        "sprawling legs, a massive tail", _croc(15.0), ((0.04, 0.045, 0.028), (0.01, 0.012, 0.008), (0.28, 0.27, 0.17)), "bands"),
    "lizard": ("a small green-brown lizard with a pointed head, splayed legs, a long tapering tail",
               dict(length=0.3, path=((0.02, 1, 0.025), (-0.03, 0.6, 0.03), (0, 0, 0.035)), width=LIZ_W, depth=LIZ_D, s_hip=0.45, s_sh=0.66,
                    s_neck=0.74, s_head=0.8, leg_len=0.14, leg_r=0.018, eyes_at=0.88, eye_size=1.1, mouth=0.8, mouth_at=0.95, tail_bones=6),
               ((0.07, 0.09, 0.03), (0.02, 0.025, 0.01), (0.35, 0.36, 0.2)), "dorsal"),
    "giant-lizard": ("a 3 m monitor lizard: a long muscular body of grey-brown beaded scales with pale speckles, strong clawed "
                     "legs, a long tail",
                     dict(length=3.0, path=((0.04, 1, 0.07), (-0.04, 0.6, 0.08), (0, 0, 0.1)), width=LIZ_W, depth=LIZ_D, s_hip=0.45, s_sh=0.66,
                          s_neck=0.72, s_head=0.8, leg_len=0.16, leg_r=0.019, eyes_at=0.88, eye_size=0.6, mouth=0.8, mouth_at=0.95, tail_bones=6),
                     ((0.07, 0.06, 0.045), (0.018, 0.016, 0.012), (0.4, 0.37, 0.3)), "speckle"),
    "frog": ("a small green frog with a wide mouth, bulging golden eyes, a pale throat, folded hind legs", _frog(0.08),
             ((0.05, 0.13, 0.025), (0.012, 0.035, 0.008), (0.55, 0.55, 0.35)), "speckle"),
    "giant-frog": ("a frog as big as a pony: slick mottled green-brown skin, a wide mouth, bulging eyes, a pale belly, powerful "
                   "folded hind legs", _frog(1.2), ((0.04, 0.085, 0.025), (0.01, 0.02, 0.007), (0.5, 0.5, 0.32)), "speckle"),
    "basilisk": ("a basilisk: a squat 2.4 m eight-legged reptile on four pairs of sprawling clawed legs, dull brown-green armoured "
                 "scales with dark blotches, a crest of spines down its back, a heavy lizard head under bony brows with glowing "
                 "green petrifying eyes, a toothy mouth, a short thick tail",
                 dict(length=2.4, path=((0, 1, 0.08), (0, 0.55, 0.115), (0, 0.2, 0.118), (0, 0, 0.13)), width=BAS_W, depth=BAS_D, s_hip=0.27,
                      s_sh=0.66, s_neck=0.72, s_head=0.8, pairs=4, fan=0.35, leg_len=0.2, leg_r=0.03, feet=0.65, toes=4, tail_bones=5,
                      eyes_at=0.885, eye_size=0.85, eye_side=0.62, mouth=1.15, mouth_at=0.935, teeth=11, ridges=0.8, spines=2.2, brows=1.1, fangs=1.0),
                 ((0.075, 0.08, 0.035), (0.016, 0.019, 0.009), (0.36, 0.33, 0.19)), "blotch"),
    "giant-toad": ("a toad the size of a horse: warty dull brown-olive skin, a huge wide mouth, heavy-lidded golden eyes, a pale "
                   "warty belly", _frog(1.7), ((0.06, 0.05, 0.025), (0.016, 0.013, 0.007), (0.45, 0.4, 0.26)), "warts"),
}
GLOW_EYES = {"basilisk"}                 # its petrifying gaze: emissive green
FINE_SCALES = {"basilisk": 0.5}          # pebbled domed scales at this x the usual size (scale_mat's flat plates read as facets)


def fine_scale_mat(name, base, dark, pale, size=0.5, rough=0.5, scale=1.0):
    """dragon.scale_mat's attribute convention (tone 0 pale .. 0.5 base .. 1 dark, belly, bare) with small domed scales: each
    cell bulges to a rounded crown with a thin groove between, faint per-scale tint, a fine noise grain over the top."""
    m, nt, b = K._new(name); N = K.Nodes(nt)
    P = N.rest()
    dens = 38.0 / (size * scale)
    vo = N.voronoi(P, dens, "DISTANCE_TO_EDGE"); cell = N.voronoi(P, dens, "F1")
    dist = vo.outputs["Distance"]
    col = N.ramp(N.attr("tone"), [(0.0, pale), (0.5, base), (1.0, dark)])
    tint = N.ramp(K._o(cell, "Color"), [(0.0, (0, 0, 0)), (1.0, (1, 1, 1))])
    col = N.mix(N.math("MULTIPLY", tint, 0.12), col, N.mix(1.0, col, (1.25, 1.25, 1.25), "MULTIPLY"))
    crown = N.ramp(dist, [(0.0, (0, 0, 0)), (0.07, (0.45, 0.45, 0.45)), (0.18, (0.8, 0.8, 0.8)), (0.32, (0.96, 0.96, 0.96)), (0.5, (1, 1, 1))])
    sep = N.node("ShaderNodeSeparateXYZ"); N.link(P, sep.inputs[0])
    plates_raw = N.math("SINE", N.math("MULTIPLY", sep.outputs["Y"], 52.0 / scale))
    plate_edge = N.ramp(plates_raw, [(0.85, (1, 1, 1)), (0.95, (0, 0, 0))])
    belly = N.attr("belly")
    col = N.mix(belly, col, N.mix(plate_edge, (pale[0] * 0.55, pale[1] * 0.55, pale[2] * 0.55), pale))
    groove = N.ramp(dist, [(0.0, (0, 0, 0)), (0.06, (1, 1, 1))])
    col = N.mix(N.math("MULTIPLY", N.math("SUBTRACT", 1.0, groove), N.math("SUBTRACT", 1.0, belly)), col, N.mix(1.0, col, (0.5, 0.48, 0.46), "MULTIPLY"))
    col = N.mix(N.attr("bare"), col, (0.05, 0.02, 0.02))
    col = N.grime(col, 0.3, dirt=tuple(c * 0.25 for c in base))
    N.link(col, b.inputs["Base Color"])
    K._set(b, metal=0.0, rough=rough)
    grain = N.noise(P, dens * 6.0, 2.0, 0.5)
    h = N.math("ADD", N.math("MULTIPLY", crown, N.math("SUBTRACT", 1.0, belly)), N.math("MULTIPLY", plate_edge, belly))
    h = N.math("ADD", h, N.math("MULTIPLY", grain, 0.12))
    N.link(N.bump(h, 0.45, 0.0025 * scale * size * 2), b.inputs["Normal"])
    b.inputs["Coat Weight"].default_value = 0.2
    return m


def make(mid):
    look_s, kw, (base, dark, pale), pat = REPTILES[mid]
    look = f"{mid.replace('-', ' ').capitalize()} (SRD 5.2.1), built in Blender: {look_s}."

    def build(fast):
        pre = "".join(w[0].upper() for w in mid.split("-"))[:3]
        Sp = Sprawler(pre, fast=fast, **kw)

        def pattern(V, N):
            s = Sp.s_of(V)
            top = sstep(-0.1, 0.5, N[:, 2])
            if pat == "bands":
                return top * sstep(0.3, 0.8, np.sin(s * 70.0)) * 0.8
            if pat == "dorsal":
                return top * sstep(0.6, 0.9, N[:, 2]) * 0.7
            if pat == "blotch":                                   # irregular dark blotches over the back and flanks
                return top * (0.75 * sstep(0.15, 0.45, K.lumps(V / Sp.length, 14, 7, 4)) - 0.3 * sstep(0.6, 0.8, K.lumps(V / Sp.length, 60, 3, 4)))
            if pat in ("speckle", "warts"):
                return -0.5 * sstep(0.55, 0.75, K.lumps(V / Sp.length, 25, 3, 5)) * top
            return np.zeros(len(V))
        warts = pat == "warts"
        skin = (fine_scale_mat(f"{pre}_Skin", base, dark, pale, size=FINE_SCALES[mid], rough=0.5, scale=Sp.length) if mid in FINE_SCALES else
                scale_mat(f"{pre}_Skin", base, dark, pale, size=1.0 if kw.get("legs", "sprawl") == "sprawl" else 0.35,
                          metal=0.0, rough=0.5 if kw.get("legs", "sprawl") == "sprawl" else (0.45 if warts else 0.2), scale=Sp.length))
        M = {"skin": skin,
             "eye": K.glow(f"{pre}_Eye", (0.3, 1.0, 0.2), 7.0, base=(0.05, 0.3, 0.04)) if mid in GLOW_EYES else
                    K.eye(f"{pre}_Eye", (0.7, 0.55, 0.08), white=(0.45, 0.35, 0.05), size=1.6),
             "teeth": K.flat(f"{pre}_Teeth", (0.75, 0.7, 0.55), 0.35)}
        arm = K.armature(f"{pre}_Rig", Sp.bones())
        Sp.build(arm, M, pattern=pattern)
        return arm
    return build, look
