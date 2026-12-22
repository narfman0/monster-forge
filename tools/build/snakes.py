"""The SRD's snakes and worms as settings of tools/build/serpent.py.

A recipe is two lines:   from snakes import make;  build, LOOK = make("constrictor-snake")
"""
import numpy as np
import kit as K
from kit import sstep
from serpent import Serpent
from dragon import scale_mat

SNAKES = {
    "venomous-snake": dict(look="a 1 m pit viper: a broad triangular head, olive-brown with dark-edged diamond blotches down the "
                                "back, pale belly, slit amber eyes, long fangs",
                           s=dict(length=1.0, girth=0.022, head="viper", segments=14, eye_size=0.7), col=((0.16, 0.13, 0.06), (0.03, 0.025, 0.015), (0.5, 0.45, 0.32)),
                           pattern="diamonds", eye=(0.75, 0.5, 0.05)),
    "giant-venomous-snake": dict(look="a 3 m viper: a heavy triangular head, rust-brown with black-edged diamonds, cream belly, "
                                      "huge fangs, amber eyes",
                                 s=dict(length=3.2, girth=0.075, head="viper", segments=16, eye_size=0.7), col=((0.22, 0.1, 0.04), (0.03, 0.02, 0.014), (0.55, 0.48, 0.33)),
                                 pattern="diamonds", eye=(0.8, 0.5, 0.05)),
    "constrictor-snake": dict(look="a 3 m python: a narrow head, tan with large dark-brown saddle blotches edged in black, cream "
                                   "belly, iridescent sheen",
                              s=dict(length=3.2, girth=0.07, head="constrictor", segments=16, tail_taper=0.25), col=((0.35, 0.25, 0.12), (0.05, 0.03, 0.015), (0.6, 0.55, 0.42)),
                              pattern="saddles", eye=(0.35, 0.25, 0.08)),
    "giant-constrictor-snake": dict(look="a 9 m anaconda: thick as a man, dark olive-green with black oval spots and orange-edged "
                                         "side spots, a pale yellow belly, narrow head",
                                    s=dict(length=9.0, girth=0.22, head="constrictor", segments=18, tail_taper=0.25, sway=0.2, rise=0.12, neck_up=30.0),
                                    col=((0.08, 0.1, 0.04), (0.01, 0.012, 0.008), (0.45, 0.42, 0.18)), pattern="spots", eye=(0.3, 0.25, 0.08)),
    "flying-snake": dict(look="a small bright snake with feathered wings: emerald-green scales banded with gold, a narrow head",
                         s=dict(length=0.9, girth=0.018, head="constrictor", segments=12), col=((0.05, 0.25, 0.08), (0.02, 0.06, 0.02), (0.6, 0.5, 0.15)),
                         pattern="bands", eye=(0.85, 0.65, 0.05), wings=True),
    "purple-worm": dict(look="a colossal purple worm 25 m long: deep violet segmented hide with dark ridged armour plates along "
                             "the back, a paler underside, a gaping round mouth ringed with teeth, a stinger tail",
                        s=dict(length=25.0, girth=1.1, head="worm", segments=18, tail_taper=0.2, sway=0.16, neck=1.0, rise=0.35, neck_up=65.0, head_size=1.5),
                        col=((0.12, 0.03, 0.15), (0.03, 0.008, 0.04), (0.35, 0.22, 0.35)), pattern="segments", eye=None),
}

SNAKES.update({
    "couatl": dict(look="a couatl: a 4 m feathered serpent with golden-green scales, a crest of rainbow plumes on its head and a "
                        "pair of great rainbow-feathered wings, gentle golden eyes",
                   s=dict(length=4.0, girth=0.085, head="constrictor", segments=16, rise=0.22, neck_up=55.0, eye_size=0.9),
                   col=((0.1, 0.3, 0.08), (0.02, 0.07, 0.02), (0.7, 0.6, 0.15)), pattern="bands", eye=(0.9, 0.7, 0.1), wings=True, wing_size=2.2,
                   wing_col=((0.05, 0.3, 0.3), (0.02, 0.05, 0.08), (0.85, 0.3, 0.1))),
    "grick": dict(look="a grick: a 2.5 m grey-green worm-like body with a horned beak surrounded by four barbed tentacles",
                  s=dict(length=2.5, girth=0.09, head="worm", segments=14, rise=0.3, neck_up=50.0, tail_taper=0.4),
                  col=((0.12, 0.14, 0.1), (0.03, 0.035, 0.025), (0.35, 0.36, 0.3)), pattern="segments", eye=None, tentacles=4, plates=False),
    "behir": dict(look="a behir: a 12 m snake-like reptile with twelve clawed legs along its body, deep blue scales fading to pale "
                       "blue on the belly, two great backswept horns, a jaw that crackles with lightning",
                  s=dict(length=12.0, girth=0.42, head="viper", segments=18, rise=0.15, neck_up=35.0, head_size=1.2, sway=0.1),
                  col=((0.04, 0.08, 0.22), (0.01, 0.02, 0.06), (0.4, 0.5, 0.65)), pattern="bands", eye=(0.9, 0.85, 0.3), legs=6, horns=2.2),
    "guardian-naga": dict(look="a guardian naga: a 6 m serpent with shimmering gold and green scales, a raised coiled neck and a noble "
                               "human-like head with a fanned golden crest, wise golden eyes",
                          s=dict(length=6.0, girth=0.16, head="constrictor", segments=18, rise=0.3, neck_up=70.0, head_size=1.4, eye_size=1.1),
                          col=((0.35, 0.28, 0.06), (0.06, 0.08, 0.02), (0.75, 0.68, 0.3)), pattern="saddles", eye=(0.9, 0.7, 0.1), crest=1.0),
    "spirit-naga": dict(look="a spirit naga: a 6 m black serpent with purple-black scales and a raised neck, a gaunt human-like head "
                             "with a ragged dark crest and burning red eyes", s=dict(length=6.0, girth=0.15, head="constrictor", segments=18, rise=0.3,
                                                                                         neck_up=70.0, head_size=1.4, eye_size=1.1),
                        col=((0.04, 0.02, 0.05), (0.01, 0.005, 0.015), (0.25, 0.15, 0.25)), pattern="spots", eye=(1.0, 0.1, 0.05), crest=0.8),
})


def make(mid):
    E = SNAKES[mid]
    look = f"{mid.replace('-', ' ').capitalize()} (SRD 5.2.1), built in Blender: {E['look']}."

    def build(fast):
        pre = "".join(w[0].upper() for w in mid.split("-"))[:3]
        S = Serpent(pre, fast=fast, **E["s"])
        pat = E["pattern"]

        def tone(V, N, t, across, updown):
            L = S.length / S.girth
            top = sstep(-0.1, 0.5, updown)
            x = t * L
            base = np.full(len(V), 0.5)
            if pat == "diamonds":
                ph = np.mod(x / 3.0, 1.0)
                dia = np.abs(ph - 0.5) * 2 + np.abs(across) * 0.9
                ring = sstep(0.55, 0.45, dia) - sstep(0.4, 0.3, dia)
                base = base + 0.48 * sstep(0.62, 0.5, dia) * top - 0.35 * ring * top * 0 + 0.0
                base = base - 0.3 * sstep(0.35, 0.2, dia) * top
            elif pat == "saddles":
                ph = np.mod(x / 3.4, 1.0)
                sad = sstep(0.32, 0.22, np.abs(ph - 0.5)) * sstep(0.85, 0.5, np.abs(across))
                base = base + 0.45 * sad * top
            elif pat == "spots":
                f = K.worley(np.stack([x / 1.6, across * 2.4, np.zeros(len(V))], 1).astype(K.F), 3)[0]
                base = base + 0.5 * sstep(0.5, 0.32, f) * sstep(-0.6, 0.2, updown)
            elif pat == "bands":
                base = base - 0.45 * sstep(0.7, 0.85, np.sin(x * 1.3))
            elif pat == "segments":
                base = base + 0.14 * sstep(0.75, 0.98, np.abs(np.sin(x * np.pi / 0.9))) + 0.12 * top
            base = base - 0.0 * (1 - top)
            return np.clip(base, 0, 1)

        base, dark, pale = E["col"]
        skin = scale_mat(f"{pre}_Scales", base, dark, pale, size=1.0, metal=0.02, rough=E.get("rough", 0.48), scale=S.girth * 2.2)
        eye = K.eye(f"{pre}_Eye", E["eye"], pupil=(0.005, 0.005, 0.005), white=tuple(c * 0.6 for c in E["eye"]), size=2.2) if E["eye"] else K.flat(f"{pre}_Eye", (0, 0, 0), 0.5)
        teeth = K.flat(f"{pre}_Teeth", (0.5, 0.45, 0.33), 0.35)                # yellowed, not bright white
        tongue = K.flat(f"{pre}_Tongue", (0.08, 0.01, 0.015), 0.35)
        arm = K.armature(f"{pre}_Rig", S.bones())
        S.build(arm, skin, eye, teeth, tone=tone, tongue=tongue)
        if pat == "segments" and E.get("plates", True):            # armour plates along the back, a stinger at the tail
            from dragon import horn_mat
            hm = horn_mat(f"{pre}_Plate", (0.06, 0.02, 0.07), (0.25, 0.15, 0.25), rough=0.4)
            p = K.Part(f"{pre}_Plates")
            n = 34
            for k in range(n):
                t = 0.15 + 0.8 * k / (n - 1)
                i = int(t * (len(S.P) - 1))
                c = S.P[i]; r = S.R[i]
                tang = K.unit(S.P[min(i + 1, len(S.P) - 1)] - S.P[max(i - 1, 0)])
                top = c + np.array([0, 0, r * 0.95])
                Fm = K.frame(top, (0, 0, 1.0), tang)
                p.add(K.superbox((r * 0.9, r * 0.5, r * 0.12), Fm, e=0.35, n=12), hm, bone=S.bone_at(t))
            tip = S.P[0]; d = K.unit(S.P[0] - S.P[10])
            p.add(K.tube(K.smooth_path([tip - d * S.girth * 0.2, tip + d * S.girth * 1.2 + np.array([0, 0, S.girth * 0.4]), tip + d * S.girth * 2.2 + np.array([0, 0, S.girth * 1.2])], 12),
                         np.linspace(0.22, 0.01, 12) * S.girth, 12), hm, bone="spine_00")
            p.object(arm, sharp=40)
        if E.get("wings"):                                         # a pair of feathered wings behind the head
            wc = E.get("wing_col", ((0.05, 0.25, 0.1), (0.02, 0.06, 0.03), (0.7, 0.6, 0.2)))
            fm = K.fur_mat(f"{pre}_Feather", base=wc[0], dark=wc[1], pale=wc[2])
            p = K.Part(f"{pre}_Wings")
            i = int(0.85 * (len(S.P) - 1)); c = S.P[i]; tang = K.unit(S.P[i + 3] - S.P[i - 3])
            side = K.unit(np.cross(tang, (0, 0, 1.0)))
            for sg in (1, -1):
                for k in range(7):
                    a = np.radians(-10 + 14 * k)
                    d = K.unit(side * sg * np.cos(a) - tang * np.sin(a) * 0.6 + np.array([0, 0, 0.35]))
                    L = S.girth * (7.0 - 0.5 * k) * E.get("wing_size", 1.0)
                    G = np.array([[c + d * L * u + K.unit(np.cross(d, (0, 0, 1.0))) * v * S.girth * 0.6 * E.get("wing_size", 1.0) * (1 - u) ** 0.5 for v in (-1, 0, 1)] for u in np.linspace(0, 1, 8)])
                    p.add(K.sheet(G, S.girth * 0.03), fm, bone=S.bone_at(0.85),
                          attrs={"tone": np.full(48, 0.4 + 0.05 * k), "groove": np.zeros(48), "bare": np.zeros(48), "accent": np.zeros(48)})
            p.object(arm)
        if E.get("tentacles"):                                     # a grick's barbed tentacles around the beak
            p = K.Part(f"{pre}_Tentacles")
            for k in range(E["tentacles"]):
                a = 2 * np.pi * (k + 0.5) / E["tentacles"]
                off = np.array([0, np.cos(a), np.sin(a)]) * 0.45
                b0 = S.hp(1.2, off[1], off[2])
                pts = [b0, S.hp(2.0, off[1] * 1.6, off[2] * 1.6), S.hp(2.8, off[1] * 1.3, off[2] * 1.3 - 0.3), S.hp(3.4, off[1] * 0.6, off[2] * 0.6 - 0.8)]
                p.add(K.tube(K.smooth_path(pts, 20), np.linspace(0.2, 0.03, 20) * S.girth, 10), skin, bone="head")
            p.add(K.tube(K.smooth_path([S.hp(1.3, 0, 0), S.hp(1.9, 0, -0.1), S.hp(2.1, 0, -0.45)], 10), np.linspace(0.35, 0.02, 10) * S.girth, 12),
                  K.flat(f"{pre}_Beak", (0.08, 0.07, 0.06), 0.3, coat=0.5), bone="head")
            p.object(arm)
        if E.get("legs"):                                          # a behir's clawed legs in pairs down the body
            p = K.Part(f"{pre}_Legs")
            cl = K.flat(f"{pre}_Claw", (0.04, 0.035, 0.03), 0.3, coat=0.5)
            for k in range(E["legs"]):
                t_ = 0.22 + 0.5 * k / max(1, E["legs"] - 1)
                i = int(t_ * (len(S.P) - 1)); c = S.P[i]; r = S.R[i]
                tang = K.unit(S.P[min(i + 1, len(S.P) - 1)] - S.P[max(i - 1, 0)])
                side = K.unit(np.cross(tang, (0, 0, 1.0)))
                for sg in (1, -1):
                    hip = c + side * sg * r * 0.7
                    knee = hip + side * sg * r * 1.4 + np.array([0, 0, r * 0.6])
                    foot = hip + side * sg * r * 2.0 + np.array([0, 0, -hip[2] + 0.02 * S.length * 0.01])
                    foot[2] = 0.02 * r
                    p.add(K.tube(K.smooth_path([hip, knee, foot], 14), np.linspace(0.42, 0.22, 14) * r, 12), skin, bone=S.bone_at(t_))
                    for j in (-1, 0, 1):
                        d = K.unit(side * sg * 0.5 - tang * 0.8 + side * 0.0 + np.cross((0, 0, 1.0), side) * 0.3 * j)
                        p.add(K.tube(np.array([foot, foot + d * r * 0.35, foot + d * r * 0.6 - np.array([0, 0, r * 0.1])]), np.array([0.1, 0.07, 0.01]) * r, 8), cl, bone=S.bone_at(t_))
            p.object(arm)
        if E.get("horns") or E.get("crest"):
            from dragon import horn_mat
            p = K.Part(f"{pre}_Horns")
            hm = horn_mat(f"{pre}_Horn", (0.08, 0.07, 0.06), (0.55, 0.5, 0.4)) if E.get("horns") else K.fur_mat(f"{pre}_Crest", base=E["col"][0], dark=E["col"][1], pale=E["col"][2])
            for sg in (1, -1):
                if E.get("horns"):
                    hl = E["horns"]
                    p.add(K.tube(K.smooth_path([S.hp(0.4, sg * 0.4, 0.4), S.hp(-0.4 * hl, sg * 0.6, 0.9), S.hp(-1.2 * hl, sg * 0.7, 1.0)], 18),
                                 np.linspace(0.18, 0.02, 18) * S.girth * 1.3, 10), hm, bone="head", attrs={"along": np.concatenate([np.repeat(np.linspace(0, 1, 18), 10), [0, 1]])})
            if E.get("crest"):
                for k in range(7):
                    a = np.radians(-60 + 20 * k)
                    d = np.array([np.sin(a), 0, np.cos(a)])
                    G = np.array([[S.hp(0.2 - 0.6 * u * E["crest"], 0, 0.5) + d * S.girth * 3.0 * E["crest"] * u + np.array([0, v * 0.2, 0]) * S.girth for v in (-1, 0, 1)] for u in np.linspace(0, 1, 8)])
                    p.add(K.sheet(G, S.girth * 0.04), hm, bone="head", attrs={"tone": np.full(48, 0.4), "groove": np.zeros(48), "bare": np.zeros(48), "accent": np.zeros(48)})
            p.object(arm)
        return arm
    return build, look
