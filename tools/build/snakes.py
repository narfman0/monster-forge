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
                                    s=dict(length=9.0, girth=0.22, head="constrictor", segments=18, tail_taper=0.25, sway=0.14),
                                    col=((0.08, 0.1, 0.04), (0.01, 0.012, 0.008), (0.45, 0.42, 0.18)), pattern="spots", eye=(0.3, 0.25, 0.08)),
    "flying-snake": dict(look="a small bright snake with feathered wings: emerald-green scales banded with gold, a narrow head",
                         s=dict(length=0.9, girth=0.018, head="constrictor", segments=12), col=((0.05, 0.25, 0.08), (0.02, 0.06, 0.02), (0.6, 0.5, 0.15)),
                         pattern="bands", eye=(0.85, 0.65, 0.05), wings=True),
    "purple-worm": dict(look="a colossal purple worm 25 m long: deep violet segmented hide with dark ridged armour plates along "
                             "the back, a paler underside, a gaping round mouth ringed with teeth, a stinger tail",
                        s=dict(length=25.0, girth=1.2, head="worm", segments=18, tail_taper=0.2, sway=0.1, neck=1.0, rise=0.2, neck_up=40.0),
                        col=((0.12, 0.03, 0.15), (0.03, 0.008, 0.04), (0.35, 0.22, 0.35)), pattern="segments", eye=None),
}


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
                f = K.worley(np.stack([x / 2.2, across * 2.0, np.zeros(len(V))], 1).astype(K.F), 3)[0]
                base = base + 0.45 * sstep(0.35, 0.22, f) * sstep(-0.6, 0.2, updown)
            elif pat == "bands":
                base = base - 0.45 * sstep(0.7, 0.85, np.sin(x * 1.3))
            elif pat == "segments":
                base = base + 0.3 * sstep(0.6, 0.95, np.abs(np.sin(x * np.pi / 0.9))) + 0.2 * top
            base = base - 0.0 * (1 - top)
            return np.clip(base, 0, 1)

        base, dark, pale = E["col"]
        skin = scale_mat(f"{pre}_Scales", base, dark, pale, size=1.0, metal=0.05, rough=0.35, scale=S.girth * 2.2)
        eye = K.eye(f"{pre}_Eye", E["eye"], pupil=(0.005, 0.005, 0.005), white=tuple(c * 0.6 for c in E["eye"]), size=2.2) if E["eye"] else K.flat(f"{pre}_Eye", (0, 0, 0), 0.5)
        teeth = K.flat(f"{pre}_Teeth", (0.75, 0.72, 0.62), 0.3)
        tongue = K.flat(f"{pre}_Tongue", (0.08, 0.01, 0.015), 0.35)
        arm = K.armature(f"{pre}_Rig", S.bones())
        S.build(arm, skin, eye, teeth, tone=tone, tongue=tongue)
        if pat == "segments":                                     # armour plates along the back, a stinger at the tail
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
        if E.get("wings"):                                         # a pair of small feathered wings behind the head
            fm = K.fur_mat(f"{pre}_Feather", base=(0.05, 0.25, 0.1), dark=(0.02, 0.06, 0.03), pale=(0.7, 0.6, 0.2))
            p = K.Part(f"{pre}_Wings")
            i = int(0.85 * (len(S.P) - 1)); c = S.P[i]; tang = K.unit(S.P[i + 3] - S.P[i - 3])
            side = K.unit(np.cross(tang, (0, 0, 1.0)))
            for sg in (1, -1):
                for k in range(7):
                    a = np.radians(-10 + 14 * k)
                    d = K.unit(side * sg * np.cos(a) - tang * np.sin(a) * 0.6 + np.array([0, 0, 0.35]))
                    L = S.girth * (7.0 - 0.5 * k)
                    G = np.array([[c + d * L * u + K.unit(np.cross(d, (0, 0, 1.0))) * v * S.girth * 0.6 * (1 - u) ** 0.5 for v in (-1, 0, 1)] for u in np.linspace(0, 1, 8)])
                    p.add(K.sheet(G, S.girth * 0.03), fm, bone=S.bone_at(0.85),
                          attrs={"tone": np.full(48, 0.4 + 0.05 * k), "groove": np.zeros(48), "bare": np.zeros(48), "accent": np.zeros(48)})
            p.object(arm)
        return arm
    return build, look
