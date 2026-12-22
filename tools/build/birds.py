"""The SRD's birds as settings of tools/build/bird.py.

A recipe is two lines:   from birds import make;  build, LOOK = make("giant-eagle")
"""
import numpy as np
import kit as K
from kit import sstep, A
from bird import Bird, feather_mat

BIRDS = {
    "eagle": dict(look="a golden eagle: dark brown plumage with a golden nape, feathered legs, yellow feet with black talons, "
                       "a hooked yellow-and-black beak, fierce amber eyes",
                  b=dict(height=0.75, span=2.6, neck=0.6), col=((0.09, 0.055, 0.03), (0.025, 0.016, 0.01), (0.55, 0.38, 0.14)), nape=(0.45, 0.3, 0.1),
                  beak=(0.6, 0.5, 0.1), eye=(0.7, 0.45, 0.05)),
    "giant-eagle": dict(look="an eagle big enough to carry a rider: 6 m wings, deep brown plumage, a white head and tail like a "
                             "sea eagle, a massive hooked yellow beak, golden eyes, yellow feet with black talons",
                        b=dict(height=2.4, span=2.6, bulk=1.1, neck=0.6), col=((0.08, 0.05, 0.03), (0.02, 0.014, 0.01), (0.7, 0.68, 0.62)), white_head=True,
                        beak=(0.7, 0.55, 0.08), eye=(0.8, 0.6, 0.08)),
    "roc": dict(look="a gargantuan bird of prey 10 m tall with a 30 m wingspan: storm-grey and dun plumage, a pale breast, "
                     "a beak like a ship's prow, huge talons",
                b=dict(height=10.0, span=3.0, bulk=1.1, neck=0.6), col=((0.06, 0.052, 0.042), (0.016, 0.014, 0.012), (0.38, 0.34, 0.28)), pale_breast=True,
                beak=(0.55, 0.48, 0.3), eye=(0.8, 0.55, 0.08)),
    "hawk": dict(look="a red-tailed hawk: brown back, pale streaked breast, rufous tail, hooked dark beak, yellow feet",
                 b=dict(height=0.5, span=2.4), col=((0.14, 0.08, 0.04), (0.03, 0.02, 0.012), (0.65, 0.58, 0.45)), pale_breast=True,
                 beak=(0.15, 0.13, 0.1), eye=(0.55, 0.3, 0.05)),
    "blood-hawk": dict(look="a fierce hawk with blood-red plumage on its back and wings, a black-streaked crimson breast, "
                            "a black hooked beak and red eyes",
                       b=dict(height=0.55, span=2.4, crest=0.7), col=((0.25, 0.025, 0.02), (0.05, 0.008, 0.006), (0.45, 0.1, 0.06)),
                       beak=(0.04, 0.035, 0.03), eye=(0.8, 0.05, 0.02)),
    "owl": dict(look="a tawny barn-and-brown owl: a round head with a pale facial disc, huge dark forward-facing eyes, mottled "
                     "brown and buff plumage, feathered legs",
                b=dict(height=0.35, span=2.4, tilt=65.0, bulk=1.3, head=1.45, neck=0.25, facing=1.0, beak="owl", ear_tufts=0.6),
                col=((0.2, 0.13, 0.07), (0.05, 0.035, 0.02), (0.7, 0.62, 0.48)), disc=True, beak=(0.35, 0.32, 0.25), eye=(0.9, 0.6, 0.05)),
    "giant-owl": dict(look="a great horned owl the size of a man: grey-brown barred plumage, tall ear tufts, a rust-rimmed "
                           "facial disc, huge yellow eyes, feathered feet",
                      b=dict(height=1.7, span=2.4, tilt=65.0, bulk=1.3, head=1.45, neck=0.25, facing=1.0, beak="owl", ear_tufts=1.0),
                      col=((0.17, 0.13, 0.09), (0.04, 0.03, 0.022), (0.6, 0.55, 0.45)), disc=True, beak=(0.15, 0.13, 0.1), eye=(0.9, 0.62, 0.04)),
    "raven": dict(look="a raven: glossy blue-black plumage, a heavy straight black beak, shaggy throat feathers, dark eyes",
                  b=dict(height=0.4, span=2.3, beak="raven", tilt=25.0), col=((0.02, 0.02, 0.028), (0.005, 0.005, 0.008), (0.08, 0.09, 0.13)),
                  beak=(0.02, 0.02, 0.02), eye=(0.05, 0.03, 0.02)),
    "vulture": dict(look="a vulture: dull black-brown plumage, a bare wrinkled red head and neck above a ruff of pale "
                         "feathers, a long hooked pale beak",
                    b=dict(height=0.75, span=2.6, beak="vulture", bare_head=1.0, tilt=40.0, neck=1.2),
                    col=((0.06, 0.045, 0.035), (0.015, 0.012, 0.01), (0.55, 0.5, 0.42)), beak=(0.65, 0.6, 0.48), eye=(0.4, 0.15, 0.05), head_skin=(0.35, 0.08, 0.06)),
    "giant-vulture": dict(look="a vulture big as a horse: ragged black-brown plumage, a bare grey-pink wrinkled head and neck, "
                               "a pale ruff, a long hooked beak, red eyes",
                          b=dict(height=2.0, span=2.6, beak="vulture", bare_head=1.0, tilt=40.0, neck=1.2, bulk=1.05),
                          col=((0.05, 0.04, 0.03), (0.012, 0.01, 0.008), (0.5, 0.45, 0.38)), beak=(0.6, 0.55, 0.45), eye=(0.7, 0.08, 0.03), head_skin=(0.3, 0.16, 0.15)),
    "axe-beak": dict(look="a tall flightless bird 2 m high: shaggy brown-grey feathers, stubby wings, long powerful scaly legs, "
                          "a huge axe-shaped hooked beak, small fierce eyes",
                     b=dict(height=2.1, span=0.9, beak="axe", tilt=30.0, legs=1.5, neck=1.6, bulk=1.15, feet=1.3, trousers=0.3, tail=0.7, wing_fold=0.9),
                     col=((0.13, 0.1, 0.07), (0.04, 0.03, 0.02), (0.45, 0.4, 0.32)), beak=(0.45, 0.38, 0.22), eye=(0.8, 0.3, 0.05)),
}

BIRDS.update({
    "bat": dict(look="a small brown bat: furry body, big ears, a pug snout, thin leathery wings", furmem=True,
                b=dict(height=0.08, span=2.8, tilt=55.0, bulk=1.2, neck=0.3, head=1.4, legs=0.6, beak="snout", membrane=True, furry=True,
                       bat_ears=1.0, feather=0.03, feather_cell=0.02, trousers=0.0, wing_fold=0.3),
                col=((0.12, 0.08, 0.05), (0.04, 0.025, 0.015), (0.25, 0.18, 0.12)), membrane=(0.1, 0.06, 0.04), beak=(0.12, 0.07, 0.06), eye=(0.02, 0.02, 0.02)),
    "giant-bat": dict(look="a giant bat with a 4.5 m wingspan: dark brown fur, huge ears, a wrinkled snout with fangs, black leathery wings",
                      b=dict(height=0.9, span=2.8, tilt=55.0, bulk=1.2, neck=0.3, head=1.4, legs=0.6, beak="snout", membrane=True, furry=True,
                             bat_ears=1.0, feather=0.03, feather_cell=0.02, trousers=0.0, wing_fold=0.3),
                      col=((0.07, 0.05, 0.035), (0.02, 0.015, 0.01), (0.18, 0.13, 0.09)), membrane=(0.05, 0.035, 0.03), beak=(0.1, 0.06, 0.05), eye=(0.02, 0.02, 0.02)),
    "stirge": dict(look="a stirge: a cat-sized cross between a bat and a mosquito, rust-red fur, leathery wings, a long needle proboscis, "
                          "clawed legs", b=dict(height=0.2, span=2.4, tilt=40.0, bulk=0.9, neck=0.4, head=1.1, legs=1.0, beak="needle", membrane=True,
                                                furry=True, feather=0.025, feather_cell=0.02, trousers=0.0, wing_fold=0.3),
                   col=((0.25, 0.07, 0.03), (0.07, 0.02, 0.01), (0.4, 0.18, 0.1)), membrane=(0.2, 0.06, 0.03), beak=(0.1, 0.05, 0.04), eye=(0.6, 0.05, 0.02)),
    "pteranodon": dict(look="a pteranodon: a flying reptile with a 7 m wingspan of leathery membrane, a long toothless beak and a "
                              "swept-back head crest, grey-brown skin with a pale belly",
                       b=dict(height=1.2, span=3.0, tilt=50.0, bulk=0.9, neck=1.4, head=1.3, legs=0.8, beak="long", beak_size=1.2, membrane=True,
                              scaly=True, trousers=0.0, wing_fold=0.35),
                       col=((0.12, 0.1, 0.08), (0.03, 0.025, 0.02), (0.5, 0.45, 0.38)), membrane=(0.2, 0.14, 0.1), beak=(0.45, 0.38, 0.25), eye=(0.7, 0.5, 0.05)),
    "cockatrice": dict(look="a cockatrice: a rooster-sized hybrid of a cockerel and a lizard: yellow-and-brown feathered body, a red "
                              "crest and wattle, leathery bat wings, a long scaly lizard tail",
                       b=dict(height=0.45, span=2.2, tilt=35.0, bulk=1.15, neck=0.9, head=1.0, beak="raven", membrane=True, crest=1.0,
                              tail_len=1.0, tail_bones=4, wing_fold=0.4),
                       col=((0.35, 0.25, 0.06), (0.08, 0.05, 0.02), (0.6, 0.5, 0.25)), membrane=(0.15, 0.1, 0.06), beak=(0.55, 0.45, 0.1), eye=(0.8, 0.3, 0.02)),
})


def make(mid):
    E = BIRDS[mid]
    look = f"{mid.replace('-', ' ').capitalize()} (SRD 5.2.1), built in Blender: {E['look']}."

    def build(fast):
        pre = "".join(w[0].upper() for w in mid.split("-"))[:3]
        kw = dict(E["b"])
        Bd = Bird(pre, fast=fast, **kw)
        u = Bd.u

        def tone(V, N):
            t = 0.5 + 0.2 * sstep(0.2, 0.8, N[:, 2]) - 0.25 * sstep(-0.1, -0.6, N[:, 2])
            dh = np.linalg.norm(V - A(Bd.HC), axis=1) / Bd.HR
            if E.get("white_head"):
                t = np.where((dh < 1.6) | ((V[:, 2] > Bd.N2[2]) & (V[:, 1] < Bd.N1[1] + 0.1 * u)), 0.0, t)
            if E.get("pale_breast"):
                br = sstep(-0.3, -0.8, N[:, 1]) * sstep(Bd.C[2] - 0.1 * u, Bd.CHEST[2], V[:, 2])
                t = t - 0.45 * br
            if E.get("disc"):                                     # a pale disc rimmed dark
                fy = sstep(0.1, -0.4, N[:, 1])
                t = t - 0.5 * sstep(1.5, 1.1, dh) * fy + 0.45 * sstep(1.35, 1.5, dh) * sstep(1.75, 1.55, dh) * fy
            return np.clip(t, 0, 1)

        def accent(V, N):
            if E.get("nape"):
                return sstep(Bd.N0[2], Bd.N2[2], V[:, 2]) * sstep(-0.2, 0.4, N[:, 1])
            return np.zeros(len(V))

        base, dark, pale = E["col"]
        M = {"body": K.fur_mat(f"{pre}_Plumage", base=base, dark=dark, pale=pale, accent=E.get("nape"), bare=E.get("head_skin", (0.3, 0.25, 0.12)), rough=0.8, spec=0.15),
             "feather": feather_mat(f"{pre}_Feather", dark, base if not E.get("white_head") else tuple(c * 1.6 for c in base), bars=0.25 if mid in ("owl", "giant-owl", "hawk") else 0.0),
             "beak": K.flat(f"{pre}_Beak", E["beak"], 0.3, coat=0.4),
             "eye": K.eye(f"{pre}_Eye", E["eye"], white=tuple(c * 0.6 for c in E["eye"]), size=2.0),
             "scale": K.scales(f"{pre}_Scales", (0.5, 0.42, 0.12) if mid not in ("raven", "vulture", "giant-vulture", "axe-beak", "roc") else (0.12, 0.11, 0.1),
                               (0.15, 0.12, 0.05), size=300.0 / max(u, 0.2), metal=0.0, rough=0.5),
             "talon": K.flat(f"{pre}_Talon", (0.02, 0.018, 0.016), 0.25, coat=0.6)}
        if E.get("membrane"):
            from dragon import membrane_mat
            M["membrane"] = membrane_mat(f"{pre}_Membrane", E["membrane"], tuple(c * 0.5 for c in E["membrane"]), scale=u)
            M["wingbone"] = K.flat(f"{pre}_WingBone", E["col"][1], 0.5)
        if kw.get("scaly"):
            from dragon import scale_mat
            M["body"] = scale_mat(f"{pre}_Hide", base, dark, pale, size=0.6, metal=0.0, rough=0.55, scale=u)
        arm = K.armature(f"{pre}_Rig", Bd.bones())
        Bd.build(arm, M, tone=None if kw.get("scaly") else tone, accent=accent)
        return arm
    return build, look

DINOS = {
    "tyrannosaurus-rex": dict(look="a tyrannosaurus rex: 6 m tall at the hip line, a massive deep skull with a mouth of serrated teeth, "
                                   "tiny two-fingered arms, powerful clawed legs, a long counterweight tail, olive-brown scaly hide "
                                   "with darker stripes and a pale belly",
                              b=dict(height=4.2, span=0.32, wing_fold=0.85, tilt=12.0, bulk=1.25, neck=0.9, head=2.4, legs=1.25, feet=1.3,
                                     scaly=True, jaw=1.15, tail_len=1.5, tail_bones=7, teeth=11, trousers=1.8, eyes=0.7),
                              col=((0.09, 0.08, 0.04), (0.02, 0.018, 0.01), (0.4, 0.36, 0.25))),
    "tarrasque": dict(look="the tarrasque: a 15 m reptilian titan on two pillar legs, a domed reflective carapace over its back studded with "
                            "spikes, two great forward-sweeping horns, a mouth of sword-length teeth, strong clawed arms, a long spiked tail",
                      b=dict(height=15.0, span=0.6, wing_fold=0.75, tilt=22.0, bulk=1.6, neck=0.8, head=2.1, legs=1.35, feet=1.5,
                             scaly=True, jaw=1.1, tail_len=1.6, tail_bones=7, teeth=13, trousers=2.2, eyes=0.6, stout=2.1),
                      col=((0.035, 0.035, 0.02), (0.008, 0.008, 0.005), (0.2, 0.18, 0.12)),
                      shell=((0.05, 0.06, 0.04), 0.5), horns=1.0),
    "allosaurus": dict(look="an allosaurus: a lean 3 m-tall predatory dinosaur with a long narrow toothy skull, small horn crests "
                            "over the eyes, three-fingered clawed arms, a long tail, tan scales with dark brown bands",
                       b=dict(height=2.6, span=0.55, wing_fold=0.75, tilt=10.0, bulk=1.0, neck=1.0, head=1.9, legs=1.2, feet=1.2,
                              scaly=True, jaw=1.4, tail_len=1.6, tail_bones=7, teeth=13, trousers=1.4, eyes=0.8),
                       col=((0.22, 0.15, 0.07), (0.05, 0.035, 0.018), (0.5, 0.42, 0.3))),
}


def make_dino(mid):
    E = DINOS[mid]
    look = f"{mid.replace('-', ' ').capitalize()} (SRD 5.2.1), built in Blender: {E['look']}."

    def build(fast):
        from dragon import scale_mat
        pre = "".join(w[0].upper() for w in mid.split("-"))[:3]
        Bd = Bird(pre, fast=fast, **E["b"])
        u = Bd.u
        base, dark, pale = E["col"]

        def tone(V, N):
            belly = sstep(-0.1, -0.6, N[:, 2])
            stripe = sstep(0.55, 0.85, np.sin(V[:, 1] / u * 14.0)) * sstep(0.0, 0.5, N[:, 2])
            return 0.6 - 0.45 * belly + 0.3 * stripe
        M = {"body": scale_mat(f"{pre}_Hide", base, dark, pale, size=1.0, metal=0.0, rough=0.5, scale=u),
             "scale": scale_mat(f"{pre}_Feet", base, dark, pale, size=0.6, metal=0.0, rough=0.5, scale=u),
             "talon": K.flat(f"{pre}_Talon", (0.03, 0.025, 0.02), 0.3, coat=0.5),
             "eye": K.eye(f"{pre}_Eye", (0.8, 0.55, 0.05), white=(0.5, 0.35, 0.05), size=1.8),
             "teeth": K.flat(f"{pre}_Teeth", (0.75, 0.7, 0.55), 0.3, coat=0.3)}
        if E.get("shell"):                                         # a domed carapace over the back, studded with spikes
            c = Bd.C + np.array([0, 0.05 * u, Bd.BODY_R[2] * 0.55])
            r = Bd.BODY_R * np.array([1.25, 1.25, 0.8])
            Bd.S.add(K.ellipsoid(c, r), 0.05 * u, "spine", 0.2 * u)
            for k in range(16):
                a = 2 * np.pi * k / 16
                for ring in (0.45, 0.8):
                    q = c + np.array([np.cos(a) * r[0] * ring * 0.9, np.sin(a) * r[1] * ring * 0.9, r[2] * (1 - ring ** 2) ** 0.5 * 0.95])
                    nrm = K.unit((q - c) / r ** 2)
                    Bd.S.add(K.cone(q, q + nrm * 0.12 * u, 0.04 * u, 0.004 * u), 0.02 * u, "spine", 0.05 * u)
            box0 = Bd.box
            top = c[2] + r[2] + 0.2 * u
            Bd.box = lambda box0=box0, top=top: (lambda lh: (lh[0], np.maximum(lh[1], np.array([lh[1][0], lh[1][1], top]))))(box0())
        if E.get("horns"):
            for sg in (1, -1):
                b0 = Bd.HC + np.array([sg * 0.55, 0.15, 0.55]) * Bd.HR
                pts = [b0, b0 + np.array([sg * 0.5, -0.4, 0.9]) * Bd.HR * E["horns"], b0 + np.array([sg * 0.6, -1.6, 1.2]) * Bd.HR * E["horns"]]
                Bd.S.add(K.chain(K.smooth_path(pts, 10), np.linspace(0.32, 0.03, 10) * Bd.HR), 0.05 * Bd.HR, "head", Bd.HR)
        arm = K.armature(f"{pre}_Rig", Bd.bones())
        Bd.build(arm, M, tone=tone)
        return arm
    return build, look
