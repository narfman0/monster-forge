"""The SRD's true dragons (ten colours x four ages), the pseudodragon and the wyvern as settings of tools/build/dragon.py.

A recipe is two lines:   from dragons import make;  build, LOOK = make("red", "young")
Colours (base, dark, pale belly, membrane, horn root and tip, eye), head features and habits per colour; age sets
proportions (a wyrmling is all head and feet, an ancient heavy, long and spiked) and sizes (QA rescales to the
registry's scale_m anyway).
"""
import numpy as np
import kit as K
from kit import sstep
from dragon import Dragon, scale_mat, membrane_mat, horn_mat

COLOURS = {
    "black": dict(look="glossy black scales with a purple-grey belly, horns that curve forward beside a skull-like, "
                       "fleshless face, acid-green eyes; a swamp hunter",
                  base=(0.02, 0.02, 0.022), dark=(0.006, 0.006, 0.008), pale=(0.12, 0.1, 0.12), membrane=(0.03, 0.025, 0.03),
                  horn=((0.08, 0.075, 0.07), (0.6, 0.58, 0.5)), eye=(0.45, 0.8, 0.1), horns="forward", frill=0.0, snout=1.05,
                  metal=0.2, rough=0.25),
    "blue": dict(look="deep blue scales, a pale sky-blue belly, one great horn on the nose and two swept back, frilled ears, "
                      "lightning-white eyes; a desert lord",
                 base=(0.02, 0.06, 0.2), dark=(0.008, 0.02, 0.07), pale=(0.35, 0.45, 0.6), membrane=(0.03, 0.08, 0.2),
                 horn=((0.25, 0.24, 0.22), (0.85, 0.85, 0.8)), eye=(0.75, 0.85, 1.0), horns="swept", frill=0.8, snout=1.0, nose_horn=1.0),
    "brass": dict(look="burnished brass scales, a sweeping plate-like frill behind the head, sand-coloured belly, amber eyes",
                  base=(0.45, 0.3, 0.1), dark=(0.2, 0.12, 0.04), pale=(0.6, 0.48, 0.28), membrane=(0.4, 0.22, 0.08),
                  horn=((0.5, 0.36, 0.15), (0.85, 0.75, 0.5)), eye=(0.9, 0.55, 0.1), horns="swept", frill=1.6, snout=0.95, metal=0.75, rough=0.3),
    "bronze": dict(look="bronze scales gone green at the edges, a ribbed frill like a fin behind the jaw, horns swept back, "
                        "sea-green eyes; a coast guardian",
                   base=(0.32, 0.18, 0.06), dark=(0.12, 0.07, 0.03), pale=(0.45, 0.35, 0.2), membrane=(0.18, 0.2, 0.12),
                   horn=((0.25, 0.16, 0.07), (0.7, 0.6, 0.4)), eye=(0.2, 0.75, 0.5), horns="swept", frill=1.2, snout=1.0, metal=0.75, rough=0.32,
                   accent=(0.1, 0.25, 0.18)),
    "copper": dict(look="copper scales with turquoise patina on the edges, segmented horns sweeping back, a broad brow, "
                        "bright turquoise eyes; a trickster of the hills",
                   base=(0.4, 0.15, 0.05), dark=(0.15, 0.05, 0.02), pale=(0.55, 0.38, 0.25), membrane=(0.3, 0.1, 0.04),
                   horn=((0.3, 0.14, 0.06), (0.75, 0.6, 0.45)), eye=(0.1, 0.8, 0.75), horns="swept", frill=0.4, snout=0.9, metal=0.75, rough=0.3,
                   accent=(0.08, 0.35, 0.3)),
    "gold": dict(look="gleaming gold scales, long whisker-like tendrils from the jaw, smooth swept horns, a regal frill, "
                      "molten gold eyes",
                 base=(0.6, 0.42, 0.1), dark=(0.3, 0.18, 0.04), pale=(0.75, 0.6, 0.3), membrane=(0.55, 0.32, 0.08),
                 horn=((0.6, 0.45, 0.18), (0.95, 0.88, 0.6)), eye=(1.0, 0.7, 0.1), horns="swept", frill=0.9, snout=1.0, metal=0.85, rough=0.22,
                 chin=1.0),
    "green": dict(look="emerald scales with darker mottling, a jagged crest from the brow down the whole spine, yellow-green "
                       "belly, horns swept back, venom-yellow eyes; a forest schemer",
                  base=(0.04, 0.16, 0.05), dark=(0.01, 0.06, 0.02), pale=(0.4, 0.45, 0.15), membrane=(0.05, 0.14, 0.05),
                  horn=((0.1, 0.12, 0.07), (0.6, 0.6, 0.45)), eye=(0.8, 0.85, 0.1), horns="swept", frill=0.6, snout=1.0, spikes=1.4, chin=0.8),
    "red": dict(look="crimson scales, a burnt-orange belly, massive swept-back horns with black tips, spikes down the cheeks "
                     "and spine, smouldering orange eyes; a volcano tyrant",
                base=(0.17, 0.014, 0.008), dark=(0.05, 0.005, 0.004), pale=(0.45, 0.15, 0.04), membrane=(0.22, 0.025, 0.012),
                horn=((0.22, 0.18, 0.15), (0.03, 0.025, 0.02)), eye=(1.0, 0.45, 0.05), horns="swept", frill=0.0, snout=1.0, horn_len=1.5, horn_r=1.3),
    "silver": dict(look="bright silver scales, a smooth frill behind the head, a parrot-like brow, pale blue-grey belly, "
                        "silver-blue eyes; a cloud-dweller",
                   base=(0.55, 0.57, 0.6), dark=(0.25, 0.27, 0.3), pale=(0.7, 0.72, 0.75), membrane=(0.35, 0.38, 0.45),
                   horn=((0.45, 0.47, 0.5), (0.85, 0.87, 0.9)), eye=(0.5, 0.7, 1.0), horns="swept", frill=1.1, snout=0.95, metal=0.85, rough=0.22),
    "white": dict(look="ice-white scales, a beaked, crested head with straight horns, a pale blue belly, frost-blue eyes; "
                       "the smallest and most bestial, an arctic hunter",
                  base=(0.62, 0.66, 0.7), dark=(0.35, 0.42, 0.5), pale=(0.55, 0.65, 0.78), membrane=(0.5, 0.58, 0.68),
                  horn=((0.5, 0.55, 0.6), (0.9, 0.95, 1.0)), eye=(0.4, 0.75, 1.0), horns="straight", frill=0.7, snout=0.85, chin=0.0),
}
AGES = {
    "wyrmling": dict(height=0.7, length=0.62, neck=0.55, head=1.55, tail=1.0, bulk=1.5, wing_span=1.2, horn_len=0.55, spikes=0.6,
                     paws=1.25, scale_size=0.7),
    "young": dict(height=1.4, length=1.35, neck=1.2, head=2.4, tail=2.4, bulk=1.7, wing_span=2.8, horn_len=0.95, spikes=1.0,
                  paws=1.6, scale_size=1.0),
    "adult": dict(height=2.6, length=2.6, neck=2.5, head=4.2, tail=4.6, bulk=1.8, wing_span=5.6, horn_len=1.15, spikes=1.25,
                  paws=2.6, scale_size=1.6),
    "ancient": dict(height=5.0, length=5.1, neck=5.0, head=7.6, tail=9.5, bulk=1.9, wing_span=11.5, horn_len=1.35, spikes=1.5,
                    paws=4.8, scale_size=2.6),
}


def make(colour, age):
    c = COLOURS[colour]; a = AGES[age]
    look = f"{age.capitalize()} {colour} dragon (SRD 5.2.1), built in Blender: {c['look']}."

    def build(fast):
        u = a["height"] / 0.8
        D = Dragon(colour.capitalize()[:3], fast=fast, height=a["height"], length=a["length"], bulk=a["bulk"], chest=1.25,
                   waist=0.9, neck=a["neck"], neck_up=40.0, neck_r=1.3, head=a["head"] / u * (1.0 if age != "wyrmling" else 1.0),
                   head_down=8.0, legs="digitigrade", leg_r=1.8, paws=a["paws"] / u * 1.25, stance=1.4, forearm_clear=1.0,
                   tail=a["tail"], tail_r=1.6, tail_droop=35.0, tail_lift=12.0, tail_bones=9,
                   snout=c.get("snout", 1.0), horns=c["horns"], horn_len=a["horn_len"] * c.get("horn_len", 1.0), horn_r=c.get("horn_r", 1.0),
                   frill=c.get("frill", 0.0), chin_spikes=c.get("chin", 0.0), cheek_spikes=1.0 if colour in ("red", "black", "green") else 0.6,
                   wings=1.0, wing_span=a["wing_span"] / u * 1.45, wing_fold=0.45, spikes=a["spikes"] * c.get("spikes", 1.0),
                   tail_tip="spade" if colour in ("gold", "silver", "brass") else "spikes", scale_size=a["scale_size"])
        M = {"skin": scale_mat(f"{D.prefix}_Hide", c["base"], c["dark"], c["pale"], accent=c.get("accent"), size=1.0,
                               metal=c.get("metal", 0.15), rough=c.get("rough", 0.38), scale=u),
             "membrane": membrane_mat(f"{D.prefix}_Membrane", c["membrane"], tuple(x * 0.5 for x in c["membrane"]), scale=u),
             "horn": horn_mat(f"{D.prefix}_Horn", *c["horn"]),
             "claw": horn_mat(f"{D.prefix}_Claw", c["horn"][0], (0.03, 0.03, 0.03)),
             "teeth": K.flat(f"{D.prefix}_Teeth", (0.75, 0.7, 0.58), 0.3),
             "eye": K.eye(f"{D.prefix}_Eye", c["eye"], white=tuple(x * 0.6 for x in c["eye"]), size=1.9)}
        arm = K.armature(f"{D.prefix}_Rig", D.bones())
        D.build(arm, M)
        if c.get("nose_horn"):
            p = K.Part(f"{D.prefix}_NoseHorn")
            base = D.S.trace(D.hp(2.1 * D.snout, 0, 0.0), D.HU, 1.0 * D.u)
            D._horn(p, M["horn"], base - D.HU * 0.05 * D.HS, [base + (D.HU * 0.8 + D.HF * 0.25) * D.HS * c["nose_horn"],
                                                              base + (D.HU * 1.3 - D.HF * 0.1) * D.HS * c["nose_horn"]], 0.22 * D.HS, "head")
            p.object(arm, sharp=50)
        return arm
    return build, look


OTHERS = {
    "wyvern": dict(look="a wyvern: a 5 m two-legged dragon whose forelimbs are its great leathery wings, dark brown-green scales, a "
                        "long neck, a toothy narrow head without horns, a long tail ending in a barbed scorpion stinger",
                   d=dict(height=1.7, length=1.25, bulk=1.25, neck=1.3, head=1.3, leg_r=1.7, paws=1.4, tail=3.2, wing_span=2.4, wing_arms=True,
                          horns="none", spikes=0.5, tail_tip="spikes", snout=1.1),
                   c=dict(base=(0.06, 0.07, 0.035), dark=(0.015, 0.018, 0.01), pale=(0.3, 0.28, 0.18), membrane=(0.12, 0.08, 0.04),
                          horn=((0.1, 0.08, 0.05), (0.5, 0.45, 0.35)), eye=(0.85, 0.6, 0.05))),
    "dragon-turtle": dict(look="a dragon turtle: a 15 m sea dragon with a vast domed shell of dark green plates ridged with spikes, a "
                                "long scaly neck, a horned dragon head, thick flippered legs, a long tail",
                          d=dict(height=3.5, length=4.0, bulk=2.2, neck=2.6, head=1.5, leg_r=2.4, paws=1.8, tail=4.5, wing_span=1.0, wings=0.0,
                                 horns="swept", spikes=0.7, tail_tip="spikes", snout=1.0, shell=1.0),
                          c=dict(base=(0.05, 0.1, 0.06), dark=(0.012, 0.025, 0.015), pale=(0.4, 0.42, 0.25), membrane=(0.05, 0.1, 0.06),
                                 horn=((0.12, 0.1, 0.06), (0.6, 0.55, 0.4)), eye=(0.9, 0.7, 0.1))),
    "hydra": dict(look="a hydra: a 6 m reptilian body on four squat legs with five long serpentine necks, each ending in a snarling "
                        "horned head, mottled green-bronze scales and a pale belly",
                  d=dict(height=1.8, length=1.6, bulk=1.7, neck=1.9, head=1.0, leg_r=2.0, paws=1.5, tail=2.6, wing_span=1.0, wings=0.0,
                         horns="none", spikes=0.5, tail_tip="spikes", snout=1.0, neck_r=0.65, heads=(-0.8, -0.4, 0.0, 0.4, 0.8)),
                  c=dict(base=(0.08, 0.1, 0.03), dark=(0.02, 0.025, 0.01), pale=(0.45, 0.4, 0.22), membrane=(0.05, 0.08, 0.03),
                         horn=((0.1, 0.08, 0.05), (0.55, 0.5, 0.38)), eye=(0.9, 0.6, 0.05))),
    "pseudodragon": dict(look="a pseudodragon: a cat-sized dragon with red-brown scales, a small horned head, big amber eyes, "
                              "delicate wings and a long tail ending in a stinger barb",
                         d=dict(height=0.22, length=0.2, bulk=1.1, neck=0.13, head=1.6, leg_r=1.6, paws=1.3, tail=0.5, wing_span=2.4,
                                horns="swept", spikes=0.6, tail_tip="spade", snout=0.8),
                         c=dict(base=(0.22, 0.06, 0.025), dark=(0.06, 0.02, 0.01), pale=(0.55, 0.35, 0.15), membrane=(0.3, 0.12, 0.05),
                                horn=((0.15, 0.1, 0.06), (0.55, 0.45, 0.3)), eye=(0.9, 0.55, 0.05))),
}


def make_other(mid):
    E = OTHERS[mid]; dd, c = E["d"], E["c"]
    look = f"{mid.capitalize()} (SRD 5.2.1), built in Blender: {E['look']}."

    def build(fast):
        u = dd["height"] / 0.8
        pre = mid[:3].capitalize()
        D = Dragon(pre, fast=fast, height=dd["height"], length=dd["length"], bulk=dd["bulk"], chest=1.2, waist=0.9, neck=dd["neck"], neck_up=40.0,
                   neck_r=dd.get("neck_r", 1.2), head=dd["head"], head_down=8.0, legs="digitigrade", leg_r=dd["leg_r"], paws=dd["paws"], stance=1.3, forearm_clear=1.0,
                   tail=dd["tail"], tail_r=1.4, tail_droop=30.0, tail_lift=12.0, tail_bones=9, snout=dd["snout"], horns=dd["horns"],
                   wings=dd.get("wings", 1.0), wing_span=dd["wing_span"], wing_fold=0.45, wing_arms=dd.get("wing_arms", False), spikes=dd["spikes"],
                   tail_tip=dd["tail_tip"], scale_size=1.0)
        M = {"skin": scale_mat(f"{pre}_Hide", c["base"], c["dark"], c["pale"], size=1.0, metal=0.1, rough=0.4, scale=u),
             "membrane": membrane_mat(f"{pre}_Membrane", c["membrane"], tuple(x * 0.5 for x in c["membrane"]), scale=u),
             "horn": horn_mat(f"{pre}_Horn", *c["horn"]),
             "claw": horn_mat(f"{pre}_Claw", c["horn"][0], (0.03, 0.03, 0.03)),
             "teeth": K.flat(f"{pre}_Teeth", (0.75, 0.7, 0.58), 0.3),
             "eye": K.eye(f"{pre}_Eye", c["eye"], white=tuple(x * 0.6 for x in c["eye"]), size=1.9)}
        if dd.get("shell"):                                        # a domed shell of plates over the back
            sc = np.array([0, (D.Ys + D.Yh) / 2, D.height * 0.95])
            D.S.add(K.ellipsoid(sc, (0.34 * D.u * dd["bulk"] ** 0.5, (D.Yh - D.Ys) * 0.75 + 0.2 * D.u, 0.32 * D.u)), 0.08 * D.u, "spine_02", 0.3 * D.u)
            for k in range(12):
                a = 2 * np.pi * k / 12
                q = sc + np.array([np.cos(a) * 0.3 * D.u, np.sin(a) * ((D.Yh - D.Ys) * 0.6), 0.22 * D.u])
                D.S.add(K.cone(q, q + np.array([0, 0, 0.14 * D.u]), 0.06 * D.u, 0.005 * D.u), 0.03 * D.u, "spine_02", 0.1 * D.u)
        if dd.get("heads"):                                        # copies of the neck and head side by side, fanned out
            probe = np.array([D.hp(f, x, z) for f in (0.0, 1.0, 2.0) for x in (-0.5, 0, 0.5) for z in (-0.4, 0, 0.4)]).astype(K.F)
            offs = [np.array([dx * D.u, -abs(dx) * 0.2 * D.u, -abs(dx) * 0.25 * D.u]) for dx in dd["heads"]]
            ops = []
            for o in D.S.ops:
                headish = (o[0] == "u" and (o[3] or "").startswith(("neck", "head", "jaw"))) or (o[0] == "c" and float(np.min(o[1](probe))) < 0.0)
                if headish:
                    for dv in offs:
                        ops.append((o[0], (lambda P, f=o[1], dv=dv: f(P - dv.astype(P.dtype))), o[2], o[3], o[4]))
                else:
                    ops.append(o)
            D.S.ops = ops
            r_ = 0.09 * D.u * dd.get("neck_r", 1.0) * 1.3
            for dv in offs:                                        # bridge each neck's root back to the chest
                n1 = D.NECK[1] + dv
                D.S.add(K.cone(D.NECK[0] - np.array([0, -0.05, 0.05]) * D.u, n1, r_ * 1.4, r_), 0.08 * D.u, "neck_01", 0.2 * D.u)
            D.EYES = [(c + dv, look, er) for dv in offs for c, look, er in D.EYES]
            box0 = D.box
            mx = max(abs(x) for x in dd["heads"]) * D.u
            D.box = lambda pad=None, box0=box0, mx=mx: (lambda lh: (lh[0] - np.array([mx, 0, 0.3 * mx]), lh[1] + np.array([mx, 0, 0])))(box0(pad))
        arm = K.armature(f"{pre}_Rig", D.bones())
        D.build(arm, M)
        return arm
    return build, look
