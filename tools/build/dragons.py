"""The SRD's true dragons (ten colours x four ages), the pseudodragon and the wyvern as settings of tools/build/dragon.py.

A recipe is two lines:   from dragons import make;  build, LOOK = make("red", "young")
Colours (base, dark, pale belly, membrane, horn root and tip, eye), head features and habits per colour; age sets
proportions (a wyrmling is all head and feet, an ancient heavy, long and spiked) and sizes (QA rescales to the
registry's scale_m anyway).
"""
import math
import numpy as np
import kit as K
from kit import sstep
from dragon import Dragon, scale_mat, membrane_mat, horn_mat

COLOURS = {
    # signature heads (classic depictions): each colour's horns, frill, crest and face are its own; dragon.py DRAGON has
    # the parameters. cheek = cheek spikes, chin = chin spikes (both grow with age)
    "black": dict(look="glossy black scales with a purple-grey belly, thick horns curving forward beside a gaunt, skull-like "
                       "face with deep eye sockets and sunken cheeks, acid-green eyes; a swamp hunter",
                  base=(0.02, 0.02, 0.022), dark=(0.006, 0.006, 0.008), pale=(0.12, 0.1, 0.12), membrane=(0.03, 0.025, 0.03),
                  horn=((0.08, 0.075, 0.07), (0.6, 0.58, 0.5)), eye=(0.45, 0.8, 0.1), metal=0.2, rough=0.25,
                  f=dict(horns="forward", horn_len=1.1, horn_r=1.25, skull_face=1.0, brow=1.35, snout=1.05, cheek_spikes=0.6)),
    "blue": dict(look="deep blue scales, a pale sky-blue belly, one great horn on the nose, swept-back frilled ears, "
                      "lightning-white eyes; a desert lord",
                 base=(0.02, 0.06, 0.2), dark=(0.008, 0.02, 0.07), pale=(0.35, 0.45, 0.6), membrane=(0.03, 0.08, 0.2),
                 horn=((0.25, 0.24, 0.22), (0.85, 0.85, 0.8)), eye=(0.75, 0.85, 1.0),
                 f=dict(horns="none", nose_horn=1.25, frill=1.6, frill_style="ears", frill_n=4, frill_web=1.0, cheek_spikes=0.0)),
    "brass": dict(look="burnished brass scales, a huge blade-like plate sweeping up and back from the head, short horns, "
                       "sand-coloured belly, amber eyes",
                  base=(0.45, 0.3, 0.1), dark=(0.2, 0.12, 0.04), pale=(0.6, 0.48, 0.28), membrane=(0.4, 0.22, 0.08),
                  horn=((0.5, 0.36, 0.15), (0.85, 0.75, 0.5)), eye=(0.9, 0.55, 0.1), metal=0.75, rough=0.3, tail="spade",
                  f=dict(horns="swept", horn_len=0.5, blade=1.2, snout=0.95, cheek_spikes=0.35)),
    "bronze": dict(look="bronze scales gone green at the edges, a ridged, webbed frill like a fin behind the jaw, ribbed "
                        "horns swept back, sea-green eyes; a coast guardian",
                   base=(0.32, 0.18, 0.06), dark=(0.12, 0.07, 0.03), pale=(0.45, 0.35, 0.2), membrane=(0.18, 0.2, 0.12),
                   horn=((0.25, 0.16, 0.07), (0.7, 0.6, 0.4)), eye=(0.2, 0.75, 0.5), metal=0.75, rough=0.32, accent=(0.1, 0.25, 0.18),
                   f=dict(horns="swept", horn_ribs=7, frill=1.5, frill_style="jaw", frill_n=6, frill_web=1.0, cheek_spikes=0.0)),
    "copper": dict(look="copper scales with turquoise patina on the edges, a broad flat forehead ridged across, two pairs of "
                        "segmented horns sweeping straight back, bright turquoise eyes; a trickster of the hills",
                   base=(0.4, 0.15, 0.05), dark=(0.15, 0.05, 0.02), pale=(0.55, 0.38, 0.25), membrane=(0.3, 0.1, 0.04),
                   horn=((0.3, 0.14, 0.06), (0.75, 0.6, 0.45)), eye=(0.1, 0.8, 0.75), metal=0.75, rough=0.3, accent=(0.08, 0.35, 0.3),
                   f=dict(horns="backswept", horn_count=4, horn_ribs=5, horn_len=1.1, horn_r=1.4, brow_plate=1.0, brow=1.2, snout=0.9, cheek_spikes=0.5)),
    "gold": dict(look="gleaming gold scales, a long sinuous neck and head, whisker-like tendrils from the nose and chin, a "
                      "flowing webbed frill down the cheeks, smooth swept horns, molten gold eyes",
                 base=(0.6, 0.42, 0.1), dark=(0.3, 0.18, 0.04), pale=(0.75, 0.6, 0.3), membrane=(0.55, 0.32, 0.08),
                 horn=((0.6, 0.45, 0.18), (0.95, 0.88, 0.6)), eye=(1.0, 0.7, 0.1), metal=0.85, rough=0.22, tail="spade", neck=1.15,
                 f=dict(horns="swept", horn_len=0.9, tendrils=1.0, frill=1.0, frill_style="cheek", frill_n=7, frill_web=1.0,
                        snout=1.1, cheek_spikes=0.0, neck_curve=0.5)),
    "green": dict(look="emerald scales with darker mottling, a webbed crest from the brow down the whole spine to the tail, "
                       "horns along the jaw, yellow-green belly, venom-yellow eyes; a forest schemer",
                  base=(0.04, 0.16, 0.05), dark=(0.01, 0.06, 0.02), pale=(0.4, 0.45, 0.15), membrane=(0.05, 0.14, 0.05),
                  horn=((0.1, 0.12, 0.07), (0.6, 0.6, 0.45)), eye=(0.8, 0.85, 0.1), spikes=1.3,
                  f=dict(horns="swept", horn_len=0.85, crest=1.1, fin=1.0, jaw_horns=1.0, cheek_spikes=0.0)),
    "red": dict(look="crimson scales, a burnt-orange belly, massive swept-back horns with black tips, a spiked frill behind "
                     "the cheeks, spikes down the cheeks and spine, smouldering orange eyes; a volcano tyrant",
                base=(0.17, 0.014, 0.008), dark=(0.05, 0.005, 0.004), pale=(0.45, 0.15, 0.04), membrane=(0.22, 0.025, 0.012),
                horn=((0.22, 0.18, 0.15), (0.03, 0.025, 0.02)), eye=(1.0, 0.45, 0.05),
                f=dict(horns="swept", horn_len=1.5, horn_r=1.3, frill=0.85, frill_style="spines", frill_n=5, frill_web=0.6, cheek_spikes=1.0)),
    "silver": dict(look="bright silver scales, one smooth plate-like frill arching behind the head, a parrot-like brow, pale "
                        "blue-grey belly, silver-blue eyes; a cloud-dweller",
                   base=(0.55, 0.57, 0.6), dark=(0.25, 0.27, 0.3), pale=(0.7, 0.72, 0.75), membrane=(0.35, 0.38, 0.45),
                   horn=((0.45, 0.47, 0.5), (0.85, 0.87, 0.9)), eye=(0.5, 0.7, 1.0), metal=0.85, rough=0.22, tail="spade",
                   f=dict(horns="swept", horn_len=0.75, frill=1.3, frill_style="plate", frill_n=11, brow=1.35, snout=0.95, cheek_spikes=0.0)),
    "white": dict(look="ice-white scales, a sleek, beaked head with a crest of spines along the skull, a spiked frill and "
                       "straight horns, a pale blue belly, frost-blue eyes; the smallest and most bestial, an arctic hunter",
                  base=(0.62, 0.66, 0.7), dark=(0.35, 0.42, 0.5), pale=(0.55, 0.65, 0.78), membrane=(0.5, 0.58, 0.68),
                  horn=((0.5, 0.55, 0.6), (0.9, 0.95, 1.0)), eye=(0.4, 0.75, 1.0),
                  f=dict(horns="straight", horn_len=0.8, crest=0.9, frill=0.75, frill_style="spines", frill_n=6, snout=0.85, cheek_spikes=0.6)),
}
# age: proportions and sizes; horn_dev grows the horns and spikes (a wyrmling is smooth, an ancient heavily horned)
AGES = {
    "wyrmling": dict(height=0.7, length=0.62, neck=0.55, head=1.55, tail=1.0, bulk=1.5, wing_span=1.2, horn_len=0.55, spikes=0.6,
                     paws=1.25, scale_size=0.7, horn_dev=0.0, rows=1),
    "young": dict(height=1.4, length=1.35, neck=1.2, head=2.4, tail=2.4, bulk=1.7, wing_span=2.8, horn_len=0.95, spikes=1.0,
                  paws=1.6, scale_size=1.0, horn_dev=0.35, rows=1),
    "adult": dict(height=2.6, length=2.6, neck=2.5, head=4.2, tail=4.6, bulk=1.8, wing_span=5.6, horn_len=1.15, spikes=1.25,
                  paws=2.6, scale_size=1.6, horn_dev=0.7, rows=1),
    "ancient": dict(height=5.0, length=5.1, neck=5.0, head=7.6, tail=9.5, bulk=1.9, wing_span=11.5, horn_len=1.35, spikes=1.5,
                    paws=4.8, scale_size=2.6, horn_dev=1.0, rows=2),
}


def make(colour, age):
    c = COLOURS[colour]; a = AGES[age]
    look = f"{age.capitalize()} {colour} dragon (SRD 5.2.1), built in Blender: {c['look']}."

    def build(fast):
        u = a["height"] / 0.8
        hd = a["horn_dev"]
        f = dict(c["f"])
        f["horn_len"] = a["horn_len"] * f.get("horn_len", 1.0)
        f["cheek_spikes"] = f.get("cheek_spikes", 0.6) * (0.35 + 0.65 * min(1.0, hd / 0.7))
        f["frill"] = f.get("frill", 0.0) * (0.75 + 0.25 * hd)
        f["blade"] = f.get("blade", 0.0) * (0.8 + 0.2 * hd)
        f["nose_horn"] = f.get("nose_horn", 0.0) * (0.7 + 0.5 * hd)
        f["chin_spikes"] = f.get("chin_spikes", 0.0) + (0.5 if age == "ancient" and not f.get("tendrils") else 0.0)
        D = Dragon(colour.capitalize()[:3], fast=fast, height=a["height"], length=a["length"], bulk=a["bulk"], chest=1.25,
                   waist=0.9, neck=a["neck"] * c.get("neck", 1.0), neck_up=40.0, neck_r=1.3, head=a["head"] / u,
                   head_down=8.0, legs="digitigrade", leg_r=1.8, paws=a["paws"] / u * 1.25, stance=1.4, forearm_clear=1.0,
                   tail=a["tail"], tail_r=1.6, tail_droop=35.0, tail_lift=12.0, tail_bones=9,
                   wings=1.0, wing_span=a["wing_span"] / u * 1.45, wing_fold=0.45, spikes=a["spikes"] * c.get("spikes", 1.0),
                   spike_rows=a["rows"], horn_dev=hd, tail_tip=c.get("tail", "spikes"), scale_size=a["scale_size"], **f)
        M = {"skin": scale_mat(f"{D.prefix}_Hide", c["base"], c["dark"], c["pale"], accent=c.get("accent"), size=1.0,
                               metal=c.get("metal", 0.15), rough=c.get("rough", 0.38), scale=u),
             "membrane": membrane_mat(f"{D.prefix}_Membrane", c["membrane"], tuple(x * 0.5 for x in c["membrane"]), scale=u),
             "horn": horn_mat(f"{D.prefix}_Horn", *c["horn"]),
             "claw": horn_mat(f"{D.prefix}_Claw", c["horn"][0], (0.03, 0.03, 0.03)),
             "teeth": K.flat(f"{D.prefix}_Teeth", (0.75, 0.7, 0.58), 0.3),
             "eye": K.eye(f"{D.prefix}_Eye", c["eye"], white=tuple(x * 0.6 for x in c["eye"]), size=1.9)}
        arm = K.armature(f"{D.prefix}_Rig", D.bones())
        D.build(arm, M)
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
                  d=dict(height=1.8, length=1.6, bulk=1.7, neck=1.9, head=1.0, leg_r=2.0, paws=1.5, tail=2.6, wing_span=1.0, wings=0.0, stance=1.55,
                         horns="none", spikes=0.5, tail_tip="spikes", snout=1.0, neck_r=0.62,
                         # per head: root offset across the shoulders (x u), yaw and pitch of its neck, extra head turn (deg)
                         heads=((-0.28, -35, -5, -10), (-0.14, -16, 7, 6), (0.0, 0, 0, 0), (0.14, 18, 4, -6), (0.28, 37, -7, 12))),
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
                   neck_r=dd.get("neck_r", 1.2), head=dd["head"], head_down=8.0, legs="digitigrade", leg_r=dd["leg_r"], paws=dd["paws"], stance=dd.get("stance", 1.3), forearm_clear=1.0,
                   tail=dd["tail"], tail_r=1.4, tail_droop=30.0, tail_lift=12.0, tail_bones=9, snout=dd["snout"], horns=dd["horns"],
                   cheek_spikes=0.0 if dd["horns"] == "none" else 1.0,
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
        if dd.get("heads"):
            _hydra_heads(D, dd["heads"])
        arm = K.armature(f"{pre}_Rig", D.bones())
        D.build(arm, M)
        return arm
    return build, look


def _rot(yaw, pitch):
    """Turn by `yaw` about Z (toward +X for a head facing -Y), then tip the nose up by `pitch` (radians)."""
    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1.0]])
    Rx = np.array([[1.0, 0, 0], [0, cp, sp], [0, -sp, cp]])
    return Rz @ Rx


def _hydra_heads(D, heads):
    """Copies of the neck and head fanned out from a shared root across the shoulders. Every copy rides the one neck
    chain, so a copy's joints must stay close to the chain's pivots or skinning tears them (a neck slid sideways and
    down tore 10-12x): the fan is a sideways shear growing with the distance forward of the root (joints move along X,
    which the neck's nodding does not see), each head turned about its own joint, and the copies' weight blends
    widened in step with how far they sit from the chain."""
    u = D.u
    N0, N2 = D.NECK[0].copy(), D.N2.copy()
    w_ = 0.08 * u

    def g(y):                                                   # distance forward of the neck root, soft at the root
        z = (N0[1] - y) / w_
        return w_ * np.logaddexp(0.0, z)

    spec = []
    for xr, yaw, pitch, turn in heads:
        sh, tp = math.tan(math.radians(yaw)), math.tan(math.radians(pitch))
        off = np.array([xr * u, 0.0, 0.0])
        g2 = float(g(N2[1]))
        Dh = off + np.array([sh * g2, 0.0, tp * g2])
        R = _rot(math.atan(sh) + math.radians(turn), math.atan(tp))
        spec.append((sh, tp, off, Dh, R))

    def neck_f(f, sh, tp, off):
        def h(P):
            Q = P - off.astype(P.dtype)
            gy = g(Q[:, 1]).astype(P.dtype)
            Q = Q.copy(); Q[:, 0] -= sh * gy; Q[:, 2] -= tp * gy
            return f(Q)
        return h

    def head_f(f, Dh, R):
        c = (N2 + Dh).astype(K.F); Rt = R.astype(K.F); n2 = N2.astype(K.F)
        return lambda P: f((P - c) @ Rt + n2)                   # R^T (P - c) + N2, row vectors

    def head_x(q, Dh, R):
        return R @ (np.asarray(q) - N2) + N2 + Dh

    probe = np.array([D.hp(f, x, z) for f in (0.0, 1.0, 2.0) for x in (-0.5, 0, 0.5) for z in (-0.4, 0, 0.4)]).astype(K.F)
    ops = []
    for o in D.S.ops:
        bone = o[3] or ""
        if o[0] == "u" and bone.startswith("neck"):
            i = int(bone.split("_")[1])
            at = (D.NECK[i - 1] + D.NECK[i]) / 2
            for sh, tp, off, Dh, R in spec:
                mis = float(np.linalg.norm(off + np.array([sh, 0, tp]) * float(g(at[1]))))
                ops.append((o[0], neck_f(o[1], sh, tp, off), o[2], o[3], o[4] + 0.5 * mis))
        elif (o[0] == "u" and bone.startswith(("head", "jaw"))) or (o[0] == "c" and float(np.min(o[1](probe))) < 0.0):
            for sh, tp, off, Dh, R in spec:
                ops.append((o[0], head_f(o[1], Dh, R), o[2], o[3], o[4] + 0.5 * float(np.linalg.norm(Dh))))
        else:
            ops.append(o)
    D.S.ops = ops
    xs = max(abs(h[0]) for h in heads) * u
    r0 = 0.12 * u * D.neck_r * math.sqrt(D.bulk)
    # broad shoulders the necks rise from, and each neck's own root blend into them (no bars between the necks)
    D.S.add(K.ellipsoid(N0 + np.array([0, 0.12 * u, -0.12 * u]), (xs + 0.12 * u, 0.24 * u, 0.17 * u)), 0.1 * u, "chest", 0.15 * u)
    for sh, tp, off, Dh, R in spec:
        D.S.add(K.cone(N0 + off * 0.75 + np.array([0, 0.1 * u, -0.12 * u]), N0 + off + np.array([sh, 0, tp]) * 0.05 * u, r0 * 1.35, r0),
                0.06 * u, "chest", 0.1 * u)
    D.EYES = [(head_x(c, Dh, R), R @ look, er) for sh, tp, off, Dh, R in spec for c, look, er in D.EYES]
    D.MOUTH = [np.array([head_x(q, Dh, R) for q in m]) for sh, tp, off, Dh, R in spec for m in D.MOUTH]
    ends = np.array([head_x(D.hp(f, x, z), Dh, R) for sh, tp, off, Dh, R in spec for f in (-0.5, 2.8 * D.snout) for x in (-0.6, 0.6) for z in (-0.6, 0.8)])
    box0 = D.box

    def box(pad=None):
        lo, hi = box0(pad)
        lo = np.minimum(lo, ends.min(0) - 0.1 * u); hi = np.maximum(hi, ends.max(0) + 0.1 * u)
        lo[0] = -max(-lo[0], hi[0]); hi[0] = -lo[0]; lo[2] = -0.01
        return lo, hi
    D.box = box
