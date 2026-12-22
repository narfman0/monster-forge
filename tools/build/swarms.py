"""Swarms for creatures built in code: one cluster mesh of many small creatures on a single root bone (the forge's swarm
rig: tools/blender_clips.py bobs, jitters, surges and collapses the root; a game spreads units itself).

A recipe is two lines:   from swarms import make;  build, LOOK = make("swarm-of-rats")

Each unit is a little SDF creature meshed once, then scattered with random position, heading, scale and pose (flyers in
a loose cloud above the floor, crawlers in a heap on it).
"""
import math
import numpy as np
import kit as K
from kit import A, Shape, Part, sphere, ellipsoid, cone, chain, unit

SWARMS = {
    "swarm-of-rats": dict(look="a seething heap of thirty grey-brown rats with naked pink tails, crawling over one another",
                          unit="rat", n=50, radius=0.65, fly=False, size=0.22, col=((0.05, 0.04, 0.035), (0.2, 0.12, 0.1))),
    "swarm-of-bats": dict(look="a whirling cloud of forty small brown bats with leathery wings", unit="bat", n=42, radius=1.4, fly=True,
                          size=0.25, col=((0.07, 0.05, 0.04), (0.1, 0.06, 0.05))),
    "swarm-of-insects": dict(look="a buzzing cloud of beetles and wasps: glossy black-green carapaces, translucent wings", unit="insect",
                             n=60, radius=0.75, fly=True, size=0.06, col=((0.02, 0.05, 0.03), (0.6, 0.6, 0.55))),
    "swarm-of-ravens": dict(look="a flapping mob of twenty black ravens with glossy blue-black feathers and heavy beaks", unit="raven",
                            n=22, radius=0.8, fly=True, size=0.45, col=((0.015, 0.015, 0.02), (0.02, 0.02, 0.02))),
    "swarm-of-venomous-snakes": dict(look="a writhing knot of brown-and-olive vipers with diamond-marked backs", unit="snake",
                                     n=16, radius=0.7, fly=False, size=0.9, col=((0.15, 0.12, 0.05), (0.5, 0.42, 0.3))),
    "swarm-of-piranhas": dict(look="a churning school of silver piranhas with red bellies and toothy underbites", unit="fish",
                              n=30, radius=0.75, fly=True, size=0.28, col=((0.3, 0.32, 0.33), (0.45, 0.06, 0.02))),
    "swarm-of-crawling-claws": dict(look="a scuttling mass of severed, withered grey hands crawling on their fingertips", unit="claw",
                                    n=24, radius=0.65, fly=False, size=0.2, col=((0.11, 0.095, 0.085), (0.08, 0.07, 0.06))),
}


def _unit(kind, L):
    """One unit, about L long along -Y, sitting on z=0 (flyers centred on z=0). Returns (Shape, sheets[(V, F)], box)."""
    s = Shape(); sheets = []
    if kind == "rat":
        s.add(ellipsoid((0, 0, 0.18 * L), (0.16 * L, 0.32 * L, 0.16 * L)), 0.05 * L)
        s.add(cone((0, -0.28 * L, 0.2 * L), (0, -0.55 * L, 0.12 * L), 0.11 * L, 0.03 * L), 0.05 * L)
        for sg in (1, -1):
            s.add(ellipsoid((sg * 0.07 * L, -0.33 * L, 0.3 * L), (0.05 * L, 0.02 * L, 0.05 * L)), 0.01 * L)
        tail = K.smooth_path(np.array([[0, 0.3, 0.12], [0.1, 0.6, 0.05], [0.25, 0.85, 0.03], [0.2, 1.05, 0.02]]) * L, 12)
        s.add(chain(tail, np.linspace(0.035, 0.01, 12) * L), 0.01 * L)
    elif kind == "bat":
        s.add(ellipsoid((0, 0, 0), (0.12 * L, 0.2 * L, 0.11 * L)), 0.04 * L)
        s.add(sphere((0, -0.2 * L, 0.03 * L), 0.08 * L), 0.03 * L)
        for sg in (1, -1):
            s.add(cone((sg * 0.04 * L, -0.22 * L, 0.08 * L), (sg * 0.07 * L, -0.2 * L, 0.18 * L), 0.03 * L, 0.005 * L), 0.01 * L)
            G = np.array([[(sg * (0.1 + 0.9 * a) * L, (-0.1 + 0.45 * b * (1 - 0.4 * a)) * L, 0.12 * L * a * (1 - b)) for b in np.linspace(0, 1, 6)]
                          for a in np.linspace(0, 1, 8)])
            sheets.append(K.sheet(G, 0.008 * L, flip=sg < 0))
    elif kind == "insect":
        s.add(ellipsoid((0, 0.05 * L, 0), (0.12 * L, 0.22 * L, 0.1 * L)), 0.03 * L)
        s.add(ellipsoid((0, -0.22 * L, 0.01 * L), (0.09 * L, 0.1 * L, 0.08 * L)), 0.03 * L)
        s.add(sphere((0, -0.35 * L, 0.02 * L), 0.07 * L), 0.02 * L)
        for sg in (1, -1):
            for k in range(3):
                y = (-0.28 + 0.12 * k) * L
                s.add(chain(np.array([[sg * 0.06 * L, y, -0.03 * L], [sg * 0.2 * L, y, 0.0], [sg * 0.3 * L, y + 0.04 * L, -0.12 * L]]), [0.015 * L, 0.012 * L, 0.006 * L]), 0.005 * L)
            G = np.array([[(sg * (0.05 + 0.5 * a) * L, (-0.2 + 0.5 * b) * L * (1 - 0.3 * a), 0.1 * L) for b in np.linspace(0, 1, 5)] for a in np.linspace(0, 1, 6)])
            sheets.append(K.sheet(G, 0.004 * L, flip=sg < 0))
    elif kind == "raven":
        s.add(ellipsoid((0, 0, 0), (0.13 * L, 0.3 * L, 0.13 * L)), 0.05 * L)
        s.add(sphere((0, -0.3 * L, 0.06 * L), 0.09 * L), 0.04 * L)
        s.add(cone((0, -0.37 * L, 0.06 * L), (0, -0.52 * L, 0.03 * L), 0.04 * L, 0.006 * L), 0.01 * L)
        s.add(ellipsoid((0, 0.38 * L, 0.0), (0.08 * L, 0.16 * L, 0.02 * L)), 0.02 * L)
        for sg in (1, -1):
            G = np.array([[(sg * (0.1 + 0.85 * a) * L, (-0.12 + 0.4 * b * (1 - 0.35 * a) + 0.1 * a) * L, 0.15 * L * math.sin(math.pi * a * 0.7))
                           for b in np.linspace(0, 1, 6)] for a in np.linspace(0, 1, 9)])
            sheets.append(K.sheet(G, 0.012 * L, flip=sg < 0))
    elif kind == "snake":
        t = np.linspace(0, 1, 30)
        P = np.stack([0.12 * np.sin(t * 9.0) * L, (t - 0.5) * 0.8 * L, 0.03 * L + 0.0 * t], 1)
        P[:4, 2] += np.linspace(0.12, 0.0, 4) * L
        s.add(chain(P[::-1], np.interp(np.linspace(0, 1, 30), [0, 0.1, 0.7, 1], [0.03, 0.03, 0.025, 0.006]) * L), 0.01 * L)
        s.add(ellipsoid(P[0] + np.array([0, -0.03 * L, 0]), (0.035 * L, 0.05 * L, 0.025 * L)), 0.01 * L)
    elif kind == "fish":
        s.add(ellipsoid((0, 0, 0), (0.08 * L, 0.32 * L, 0.24 * L)), 0.05 * L)
        s.add(ellipsoid((0, 0.36 * L, 0), (0.02 * L, 0.12 * L, 0.18 * L)), 0.03 * L)
        s.add(ellipsoid((0, 0.05 * L, 0.24 * L), (0.015 * L, 0.12 * L, 0.08 * L)), 0.02 * L)
        s.cut(ellipsoid((0, -0.32 * L, -0.05 * L), (0.05 * L, 0.05 * L, 0.01 * L)), 0.01 * L)
    elif kind == "claw":
        s.add(ellipsoid((0, 0, 0.12 * L), (0.22 * L, 0.26 * L, 0.07 * L)), 0.05 * L)
        for k in range(5):
            a = math.radians(-60 + 30 * k) if k else math.radians(-100)
            base = np.array([math.sin(a) * 0.2, -math.cos(a) * 0.22, 0.12]) * L
            tip = base + np.array([math.sin(a) * 0.3, -math.cos(a) * 0.3, -0.12]) * L
            knuckle = (base + tip) / 2 + np.array([0, 0, 0.1 * L])
            s.add(chain(np.array([base, knuckle, tip]), [0.045 * L, 0.04 * L, 0.025 * L]), 0.02 * L)
        s.add(cone((0, 0.25 * L, 0.14 * L), (0, 0.4 * L, 0.2 * L), 0.1 * L, 0.09 * L), 0.04 * L)      # the stump of the wrist
    lo = np.array([-0.6, -0.7, -0.3]) * L; hi = np.array([0.6, 1.1, 0.5]) * L
    if kind == "snake":
        lo = np.array([-0.3, -0.6, -0.05]) * L; hi = np.array([0.3, 0.6, 0.25]) * L
    return s, sheets, (lo, hi)


def make(mid):
    E = SWARMS[mid]
    look = f"{mid.replace('-', ' ').capitalize()} (SRD 5.2.1), built in Blender: {E['look']}."

    def build(fast):
        pre = "".join(w[0].upper() for w in mid.split("-"))[:3]
        L = E["size"]
        s, sheets, (lo, hi) = _unit(E["unit"], L)
        V0, Q0 = s.mesh(lo, hi, L * (0.04 if fast else 0.022), band=6)
        Nn = K.vertex_normals(V0, Q0)
        under = np.clip(-Nn[:, 2], 0, 1)
        body, belly = E["col"]
        if E["unit"] == "snake":
            from dragon import scale_mat
            mat = scale_mat(f"{pre}_Skin", body, tuple(c * 0.3 for c in body), belly, size=1.0, metal=0.0, rough=0.4, scale=L * 0.1)
        elif E["unit"] in ("fish",):
            from swimmer import fish_mat
            mat = fish_mat(f"{pre}_Skin", body, belly, scales=400.0 / L)
        elif E["unit"] == "insect":
            mat = K.flat(f"{pre}_Shell", body, 0.25, coat=0.9)
        elif E["unit"] == "claw":
            mat = K.skin(f"{pre}_Skin", body, wrinkles=1.0, blotch=0.8)
        else:
            mat = K.fur_mat(f"{pre}_Fur", base=body, dark=tuple(c * 0.4 for c in body), pale=belly)
        wing = K.glass(f"{pre}_Wing", (0.8, 0.82, 0.78), rough=0.2) if E["unit"] == "insect" else mat
        rng = np.random.default_rng(7)
        R = E["radius"]
        n = E["n"] if not fast else max(8, E["n"] // 2)
        arm = K.armature(f"{pre}_Rig", [("root", None, (0, 0, 0), (0, -0.3 * R, 0), (0, 0, 1), True)])
        p = Part(f"{pre}_Swarm")
        for i in range(n):
            if E["fly"]:
                r = R * rng.uniform(0.1, 1.0) ** 0.5; a = rng.uniform(0, 2 * math.pi)
                pos = np.array([math.cos(a) * r, math.sin(a) * r * 0.8, R * 0.35 + rng.uniform(0, R * 0.9)])
                rot = K.rotz(rng.uniform(0, 360)) @ K.roty(rng.uniform(-25, 25)) @ K.rotx(rng.uniform(-20, 20))
            else:                                                     # a heap: denser and higher in the middle
                r = R * rng.uniform(0, 1.0) ** 0.7; a = rng.uniform(0, 2 * math.pi)
                pos = np.array([math.cos(a) * r, math.sin(a) * r, max(0.0, (1 - r / R)) * L * 0.9 * rng.uniform(0.3, 1.0)])
                rot = K.rotz(rng.uniform(0, 360)) @ K.rotx(rng.uniform(-12, 12) * (1 - r / R))
            sc = rng.uniform(0.85, 1.15)
            M = rot.copy(); M[:3, :3] *= sc; M[:3, 3] = pos
            n_ = len(V0)
            p.add((V0, Q0), mat, bone="root", M=M, attrs={"tone": np.clip(0.55 - 0.4 * under, 0, 1), "groove": np.full(n_, 0.4), "bare": np.zeros(n_),
                                                         "accent": np.zeros(n_), "belly": under, "under": under})
            for SV, SF in sheets:
                p.add((SV, SF), wing, bone="root", M=M)
        p.object(arm)
        return arm
    return build, look
