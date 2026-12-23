"""Swarms for creatures built in code: one cluster mesh of many small creatures on a single root bone (the forge's swarm
rig: tools/blender_clips.py bobs, jitters, surges and collapses the root; a game spreads units itself).

A recipe is two lines:   from swarms import make;  build, LOOK = make("swarm-of-rats")

Each unit is a little SDF creature meshed once, then scattered with random position, heading, scale and pose (flyers in
a loose cloud above the floor, crawlers in a heap on it). Kit colours are linear: the fast looks are bright, so dark
hides need values around 0.02-0.05 (below ~0.01 the bake goes flat).
"""
import math
import numpy as np
import kit as K
from kit import A, Shape, Part, sphere, ellipsoid, cone, chain, unit, sstep

# col: (body, belly) for most units; extra keys per unit (see build). pile: how high a crawler heap grows (m);
# tilt: max pitch of a crawler on the heap (deg); grid: meshing step as a fraction of the unit length (full build).
SWARMS = {
    "swarm-of-rats": dict(look="a seething heap of thirty grey-brown rats with naked pink tails, crawling over one another",
                          unit="rat", n=50, radius=0.65, fly=False, size=0.22, col=((0.05, 0.04, 0.035), (0.2, 0.12, 0.1)),
                          bare=(0.26, 0.11, 0.1), pile=0.18),
    "swarm-of-bats": dict(look="a whirling cloud of forty small dark brown-black bats with furry bodies and leathery wings", unit="bat",
                          n=42, radius=1.4, fly=True, size=0.25, col=((0.028, 0.02, 0.015), (0.042, 0.03, 0.022)),
                          wing=(0.026, 0.017, 0.013), vein=(0.012, 0.008, 0.006)),
    "swarm-of-insects": dict(look="a buzzing cloud of beetles and wasps: glossy black-green carapaces, yellow-banded wasps, smoky wings",
                             unit="insect", n=44, radius=0.75, fly=True, size=0.1, col=((0.02, 0.04, 0.025), (0.3, 0.17, 0.005)),
                             wing=(0.12, 0.12, 0.105), vein=(0.02, 0.02, 0.018), grid=0.016),
    "swarm-of-ravens": dict(look="a flapping mob of twenty black ravens with glossy blue-black feathers and heavy beaks", unit="raven",
                            n=22, radius=0.8, fly=True, size=0.45, col=((0.015, 0.015, 0.02), (0.02, 0.02, 0.02))),
    "swarm-of-venomous-snakes": dict(look="a writhing knot of olive-brown vipers with dark diamond-marked backs and cream bellies", unit="snake",
                                     n=16, radius=0.7, fly=False, size=0.9, col=((0.07, 0.058, 0.024), (0.16, 0.13, 0.07)),
                                     dark=(0.012, 0.009, 0.005), pile=0.06, tilt=4, grid=0.012),
    "swarm-of-piranhas": dict(look="a churning school of piranhas: silver-grey olive backs, red-orange bellies and toothy underbites",
                              unit="fish", n=30, radius=0.75, fly=True, size=0.28, col=((0.09, 0.1, 0.08), (0.3, 0.045, 0.008)),
                              teeth=(0.7, 0.68, 0.6), grid=0.016, roll=10),
    "swarm-of-crawling-claws": dict(look="a scuttling mass of severed, withered grey hands crawling on their fingertips", unit="claw",
                                    n=24, radius=0.65, fly=False, size=0.2, col=((0.075, 0.07, 0.058), (0.06, 0.055, 0.045)),
                                    stump=(0.07, 0.012, 0.009), pile=0.16),
}


def _snake_path(L):
    t = np.linspace(0, 1, 30)
    P = np.stack([0.12 * np.sin(t * 9.0) * L, (t - 0.5) * 0.8 * L, 0.038 * L + 0.0 * t], 1)
    P[:4, 2] += np.linspace(0.12, 0.0, 4) * L                 # the head end (P[0], toward -Y) rears up
    return P


def _snake_radii(L):
    return np.interp(np.linspace(0, 1, 30), [0, 0.1, 0.7, 1], [0.036, 0.039, 0.032, 0.008]) * L


def _teeth(L):
    """Piranha teeth: (base, tip, radius) on the rim of the jutting lower jaw, pointing up."""
    out = []
    for k, x in enumerate(np.linspace(-0.045, 0.045, 5)):
        y = -0.43 + 0.05 * (abs(x) / 0.045) ** 2
        out.append((np.array([x, y, -0.07]) * L, np.array([x * 0.9, y - 0.005, -0.015]) * L, 0.02 * L))
    return out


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
        s.add(cone((0, -0.25 * L, 0.01 * L), (0, -0.3 * L, 0.0), 0.04 * L, 0.025 * L), 0.02 * L)   # snout
        for sg in (1, -1):
            s.add(cone((sg * 0.04 * L, -0.22 * L, 0.08 * L), (sg * 0.08 * L, -0.19 * L, 0.2 * L), 0.035 * L, 0.005 * L), 0.01 * L)
            s.add(chain(np.array([[sg * 0.05 * L, 0.12 * L, -0.04 * L], [sg * 0.07 * L, 0.26 * L, -0.06 * L]]), [0.025 * L, 0.012 * L]), 0.01 * L)
        # both wings as ONE sheet through the body: arm along the leading edge, membrane scalloped between the finger tips
        G = []
        for a in np.linspace(-1, 1, 33):
            u = abs(a)
            le = (-0.1 - 0.1 * math.sin(math.pi * min(1.0, u * 1.1))) * L
            c = 0.5 * L * (1 - 0.55 * u) * (0.5 + 0.5 * abs(math.cos(3 * math.pi * u))) * (1 - 0.8 * u ** 6)
            z = 0.12 * L * math.sin(math.pi * u * 0.8)
            G.append([(a * 1.05 * L, le + c * b, z * (1 - 0.5 * b) - 0.03 * L * math.sin(math.pi * b) * u) for b in np.linspace(0, 1, 6)])
        sheets.append(K.sheet(np.array(G), 0.008 * L))
    elif kind == "insect":
        s.add(ellipsoid((0, 0.12 * L, 0), (0.11 * L, 0.24 * L, 0.1 * L)), 0.03 * L)          # abdomen
        s.add(ellipsoid((0, -0.16 * L, 0.01 * L), (0.1 * L, 0.1 * L, 0.09 * L)), 0.04 * L)   # thorax
        s.add(sphere((0, -0.3 * L, 0.02 * L), 0.075 * L), 0.03 * L)                           # head
        for sg in (1, -1):
            s.add(sphere((sg * 0.05 * L, -0.34 * L, 0.04 * L), 0.035 * L), 0.01 * L)          # eyes
            s.add(chain(np.array([[sg * 0.03 * L, -0.36 * L, 0.06 * L], [sg * 0.08 * L, -0.5 * L, 0.12 * L],
                                  [sg * 0.13 * L, -0.58 * L, 0.1 * L]]), [0.018 * L, 0.014 * L, 0.012 * L]), 0.01 * L)
            for k in range(3):
                y = (-0.22 + 0.08 * k) * L
                s.add(chain(np.array([[sg * 0.05 * L, y, -0.03 * L], [sg * 0.2 * L, y + (k - 1) * 0.04 * L, 0.03 * L],
                                      [sg * 0.3 * L, y + (k - 1) * 0.1 * L, -0.12 * L]]), [0.025 * L, 0.02 * L, 0.014 * L]), 0.01 * L)
        # both wings as ONE sheet across the back, swept back and slightly spread
        G = []
        for a in np.linspace(-1, 1, 13):
            u = abs(a)
            c = 0.42 * L * (1 - 0.5 * u ** 2) + 0.06 * L
            G.append([(a * 0.5 * L, (-0.14 + 0.1 * u) * L + c * b, 0.11 * L + 0.04 * L * u) for b in np.linspace(0, 1, 5)])
        sheets.append(K.sheet(np.array(G), 0.006 * L))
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
        P = _snake_path(L)
        s.add(chain(P, _snake_radii(L)), 0.01 * L)              # thick at the head end (P[0]), thin at the tail
        s.add(ellipsoid(P[0] + np.array([0, -0.035 * L, -0.004 * L]), (0.052 * L, 0.07 * L, 0.032 * L)), 0.012 * L)   # wedge viper head
    elif kind == "fish":
        s.add(ellipsoid((0, 0, 0), (0.085 * L, 0.32 * L, 0.24 * L)), 0.05 * L)
        s.add(ellipsoid((0, -0.25 * L, -0.02 * L), (0.075 * L, 0.14 * L, 0.17 * L)), 0.05 * L)          # blunt deep head
        s.add(ellipsoid((0, -0.33 * L, -0.11 * L), (0.07 * L, 0.11 * L, 0.06 * L)), 0.03 * L)           # heavy jutting lower jaw
        s.add(cone((0, 0.3 * L, 0), (0, 0.4 * L, 0), 0.06 * L, 0.035 * L), 0.03 * L)                    # caudal peduncle
        for sg in (1, -1):                                                                                # forked tail
            R = K.rotx(sg * 40)[:3, :3]
            s.add(ellipsoid((0, 0.47 * L, sg * 0.08 * L), (0.015 * L, 0.12 * L, 0.05 * L), R), 0.02 * L)
        s.add(ellipsoid((0, 0.08 * L, 0.24 * L), (0.015 * L, 0.12 * L, 0.07 * L)), 0.02 * L)            # dorsal
        s.add(ellipsoid((0, 0.18 * L, -0.2 * L), (0.015 * L, 0.1 * L, 0.06 * L)), 0.02 * L)             # anal fin
        s.cut(ellipsoid((0, -0.4 * L, -0.05 * L), (0.06 * L, 0.07 * L, 0.025 * L)), 0.006 * L)          # gape
        for a, b, r in _teeth(L):
            s.add(cone(a, b, r, 0.003 * L), 0.004 * L)
        for sg in (1, -1):
            s.add(sphere((sg * 0.07 * L, -0.3 * L, 0.06 * L), 0.03 * L), 0.01 * L)                      # eyes
    elif kind == "claw":
        s.add(ellipsoid((0, 0, 0.13 * L), (0.22 * L, 0.25 * L, 0.08 * L)), 0.05 * L)                     # the back of the hand
        for k, x in enumerate((-0.13, -0.045, 0.045, 0.13)):                                             # four fingers, arched
            ln = (0.85, 1.0, 0.95, 0.75)[k]
            base = np.array([x, -0.2, 0.13]) * L
            knuckle = base + np.array([x * 0.2, -0.15 * ln, 0.08]) * L
            tip = base + np.array([x * 0.35, -0.3 * ln, -0.13]) * L
            s.add(chain(np.array([base, knuckle, tip]), [0.052 * L, 0.046 * L, 0.03 * L]), 0.02 * L)
        base = np.array([0.17, -0.04, 0.12]) * L                                                         # thumb, out to the side
        s.add(chain(np.array([base, base + np.array([0.15, -0.08, 0.05]) * L, base + np.array([0.24, -0.2, -0.11]) * L]),
                    [0.05 * L, 0.042 * L, 0.026 * L]), 0.02 * L)
        s.add(cone((0, 0.2 * L, 0.14 * L), (0, 0.4 * L, 0.21 * L), 0.11 * L, 0.1 * L), 0.04 * L)       # the stump of the wrist
    lo = np.array([-0.6, -0.7, -0.3]) * L; hi = np.array([0.6, 1.1, 0.5]) * L
    if kind == "snake":
        lo = np.array([-0.3, -0.6, -0.05]) * L; hi = np.array([0.3, 0.6, 0.25]) * L
    if kind == "bat":
        lo = np.array([-1.2, -0.7, -0.3]) * L
        hi = np.array([1.2, 1.1, 0.5]) * L
    return s, sheets, (lo, hi)


def _attrs(kind, L, V, Nn):
    """Per-vertex colour attributes of one unit mesh (the materials below read them)."""
    n = len(V)
    under = np.clip(-Nn[:, 2], 0, 1)
    at = {"tone": np.clip(0.55 - 0.4 * under, 0, 1), "groove": np.full(n, 0.4), "bare": np.zeros(n),
          "accent": np.zeros(n), "belly": under, "under": under, "lip": np.zeros(n)}
    x, y, z = V[:, 0], V[:, 1], V[:, 2]
    if kind == "rat":                                              # naked tail, ears and nose
        at["bare"] = np.maximum.reduce([sstep(0.33 * L, 0.4 * L, y), sstep(-0.5 * L, -0.56 * L, y),
                                        sstep(0.29 * L, 0.32 * L, z) * sstep(-0.25 * L, -0.29 * L, y) * sstep(0.03 * L, 0.05 * L, np.abs(x))])
    elif kind == "bat":
        at["tone"] = np.clip(0.6 - 0.35 * under, 0, 1)
    elif kind == "fish":                                           # fish_mat: tone 0 back .. 1 belly (red below the eye line)
        at["tone"] = np.maximum(sstep(0.0, -0.13 * L, z), 0.8 * under * sstep(0.05 * L, -0.05 * L, z))
        d = np.minimum.reduce([cone(a, b, r, 0.003 * L)(V) for a, b, r in _teeth(L)])
        at["accent"] = sstep(0.006 * L, 0.0, d) * sstep(-0.075 * L, -0.06 * L, z)
        at["eye"] = np.maximum.reduce([sstep(0.035 * L, 0.025 * L, np.linalg.norm(V - np.array([sg * 0.07, -0.3, 0.06]) * L, axis=1))
                                       for sg in (1, -1)])
    elif kind == "snake":                                          # scale_mat: tone 0 pale .. 0.5 base .. 1 dark; dark diamonds on the back
        P = K.smooth_path(_snake_path(L), 240)
        seg = np.linalg.norm(np.diff(P, axis=0), axis=1); s = np.concatenate([[0], np.cumsum(seg)])
        T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1)[:, None]
        i = np.concatenate([np.argmin(((V[j:j + 2048, None, :] - P[None, :, :]) ** 2).sum(-1), axis=1) for j in range(0, len(V), 2048)])
        side = np.cross(T[i], [0, 0, 1.0]); side /= np.maximum(np.linalg.norm(side, axis=1), 1e-6)[:, None]
        off = V - P[i]
        r = np.interp(s[i] / s[-1], np.linspace(0, 1, 30), _snake_radii(L)) + 1e-6
        lat = (off * side).sum(1) / r
        per = 0.085 * L
        u = (s[i] / per) % 1.0
        dia = 2 * np.abs(u - 0.5) + 0.9 * np.abs(lat)
        top = sstep(-0.2, 0.3, off[:, 2] / r)
        at["tone"] = 0.5 + 0.5 * sstep(1.0, 0.8, dia) * top * sstep(0.02, 0.06, s[i] / s[-1])
        at["belly"] = sstep(-0.3, -0.7, off[:, 2] / r)
    elif kind == "claw":                                           # the raw wrist end
        at["lip"] = sstep(0.36 * L, 0.4 * L, y)
    return at


def _shell_mat(name, base, band):
    """Glossy carapace; `accent` 0..1 toward the wasp band colour."""
    m, nt, b = K._new(name); N = K.Nodes(nt)
    P = N.rest()
    col = N.mix(N.attr("accent"), base, band)
    mott = N.ramp(N.noise(P, 300.0, 3.0, 0.6), [(0.3, (0, 0, 0)), (0.7, (1, 1, 1))])
    col = N.mix(N.math("MULTIPLY", mott, 0.35), col, N.mix(1.0, col, (1.7, 1.7, 1.7), "MULTIPLY"))
    N.link(col, b.inputs["Base Color"])
    K._set(b, rough=0.25, coat=0.9)
    return m


def _fish_mat(name, back, belly, teeth, scale):
    """fish_mat colours plus a dark eye (`eye` attribute)."""
    from swimmer import fish_mat
    m = fish_mat(name, back, belly, accent=teeth, scales=400.0 / scale)
    nt = m.node_tree; N = K.Nodes(nt)
    b = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    src = b.inputs["Base Color"].links[0].from_socket
    N.link(N.mix(N.attr("eye"), src, (0.02, 0.015, 0.01)), b.inputs["Base Color"])
    return m


def make(mid):
    E = SWARMS[mid]
    look = f"{mid.replace('-', ' ').capitalize()} (SRD 5.2.1), built in Blender: {E['look']}."

    def build(fast):
        pre = "".join(w[0].upper() for w in mid.split("-"))[:3]
        L = E["size"]; kind = E["unit"]
        s, sheets, (lo, hi) = _unit(kind, L)
        g = E.get("grid", 0.022)
        V0, Q0 = s.mesh(lo, hi, L * (g * 1.8 if fast else g), band=6)
        Nn = K.vertex_normals(V0, Q0)
        at = _attrs(kind, L, V0, Nn)
        body, belly = E["col"]
        wing = None
        if kind == "snake":
            from dragon import scale_mat
            mat = scale_mat(f"{pre}_Skin", body, E["dark"], belly, size=1.0, metal=0.0, rough=0.4, scale=L * 0.1)
        elif kind == "fish":
            mat = _fish_mat(f"{pre}_Skin", body, belly, E["teeth"], L)
        elif kind == "insect":
            from dragon import membrane_mat
            mat = _shell_mat(f"{pre}_Shell", body, belly)
            wing = membrane_mat(f"{pre}_Wing", E["wing"], E["vein"], scale=L)
        elif kind == "claw":
            mat = K.skin(f"{pre}_Skin", body, lip=E["stump"], wrinkles=1.0, blotch=0.8)
        else:
            mat = K.fur_mat(f"{pre}_Fur", base=body, dark=tuple(c * 0.4 for c in body), pale=belly, bare=E.get("bare", (0.02, 0.018, 0.017)),
                            spec=0.2 if kind == "bat" else None)
            if kind == "bat":
                from dragon import membrane_mat
                wing = membrane_mat(f"{pre}_Wing", E["wing"], E["vein"], scale=L)
        wing = wing or mat
        rng = np.random.default_rng(7)
        R = E["radius"]
        n = E["n"] if not fast else max(8, E["n"] // 2)
        arm = K.armature(f"{pre}_Rig", [("root", None, (0, 0, 0), (0, -0.3 * R, 0), (0, 0, 1), True)])
        p = Part(f"{pre}_Swarm")
        pile = E.get("pile", L * 0.9); tilt = E.get("tilt", 12); roll = E.get("roll", 25)
        for i in range(n):
            if E["fly"]:
                r = R * rng.uniform(0.1, 1.0) ** 0.5; a = rng.uniform(0, 2 * math.pi)
                pos = np.array([math.cos(a) * r, math.sin(a) * r * 0.8, R * 0.35 + rng.uniform(0, R * 0.9)])
                rot = K.rotz(rng.uniform(0, 360)) @ K.roty(rng.uniform(-roll, roll)) @ K.rotx(rng.uniform(-20, 20))
            else:                                                     # a heap: denser and higher in the middle
                r = R * rng.uniform(0, 1.0) ** 0.7; a = rng.uniform(0, 2 * math.pi)
                pos = np.array([math.cos(a) * r, math.sin(a) * r, max(0.0, (1 - r / R)) * pile * rng.uniform(0.3, 1.0)])
                rot = K.rotz(rng.uniform(0, 360)) @ K.rotx(rng.uniform(-tilt, tilt) * (1 - r / R))
            sc = rng.uniform(0.85, 1.15)
            M = rot.copy(); M[:3, :3] *= sc; M[:3, 3] = pos
            ai = dict(at)
            if kind == "insect":                                      # every other one a wasp: yellow bands on the abdomen
                ai["accent"] = (sstep(-0.02 * L, 0.02 * L, V0[:, 1]) * (np.sin(V0[:, 1] / L * 38.0) > 0.1)).astype(float) if i % 2 else np.zeros(len(V0))
            p.add((V0, Q0), mat, bone="root", M=M, attrs=ai)
            for SV, SF in sheets:
                p.add((SV, SF), wing, bone="root", M=M)
        p.object(arm)
        return arm
    return build, look
