"""Held weapons and shields for humanoid.Body creatures: scripted hard-surface meshes, rigid on a hand bone.

    import weapons;  weapons.equip(B, arm, "guard")         # after the outfit; WEAPONS[mid] says what to make

Every item is built in its own frame (metres at the Body's reference size, so it scales with the creature): the origin
is the grip (the centre of the closed fist), +Z runs along the weapon toward the tip / head, +X is the cutting edge or
striking face (the arrow's direction for bows, the top for crossbows), Y is the flat. Shields: +Y to the top rim, +Z out
of the painted face, origin at the arm strap. `place()` puts that frame in the A-pose hand: the shaft crosses the palm
diagonally (as in a real sword grip) in the plane of the palm, a little below it, so blades point forward and down and
stay forward when the arm swings down (the arms swing about the Y axis, which that plane contains), clear of the legs.
Shields sit on the back of the forearm, face out. Each item is one Part weighted 100% to hand.R / hand.L (the exported
hand_r / hand_l). Its `rest` attribute is rewritten in the item's own frame, so wood grain runs along the haft.
Other kits reuse the shapes directly: `Mats(pre)` and a builder by kind name (`longbow()`, `spear()` ...) give
[(V, faces, material key[, attrs])] chunks in the item frame (torso.held places them in a centaur's hand).
Tri counts stay small (a sword ~450, a shield ~700): next to a 30k body they are minor parts.
"""
import math
import traceback
import zlib
import numpy as np
import kit as K

Y_ = np.array([0.0, 1.0, 0.0])


# ------------------------------------------------------------------ materials (made on first use, one set per creature)
class Mats:
    def __init__(self, pre, steel=None, wood=None, grip=None):
        self.pre = pre; self.cache = {}
        self.steel_col = steel or (0.4, 0.41, 0.43); self.wood_col = wood or (0.12, 0.07, 0.035); self.grip_col = grip or (0.05, 0.03, 0.018)

    def __call__(self, key, spec=None):
        k = (key, spec)
        if k not in self.cache:
            self.cache[k] = self._make(key, spec)
        return self.cache[k]

    def _make(self, key, spec):
        n = f"{self.pre}{key.capitalize()}" + (f"_{zlib.crc32(repr(spec).encode()) % 10000:04d}" if spec else "")
        if key == "steel":
            return K.metal(n, spec or self.steel_col, 0.3, scratches=0.3, grime=0.35)
        if key == "iron":
            return K.metal(n, spec or (0.17, 0.17, 0.18), 0.5, scratches=0.35, grime=0.6)
        if key == "brass":
            return K.metal(n, spec or (0.55, 0.38, 0.14), 0.36, scratches=0.2)
        if key == "gold":
            return K.metal(n, spec or (0.75, 0.55, 0.18), 0.3, scratches=0.15)
        if key == "wood":
            return K.wood(n, spec or self.wood_col)
        if key == "grip":
            return K.leather(n, spec or self.grip_col, rough=0.6, wear_edges=0.3)
        if key == "string":
            return K.flat(n, spec or (0.3, 0.26, 0.18), 0.7)
        if key == "bone":
            from dragon import horn_mat
            return horn_mat(n, spec or (0.55, 0.5, 0.4), (0.75, 0.72, 0.62))
        if key == "stone":
            return K.scales(n, spec or (0.16, 0.155, 0.15), tuple(c * 0.4 for c in (spec or (0.16, 0.155, 0.15))), size=30.0, metal=0.0, rough=0.85)
        if key == "glow":
            return K.glow(n, spec or (0.3, 0.6, 1.0), 4.0, base=tuple(c * 0.4 for c in (spec or (0.3, 0.6, 1.0))))
        if key == "paint":                                         # spec = (field, device, design)
            return painted(n, *spec)
        raise ValueError(key)


def painted(name, field, device, design="cross"):
    """A painted shield face: `device` on `field` in a heraldic `design` from the attributes su, sv (-1..1 across and
    up the face), chipped to bare wood, faded, with grime in the creases."""
    m, nt, b = K._new(name); N = K.Nodes(nt)
    u, v = N.attr("su"), N.attr("sv")
    au, av = N.math("ABSOLUTE", u), N.math("ABSOLUTE", v)
    lt = lambda a, w: N.math("LESS_THAN", a, w)
    w = 0.17
    mask = None
    if design == "cross":
        mask = N.math("MAXIMUM", lt(au, w), lt(N.math("ABSOLUTE", N.math("SUBTRACT", v, 0.12)), w))
    elif design == "pale":
        mask = lt(au, w * 1.3)
    elif design == "fess":
        mask = lt(av, w * 1.3)
    elif design == "bend":
        mask = lt(N.math("ABSOLUTE", N.math("SUBTRACT", u, v)), w * 1.5)
    elif design == "saltire":
        mask = N.math("MAXIMUM", lt(N.math("ABSOLUTE", N.math("SUBTRACT", u, v)), w * 1.3), lt(N.math("ABSOLUTE", N.math("ADD", u, v)), w * 1.3))
    elif design == "chevron":
        mask = lt(N.math("ABSOLUTE", N.math("SUBTRACT", v, N.math("SUBTRACT", 0.15, N.math("MULTIPLY", au, 0.85)))), w)
    elif design == "quarterly":
        mask = N.math("GREATER_THAN", N.math("MULTIPLY", u, v), 0.0)
    elif design == "ring":
        r = N.math("SQRT", N.math("ADD", N.math("MULTIPLY", u, u), N.math("MULTIPLY", v, v)))
        mask = lt(N.math("ABSOLUTE", N.math("SUBTRACT", r, 0.6)), w * 0.6)
    elif design == "border":
        mask = N.math("GREATER_THAN", N.math("MAXIMUM", au, av), 0.78)
    col = N.mix(mask, field, device) if mask is not None else field
    P = N.rest()
    fade = N.ramp(N.noise(P, 5.0, 3.0, 0.6), [(0.4, (0, 0, 0)), (0.75, (1, 1, 1))])
    col = N.mix(N.math("MULTIPLY", fade, 0.3), col, tuple(c * 0.55 for c in field))
    chip = N.ramp(N.noise(P, 22.0, 5.0, 0.7), [(0.68, (0, 0, 0)), (0.72, (1, 1, 1))])
    col = N.mix(N.math("MULTIPLY", chip, 0.9), col, (0.08, 0.05, 0.028))
    N.link(N.grime(col, 0.55), b.inputs["Base Color"])
    N.link(N.math("ADD", 0.5, N.math("MULTIPLY", chip, 0.25)), b.inputs["Roughness"])
    N.link(N.bump(N.noise(P, 300.0, 2.0, 0.5), 0.15, 0.0005), b.inputs["Normal"])
    return m


# ------------------------------------------------------------------ geometry helpers (local item frame)
def sweep(C, loops, cap0=True, apex=None, Y=Y_):
    """A closed tube through centres C[m] whose cross-sections are loops[m, k, (x, y)] in (X, Y), X normal to the
    path in the XZ plane. cap0 closes the first ring, apex closes the last at a point."""
    C = np.asarray(C, float); loops = np.asarray(loops, float); m, k = loops.shape[:2]
    T = np.gradient(C, axis=0); T /= np.maximum(np.linalg.norm(T, axis=1), 1e-12)[:, None]
    X = np.cross(Y, T); X /= np.maximum(np.linalg.norm(X, axis=1), 1e-12)[:, None]
    V = (C[:, None, :] + loops[..., 0:1] * X[:, None, :] + loops[..., 1:2] * Y[None, None, :]).reshape(-1, 3)
    Fs = [K.grid_quads(m, k, closed_v=True)]
    j = np.arange(k); j2 = (j + 1) % k
    if cap0:
        V = np.concatenate([V, C[:1]]); Fs.append(np.stack([np.full(k, len(V) - 1), j2, j], 1))
    if apex is not None:
        V = np.concatenate([V, [apex]]); Fs.append(np.stack([np.full(k, len(V) - 1), (m - 1) * k + j, (m - 1) * k + j2], 1))
    else:
        V = np.concatenate([V, C[-1:]]); Fs.append(np.stack([np.full(k, len(V) - 1), (m - 1) * k + j, (m - 1) * k + j2], 1))
    return V, Fs


def blade(L, w0, w1, t, z0=0.0, curve=0.0, single=False, fuller=0.0, tip=0.15, m=12, belly=0.0):
    """A blade from z0 up +Z, edge(s) along X, flat along Y. w0/w1 half-widths at base / before the tip, t half-thickness.
    curve bends it back toward -X (scimitar: the edge is the convex side); single: one edge (+X) and a thick spine."""
    s = np.linspace(0, 1, m + 1)[:-1]
    C = np.stack([-curve * L * s ** 2, np.zeros_like(s), z0 + L * s], 1)
    loops = []
    for si in s:
        w = (w0 + (w1 - w0) * si + belly * math.sin(math.pi * si)) * min(1.0, (1 - si) / tip) ** 0.6
        tt = t * (0.55 + 0.45 * min(1.0, (1 - si) / tip))
        if single:
            loops.append([(w, 0), (0.3 * w, 0.75 * tt), (-0.55 * w, tt), (-w, 0.8 * tt), (-w, -0.8 * tt), (-0.55 * w, -tt), (0.3 * w, -0.75 * tt)])
        else:
            f = 0.45 if si < fuller else 1.1
            loops.append([(w, 0), (0.45 * w, 0.8 * tt), (0, f * tt), (-0.45 * w, 0.8 * tt), (-w, 0), (-0.45 * w, -0.8 * tt), (0, -f * tt), (0.45 * w, -0.8 * tt)])
    apex = np.array([-curve * L - (0.25 * w1 if single else 0.0), 0, z0 + L])   # a single edge's point sits toward the spine
    return sweep(C, loops, cap0=True, apex=apex)


def rod(z0, z1, r0, r1=None, n=8, lumps=0.0, seed=0, rows=2):
    """A round shaft along Z (lathe); lumps > 0 makes it knobbly (wood)."""
    r1 = r0 if r1 is None else r1
    zs = np.linspace(z0, z1, rows)
    rs = np.linspace(r0, r1, rows)
    if lumps:
        rng = np.random.default_rng(seed)
        rs = rs * (1 + lumps * rng.uniform(-1, 1, rows))
    return K.lathe(np.stack([rs, zs], 1), n)


def wrap(z0, z1, r, n=8, ridges=7):
    """A leather-wrapped grip: ridged lathe."""
    k = ridges * 2 + 1
    zs = np.linspace(z0, z1, k)
    rs = r * (1 + 0.09 * (np.arange(k) % 2))
    return K.lathe(np.stack([rs, zs], 1), n)


def plate(outline, half):
    """A flat piece from a 2D outline in the XZ plane (star-shaped about its centroid), half-thickness half(x, z) along
    Y: an axe bit, a mace flange, a spear head. Two rings per face (rim, halfway) and a centre: bevelled edges."""
    O = np.asarray(outline, float); k = len(O); c = O.mean(0)
    I = (O + c) / 2
    tO = np.array([half(*p) for p in O]); tI = np.array([half(*p) for p in I]); tc = half(*c)
    V = []
    for sg in (1, -1):
        V += [(p[0], sg * t, p[1]) for p, t in zip(O, tO)] + [(p[0], sg * t, p[1]) for p, t in zip(I, tI)] + [(c[0], sg * tc, c[1])]
    V = np.array(V); h = 2 * k + 1
    j = np.arange(k); j2 = (j + 1) % k
    quads = [np.stack([j, j2, k + j2, k + j], 1), np.stack([h + j2, h + j, h + k + j, h + k + j2], 1), np.stack([j2, j, h + j, h + j2], 1)]
    tris = [np.stack([k + j, k + j2, np.full(k, 2 * k)], 1), np.stack([h + k + j2, h + k + j, np.full(k, h + 2 * k)], 1)]
    return V, quads + tris


def xf_vf(VF, M):
    return K.xf(VF[0], M), VF[1]


def spike(a, b, r, n=4):
    return K.cyl(a, b, r, n, r2=r * 0.06)


# ------------------------------------------------------------------ items: each returns [(V, Fs, matkey[, attrs]), ...]
def _hilt(grip0, grip1, rg, guard_w, guard_z, pommel_z, pommel_r, guard="steel", pommel="steel", wrapmat="grip", guard_h=0.02):
    out = [(*wrap(grip0, grip1, rg), wrapmat)]
    out.append((*K.superbox((guard_w, guard_h * 1.2, guard_h), K.move((0, 0, guard_z)), e=0.35, n=8), guard))
    out.append((*K.ball((0, 0, pommel_z), pommel_r, 8, squash=(1, 0.7, 0.9)), pommel))
    return out


def longsword(sc=1.0, **kw):
    out = _hilt(-0.075, 0.05, 0.015, 0.2, 0.057, -0.092, 0.024)
    out.append((*blade(0.87, 0.024, 0.016, 0.0045, z0=0.066, fuller=0.6, tip=0.14), "steel"))
    return out


def shortsword(sc=1.0, **kw):
    out = _hilt(-0.06, 0.045, 0.014, 0.14, 0.052, -0.077, 0.021)
    out.append((*blade(0.5, 0.023, 0.021, 0.0045, z0=0.06, fuller=0.45, tip=0.22, belly=0.003), "steel"))
    return out


def greatsword(sc=1.0, **kw):
    out = _hilt(-0.07, 0.22, 0.017, 0.34, 0.235, -0.09, 0.03, guard_h=0.026)
    out.append((*K.superbox((0.065, 0.014, 0.06), K.move((0, 0, 0.275)), e=0.3, n=8), "steel"))      # ricasso
    out.append((*blade(1.27, 0.031, 0.022, 0.0055, z0=0.25, fuller=0.55, tip=0.1, m=14), "steel"))
    return out


def scimitar(sc=1.0, **kw):
    out = _hilt(-0.07, 0.045, 0.0145, 0.12, 0.053, -0.085, 0.02, guard="brass", pommel="brass")
    out.append((*blade(0.66, 0.017, 0.027, 0.004, z0=0.06, curve=0.17, single=True, tip=0.22, m=14), "steel"))
    return out


def dagger(sc=1.0, **kw):
    out = _hilt(-0.05, 0.04, 0.013, 0.085, 0.047, -0.065, 0.017)
    out.append((*blade(0.27, 0.018, 0.012, 0.004, z0=0.055, tip=0.35, fuller=0.0), "steel"))
    return out


def rapier(sc=1.0, **kw):
    out = _hilt(-0.07, 0.045, 0.0135, 0.2, 0.054, -0.088, 0.022, guard_h=0.012)
    bow = K.smooth_path([(0.09, 0, 0.055), (0.075, 0, -0.01), (0.05, 0, -0.07), (0.012, 0, -0.085)], 10)
    out.append((*K.tube(bow, 0.0045, 6), "steel"))
    for sg in (1, -1):                                         # swept rings either side of the blade
        out.append((*K.hoop((0.0, sg * 0.022, 0.075), (0, 1, 0), 0.03, 0.0035, n=12, m=5), "steel"))
    out.append((*blade(0.88, 0.011, 0.007, 0.0035, z0=0.06, tip=0.1, fuller=0.0, m=10), "steel"))
    return out


def sickle(sc=1.0, **kw):
    out = [(*rod(-0.06, 0.07, 0.016, 0.014, n=8), "wood"), (*K.ball((0, 0, -0.065), 0.019, 8), "iron")]
    a = np.radians(np.linspace(-10, 200, 14))
    R = 0.13
    C = np.stack([R * np.sin(a) * 0.9, np.zeros_like(a), 0.07 + R * (1 - np.cos(a)) * 0.95], 1)
    loops = []
    for i, ai in enumerate(a):
        w = 0.016 * (1 - i / len(a)) ** 0.5 + 0.002
        loops.append([(w, 0), (0.1 * w, 0.0035), (-w, 0.003), (-w, -0.003), (0.1 * w, -0.0035)])
    out.append((*sweep(C, loops, cap0=True, apex=C[-1] + (C[-1] - C[-2]) * 1.5), "steel"))
    return out


def _haft(z0, z1, r0, r1, wood=True, n=8, rows=5, lumps=0.025, seed=1):
    return (*rod(z0, z1, r0, r1, n=n, lumps=lumps if wood else 0.0, seed=seed, rows=rows), "wood" if wood else "steel")


def spear(L=2.0, grip=0.4, head=0.22, sc=1.0, **kw):
    b, t = -grip * L, (1 - grip) * L
    out = [_haft(b + 0.03, t - head * 0.85, 0.017, 0.015, rows=7)]
    out.append((*K.lathe([(0.0, b), (0.017, b), (0.019, b + 0.05), (0.016, b + 0.06)], 8), "iron"))           # butt cap
    out.append((*K.lathe([(0.015, t - head * 0.9), (0.019, t - head * 0.85), (0.013, t - head * 0.55)], 8, caps=(True, False)), "steel"))  # socket
    hz = t - head * 0.6
    k, Lh = head / 0.22, t - hz
    half = [(0.022 * k, 0.1), (0.034 * k, 0.32), (0.03 * k, 0.5), (0.018 * k, 0.72), (0.007 * k, 0.9)]
    leaf = [(0.0, hz - 0.01)] + [(x, hz + f * Lh) for x, f in half] + [(0.0, t)] + [(-x, hz + f * Lh) for x, f in half[::-1]]
    out.append((*plate(leaf, lambda x, z: 0.0015 + 0.007 * (1 - min(1.0, abs(x) / 0.036))), "steel"))
    out.append((*wrap(-0.07, 0.07, 0.0185, n=8, ridges=5), "grip"))
    return out


def pike(sc=1.0, **kw):
    return spear(L=3.5, grip=0.22, head=0.18)


def glaive(sc=1.0, **kw):
    L, grip = 2.2, 0.34
    b, t = -grip * L, (1 - grip) * L
    out = [_haft(b + 0.03, t - 0.36, 0.018, 0.016, rows=7)]
    out.append((*K.lathe([(0.0, b), (0.018, b), (0.02, b + 0.06), (0.016, b + 0.07)], 8), "iron"))
    out.append((*K.lathe([(0.016, t - 0.42), (0.021, t - 0.4), (0.018, t - 0.3)], 8, caps=(True, False)), "steel"))
    out.append((*blade(0.4, 0.035, 0.045, 0.005, z0=t - 0.4, curve=-0.12, single=True, tip=0.3, m=10), "steel"))
    out.append((*wrap(-0.07, 0.07, 0.0195, n=8, ridges=5), "grip"))
    return out


def trident(sc=1.0, **kw):
    L, grip = 2.2, 0.38
    b, t = -grip * L, (1 - grip) * L
    out = [_haft(b + 0.03, t - 0.3, 0.018, 0.016, rows=7)]
    zc = t - 0.3
    out.append((*K.superbox((0.17, 0.03, 0.035), K.move((0, 0, zc)), e=0.4, n=8), "steel"))
    for x in (-0.075, 0.0, 0.075):
        pts = [(x, 0, zc), (x * 1.05, 0, zc + 0.12), (x * 1.0, 0, t - 0.06)]
        out.append((*K.tube(K.smooth_path(pts, 5), 0.009, 6), "steel"))
        out.append((*spike((x, 0, t - 0.07), (x, 0, t), 0.014, 4), "steel"))
    out.append((*K.lathe([(0.0, b), (0.018, b), (0.02, b + 0.05), (0.016, b + 0.06)], 8), "steel"))
    return out


def _axe_bit(zc, depth, height, back=0.03, flare=1.0, sg=1):
    """An axe bit at height zc on a haft along Z, the edge toward sg*X."""
    d, h = depth, height / 2
    arc = [(d * (0.86 + 0.14 * math.cos(a)), h * flare * math.sin(a)) for a in np.radians(np.linspace(-80, 80, 7))]
    neck = lambda sg: [(0.62 * d, sg * 0.62 * h * flare), (0.38 * d, sg * 0.36 * h), (0.15 * d, sg * 0.3 * h), (-back, sg * 0.36 * h)]
    out = neck(-1)[::-1] + arc + neck(1)
    O = [(sg * x, zc + z) for x, z in out]
    th = lambda x, z: 0.0018 + 0.012 * (1 - min(1.0, max(0.0, sg * x) / (d * 1.05))) ** 1.3
    V, Fs = plate(O if sg > 0 else O[::-1], th)
    return V, Fs


def handaxe(sc=1.0, scale=1.0, **kw):
    s = scale
    out = [_haft(-0.085 * s, 0.4 * s, 0.016, 0.017, rows=5)]
    out.append((*wrap(-0.07 * s, 0.07 * s, 0.0175, n=8, ridges=5), "grip"))
    zc = 0.33 * s
    out.append((*K.superbox((0.05, 0.034, 0.075 * s), K.move((0, 0, zc)), e=0.35, n=8), "steel"))
    out.append((*_axe_bit(zc, 0.095 * s, 0.11 * s), "steel"))
    return out


def battleaxe(sc=1.0, **kw):
    out = [_haft(-0.1, 0.82, 0.017, 0.019, rows=6)]
    out.append((*wrap(-0.075, 0.08, 0.0185, n=8, ridges=6), "grip"))
    zc = 0.7
    out.append((*K.superbox((0.055, 0.04, 0.1), K.move((0, 0, zc)), e=0.35, n=8), "steel"))
    out.append((*_axe_bit(zc, 0.15, 0.2), "steel"))
    out.append((*spike((0, 0, 0.75), (0, 0, 0.86), 0.016, 4), "steel"))
    return out


def greataxe(sc=1.0, **kw):
    out = [_haft(-0.1, 1.32, 0.02, 0.022, rows=8)]
    out.append((*wrap(-0.08, 0.26, 0.0215, n=8, ridges=9), "grip"))
    out.append((*K.lathe([(0.0, -0.12), (0.022, -0.12), (0.024, -0.08)], 8, caps=(True, False)), "iron"))
    zc = 1.12
    out.append((*K.superbox((0.07, 0.05, 0.17), K.move((0, 0, zc)), e=0.35, n=8), "steel"))
    for sg in (1, -1):                                         # double-bitted
        out.append((*_axe_bit(zc, 0.22 if sg > 0 else 0.17, 0.34 if sg > 0 else 0.26, back=0.0, flare=1.15, sg=sg), "steel"))
    out.append((*spike((0, 0, 1.2), (0, 0, 1.38), 0.02, 4), "steel"))
    return out


def mace(sc=1.0, wood=False, **kw):
    out = [_haft(-0.075, 0.57, 0.016, 0.017, wood=wood, rows=4)]
    out.append((*wrap(-0.07, 0.06, 0.0175, n=8, ridges=5), "grip"))
    out.append((*K.ball((0, 0, -0.085), 0.022, 8), "steel"))
    zc = 0.61
    out.append((*rod(zc - 0.065, zc + 0.065, 0.03, 0.026, n=8), "steel"))
    fl = [(0.0, -0.06), (0.03, -0.055), (0.052, -0.02), (0.055, 0.02), (0.035, 0.058), (0.0, 0.062)]
    for i in range(7):
        a = 2 * math.pi * i / 7
        V, Fs = plate(fl, lambda x, z: 0.0075 - 0.004 * min(1.0, x / 0.055))
        out.append((K.xf(V, K.rotz(math.degrees(a)) @ K.move((0, 0, zc))), Fs, "steel"))
    out.append((*spike((0, 0, zc + 0.06), (0, 0, zc + 0.1), 0.018, 6), "steel"))
    return out


def morningstar(sc=1.0, **kw):
    out = [_haft(-0.08, 0.66, 0.017, 0.02, rows=5)]
    out.append((*wrap(-0.07, 0.07, 0.0185, n=8, ridges=5), "grip"))
    out.append((*K.lathe([(0.02, 0.6), (0.03, 0.62), (0.03, 0.64)], 8, caps=(True, False)), "iron"))
    zc, r = 0.72, 0.058
    out.append((*K.ball((0, 0, zc), r, 10), "iron"))
    dirs = [(0, 0, 1)] + [(math.cos(a) * math.sin(p), math.sin(a) * math.sin(p), math.cos(p))
                          for p, n_, off in ((1.0, 5, 0.0), (1.9, 5, 0.6)) for a in np.linspace(0, 2 * np.pi, n_, endpoint=False) + off]
    for d in dirs:
        d = np.array(d); out.append((*spike((0, 0, zc) + d * r * 0.8, (0, 0, zc) + d * (r + 0.05), 0.013, 4), "steel"))
    return out


def warhammer(sc=1.0, light=False, **kw):
    s = 0.6 if light else 1.0
    out = [_haft(-0.08, 0.84 * s, 0.017, 0.018, rows=5)]
    out.append((*wrap(-0.07, 0.07, 0.0185, n=8, ridges=5), "grip"))
    zc = 0.76 * s
    out.append((*K.superbox((0.1, 0.05, 0.055), K.move((0.035, 0, zc)), e=0.25, n=8), "steel"))
    out.append((*K.superbox((0.02, 0.06, 0.065), K.move((0.09, 0, zc)), e=0.2, n=8), "steel"))                  # face
    out.append((*spike((-0.01, 0, zc), (-0.11, 0, zc - 0.03), 0.02, 4), "steel"))
    out.append((*spike((0, 0, zc + 0.025), (0, 0, zc + 0.09), 0.014, 4), "steel"))
    return out


def club(sc=1.0, L=0.75, r0=0.017, r1=0.042, lumps=0.07, studs=False, **kw):
    zs = np.linspace(-0.085, L - 0.085, 7)
    rs = np.linspace(r0, r1, 7) ** 1.0
    rs[-1] *= 0.75
    rng = np.random.default_rng(4)
    rs[1:-1] *= 1 + lumps * rng.uniform(-1, 1, 5)
    out = [(*K.lathe(np.stack([rs, zs], 1), 9), "wood")]
    for i in range(3):                                         # knots
        a = 2.1 * i + 0.4; z = zs[3 + i % 3] - 0.02; r = rs[3 + i % 3]
        out.append((*K.ball((r * 0.85 * math.cos(a), r * 0.85 * math.sin(a), z), r * 0.35, 8), "wood"))
    if studs:
        for i in range(10):
            a = 2.4 * i; z = zs[-3] + (i % 3) * 0.06
            r = np.interp(z, zs, rs)
            d = np.array([math.cos(a), math.sin(a), 0.2])
            out.append((*spike(np.array([0, 0, z]) + d * r * 0.8, np.array([0, 0, z]) + d * (r + 0.05 * r1 / 0.09), 0.014 * r1 / 0.09, 4), "iron"))
    return out


def greatclub(sc=1.0, studs=False, stone=False, **kw):
    out = club(L=1.3, r0=0.024, r1=0.095, lumps=0.1, studs=studs)
    if stone:                                                  # a stone head lashed to the club
        out.append((*K.ball((0, 0, 1.12), 0.1, 10, squash=(1.0, 0.85, 1.3)), "stone"))
    return out


def staff(sc=1.0, head="orb", glow=(0.3, 0.6, 1.0), cap="steel", **kw):
    L, grip = 1.8, 0.36
    b, t = -grip * L, (1 - grip) * L
    out = [_haft(b, t - 0.08, 0.016, 0.019, rows=8, lumps=0.05, seed=3)]
    out.append((*wrap(-0.06, 0.06, 0.0195, n=8, ridges=4), "grip"))
    out.append((*K.lathe([(0.0, b - 0.01), (0.016, b - 0.01), (0.017, b + 0.04)], 8, caps=(True, False)), cap))
    if head == "orb":                                          # three prongs cradling a glowing orb
        out.append((*K.lathe([(0.019, t - 0.1), (0.026, t - 0.08), (0.02, t - 0.04)], 8), cap))
        zc = t + 0.02
        for i in range(3):
            a = 2 * math.pi * i / 3; c, s = math.cos(a), math.sin(a)
            pts = K.smooth_path([(0.01 * c, 0.01 * s, t - 0.05), (0.04 * c, 0.04 * s, zc - 0.02), (0.045 * c, 0.045 * s, zc + 0.03), (0.02 * c, 0.02 * s, zc + 0.06)], 7)
            out.append((*K.tube(pts, 0.006, 5), cap))
        out.append((*K.ball((0, 0, zc), 0.034, 12), ("glow", tuple(glow))))
    elif head == "crystal":                                    # a faceted crystal in a cap
        out.append((*K.lathe([(0.019, t - 0.1), (0.028, t - 0.07), (0.024, t - 0.03)], 8, caps=(False, False)), cap))
        out.append((*K.lathe([(0.0, t - 0.05), (0.024, t - 0.02), (0.03, t + 0.05), (0.02, t + 0.1), (0.0, t + 0.14)], 6), ("glow", tuple(glow))))
    else:                                                      # a gnarled crook (druid)
        pts = K.smooth_path([(0, 0, t - 0.09), (0.01, 0, t), (0.05, 0, t + 0.06), (0.09, 0, t + 0.04), (0.08, 0, t - 0.01)], 9)
        out.append((*K.tube(pts, np.linspace(0.02, 0.011, 9), 7), "wood"))
        if glow:
            out.append((*K.ball((0.055, 0, t + 0.015), 0.02, 8), ("glow", tuple(glow))))
    return out


def bow(sc=1.0, L=1.8, draw=0.07, recurve=0.0, **kw):
    """Stave in the XZ plane, belly bulging toward +X (the target), the string behind (-X)."""
    h = L / 2
    z = np.linspace(-h, h, 17)
    u = z / h
    x = draw * (1 - u ** 2) - recurve * np.abs(u) ** 6
    pts = np.stack([x - draw, np.zeros_like(z), z], 1)                           # grip at the origin
    r = 0.0165 * (1 - 0.6 * np.abs(u) ** 1.3)
    out = [(*K.tube(pts, r, 6, up=(1, 0, 0), squash=0.7), "wood")]
    out.append((*wrap(-0.065, 0.065, 0.0185, n=8, ridges=4), "grip"))
    tip0, tip1 = pts[0] + np.array([0.0, 0, 0.01]), pts[-1] - np.array([0.0, 0, 0.01])
    out.append((*K.tube(np.array([tip0, (tip0 + tip1) / 2, tip1]), 0.0022, 4, caps=False), "string"))
    return out


def longbow(sc=1.0, **kw):
    return bow(L=1.8, draw=0.08)


def shortbow(sc=1.0, **kw):
    return bow(L=1.0, draw=0.055, recurve=0.03)


def crossbow(sc=1.0, **kw):
    """Light crossbow: +Z the bolt's way, +X up, prod across Y. Origin at the fist on the grip under the stock."""
    out = [(*K.superbox((0.045, 0.04, 0.62), K.move((0.045, 0, 0.12)), e=0.3, n=8), "wood")]                  # stock
    out.append((*K.superbox((0.075, 0.042, 0.16), K.move((0.03, 0, -0.17)), e=0.35, n=8), "wood"))             # butt
    out.append((*rod(-0.05, 0.05, 0.016, 0.017, n=8), "wood"))                                              # grip
    out.append((*K.superbox((0.02, 0.012, 0.09), K.move((-0.02, 0, 0.06)), e=0.3, n=6), "iron"))             # trigger bar
    zp = 0.4
    yy = np.linspace(-0.3, 0.3, 11)
    prod = np.stack([np.full(11, 0.06), yy, zp - 0.07 * (yy / 0.3) ** 2], 1)
    out.append((*K.tube(prod, 0.012 * (1 - 0.5 * np.abs(yy / 0.3)), 6, up=(1, 0, 0), squash=0.6), "steel"))
    nut = np.array([0.065, 0, 0.2])
    for sg in (0, -1):
        out.append((*K.tube(np.array([prod[sg], (prod[sg] + nut) / 2, nut]), 0.002, 4, caps=False), "string"))
    out.append((*K.hoop((0.06, 0, zp + 0.06), (1, 0, 0), 0.04, 0.005, n=10, m=4), "iron"))                    # stirrup
    return out


# shields: +Y up, +Z out of the face, origin at the arm strap
def _shield_body(G, t, R, paint, sv_off=0.0, closed=False):
    V, Fs = K.sheet(G, t, closed_u=closed)
    su = V[:, 0] / R[0]; sv = (V[:, 1] - sv_off) / R[1]
    return V, Fs, ("paint", paint), {"su": su, "sv": sv}


def round_shield(sc=1.0, R=0.4, paint=((0.05, 0.08, 0.25), (0.6, 0.55, 0.4), "cross"), rim="iron", boss="steel", **kw):
    a = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    rr = np.linspace(0.06, R, 6)
    dome = 0.05 * R / 0.4
    G = np.stack([np.cos(a)[:, None] * rr[None], np.sin(a)[:, None] * rr[None], (dome * (1 - (rr / R) ** 2))[None].repeat(24, 0)], -1)
    G = G[:, ::-1]                                             # rows outward -> inward: the face normal points +Z
    V, Fs, mat, at = _shield_body(G, 0.012, (R, R), tuple(paint), closed=True)
    out = [(V, Fs, mat, at)]
    rimP = np.stack([np.cos(a) * R, np.sin(a) * R, np.zeros(24) - 0.006], 1)
    out.append((*K.tube(np.concatenate([rimP, rimP[:1]]), 0.012, 6, caps=False), rim))
    out.append((*K.ball((0, 0, dome - 0.004), 0.075 * R / 0.4, 12, squash=(1, 1, 0.55)), boss))
    for y in (0.07, -0.07):                                    # arm straps behind
        out.append((*K.superbox((0.16, 0.035, 0.016), K.move((0, y, -0.03)), e=0.3, n=6), "grip"))
    return out


def kite_shield(sc=1.0, H=0.92, Wd=0.56, heater=False, paint=((0.25, 0.02, 0.015), (0.6, 0.45, 0.12), "chevron"), rim="steel", **kw):
    nu, nv = 9, 15
    v = np.linspace(1, -1, nv)                                 # top -> point
    if heater:
        w = np.where(v > 0.2, 1.0, np.sqrt(np.clip((v + 1) / 1.2, 0, 1)) ** 1.1)
    else:
        w = np.where(v > 0.35, np.sqrt(np.clip(1 - ((v - 0.35) / 0.75) ** 2, 0.05, 1)) * 1.0, np.clip((v + 1) / 1.35, 0, 1) ** 0.9)
        w = np.where(v > 0.35, np.maximum(w, 0.55), w)
    w = np.maximum(w, 0.02)
    G = np.zeros((nu, nv, 3))
    for i, uu in enumerate(np.linspace(-1, 1, nu)):
        x = uu * w * Wd / 2
        G[i, :, 0] = x; G[i, :, 1] = v * H / 2; G[i, :, 2] = -0.09 * (x / (Wd / 2)) ** 2 * Wd / 0.56
    if not heater:                                             # a rounded top: drop the corners
        G[:, 0, 1] = H / 2 - 0.05 * np.abs(np.linspace(-1, 1, nu)) ** 2
    G[:, :, 1] -= 0.14 * H                                     # the strap sits in the upper third
    V, Fs, mat, at = _shield_body(G[::-1], 0.012, (Wd / 2, H / 2), tuple(paint), sv_off=-0.14 * H)
    out = [(V, Fs, mat, at)]
    loop = np.concatenate([G[:, 0], G[-1, 1:], G[-2::-1, -1], G[0, -2:0:-1]])
    out.append((*K.tube(np.concatenate([loop, loop[:1]]), 0.011, 6, caps=False), rim))
    for y in (0.06, -0.1):
        out.append((*K.superbox((0.16, 0.035, 0.016), K.move((0, y, -0.035)), e=0.3, n=6), "grip"))
    return out


def heater_shield(sc=1.0, **kw):
    kw.setdefault("H", 0.78); kw.setdefault("Wd", 0.6)
    return kite_shield(heater=True, **kw)


# kind -> (builder, how it is held: phi = degrees from the arm axis toward forward in the palm plane, psi = tilt away
# from the palm, roll = degrees about the item's own axis)
ITEMS = {
    "longsword": (longsword, 58, 6, 0), "shortsword": (shortsword, 55, 6, 0), "greatsword": (greatsword, 66, 6, 0),
    "scimitar": (scimitar, 55, 6, 0), "dagger": (dagger, 50, 6, 0), "rapier": (rapier, 58, 6, 0), "sickle": (sickle, 45, 6, 0),
    "spear": (spear, 125, -15, 0), "pike": (pike, 115, -10, 0), "glaive": (glaive, 125, -15, 0), "trident": (trident, 125, -15, 90),
    "handaxe": (handaxe, 52, 6, 0), "battleaxe": (battleaxe, 56, 6, 0), "greataxe": (greataxe, 66, 6, 0),
    "mace": (mace, 52, 6, 0), "morningstar": (morningstar, 54, 6, 0), "warhammer": (warhammer, 54, 6, 0),
    "club": (club, 52, 6, 0), "greatclub": (greatclub, 62, 6, 0),
    "staff": (staff, 130, -15, 0), "longbow": (longbow, 118, -15, 180), "shortbow": (shortbow, 118, -15, 180),
    "light-crossbow": (crossbow, 90, 0, 180),
    "round-shield": (round_shield, None, 0, 0), "kite-shield": (kite_shield, None, 0, 0), "heater-shield": (heater_shield, None, 0, 0),
}


def place(B, side, phi, psi=0.0, roll=0.0):
    """The item frame (4x4, reference units) in the A-pose hand of `side` (1 left, -1 right)."""
    R = B.arm_R(side)
    a = R @ np.array([1.0, 0, 0]); zb = R @ np.array([0, 0, 1.0]); Fw = np.array([0, -1.0, 0])
    hs = B.hands
    g = B.arm_pt((B.W + 0.062 * hs, 0, -0.033 * hs), side)
    ph, ps = math.radians(phi), math.radians(psi)
    din = math.cos(ph) * a + math.sin(ph) * Fw
    d = K.unit(math.cos(ps) * din - math.sin(ps) * zb)
    e = math.sin(ph) * a - math.cos(ph) * Fw
    X = K.unit(e - (e @ d) * d)
    if roll:
        Yt = np.cross(d, X); r = math.radians(roll)
        X = math.cos(r) * X + math.sin(r) * Yt
    M = np.eye(4); M[:3, 0] = X; M[:3, 1] = np.cross(d, X); M[:3, 2] = d; M[:3, 3] = g
    return M


def place_shield(B, side, along=0.0):
    """Shield frame on the back of the forearm: face out (the back of the hand's side), top toward the elbow."""
    R = B.arm_R(side)
    a = R @ np.array([1.0, 0, 0]); zb = R @ np.array([0, 0, 1.0])
    c = B.arm_pt((B.W - 0.03 + along, 0, 0.085 * B.bulk + 0.02), side)
    Yt = -a; Z = zb; X = np.cross(Yt, Z)
    M = np.eye(4); M[:3, 0] = X; M[:3, 1] = Yt; M[:3, 2] = Z; M[:3, 3] = c
    return M


def make_item(B, arm, kind, side, mats, name, scale=1.0, mat=None, **kw):
    """One item as a Part rigid on hand.L / hand.R. mat: {matkey: replacement matkey or (matkey, colour)}."""
    fn, phi, psi, roll = ITEMS[kind]
    sg = 1 if side == "L" else -1
    M = place_shield(B, sg) if phi is None else place(B, sg, phi, psi, roll)
    scale = scale * B.hands ** 0.5                             # big-handed brutes (ogre, bugbear) carry heavier gear
    S = np.diag([scale, scale, scale, 1.0])
    Mw = M @ S
    bone = f"hand.{side}"
    p = K.Part(name)
    local = []
    for ch in fn(**kw):
        V, Fs, mk = ch[:3]
        attrs = ch[3] if len(ch) > 3 else None
        mk = (mat or {}).get(mk if isinstance(mk, str) else mk[0], mk)
        m = mats(mk) if isinstance(mk, str) else mats(*mk)
        p.add((K.xf(V, Mw), Fs), m, bone=bone, attrs=attrs)
        local.append(np.asarray(V, float) * scale)
    ob = p.object(arm, sharp=50)
    L = np.concatenate(local) * K.SCALE                        # textures follow the item, not the world (grain along the haft)
    if len(L) == len(ob.data.vertices):
        ob.data.attributes["rest"].data.foreach_set("vector", L.astype(np.float32).ravel())
    return ob


def prefix(mid):
    return "".join(w[0].upper() for w in mid.split("-"))[:3] + "_W"


def equip(B, arm, mid, table=None):
    """Make WEAPONS[mid] (or table[mid]) on the body. A failure is printed and skipped: never lose the creature."""
    spec = (table or WEAPONS).get(mid)
    if not spec:
        return []
    mats = Mats(prefix(mid), **spec.get("mats", {})) if isinstance(spec, dict) else Mats(prefix(mid))
    items = spec["items"] if isinstance(spec, dict) else spec
    out = []
    for i, it in enumerate(items):
        kind, side = it[0], it[1]
        kw = dict(it[2]) if len(it) > 2 else {}
        try:
            ob = make_item(B, arm, kind, side, mats, f"{prefix(mid)}{i}_{kind}", **kw)
            out.append(ob)
            print("  weapon", kind, side, sum(len(q.vertices) - 2 for q in ob.data.polygons), "tris", flush=True)
        except Exception:
            traceback.print_exc()
            print("WEAPON FAILED", mid, kind, flush=True)
    return out


# ------------------------------------------------------------------ who carries what (SRD 5.2.1 attacks; data/equipment.json)
# entry: [(kind, "R"|"L", settings)] or {"items": [...], "mats": {"steel": colour, "wood": colour, "grip": colour}}
# settings: scale, mat {matkey: replacement}, and the builder's own (paint=(field, device, design), head, glow, studs ...)
GUARD_BLUE = ((0.03, 0.06, 0.2), (0.6, 0.55, 0.4), "cross")
WEAPONS = {
    # people
    "commoner": [("club", "R")],
    "bandit": [("scimitar", "R")],
    "bandit-captain": [("scimitar", "R"), ("dagger", "L")],
    "guard": [("spear", "R"), ("round-shield", "L", dict(paint=GUARD_BLUE))],
    "guard-captain": [("longsword", "R"), ("heater-shield", "L", dict(paint=((0.03, 0.05, 0.17), (0.55, 0.38, 0.14), "fess"), rim="brass"))],
    "knight": [("greatsword", "R")],
    "mage": [("staff", "R", dict(head="crystal", glow=(0.25, 0.5, 1.0), cap="steel"))],
    "archmage": [("staff", "R", dict(head="orb", glow=(1.0, 0.45, 0.12), cap="gold"))],
    "priest-acolyte": [("mace", "R", dict(wood=True))],
    "priest": [("mace", "R", dict(mat={"steel": "gold"}))],
    "scout": [("shortsword", "R"), ("longbow", "L")],
    "spy": [("shortsword", "R")],
    "assassin": [("shortsword", "R"), ("light-crossbow", "L")],
    "noble": [("rapier", "R", dict(mat={"grip": ("grip", (0.1, 0.01, 0.015))}))],
    "tough": [("mace", "R", dict(mat={"steel": "iron"}))],
    "tough-boss": [("warhammer", "R", dict(mat={"steel": "iron"}))],
    "pirate": [("scimitar", "R"), ("dagger", "L")],
    "pirate-captain": [("rapier", "R", dict(mat={"steel": "steel"}))],
    "berserker": [("greataxe", "R", dict(mat={"steel": "iron"}))],
    "gladiator": [("spear", "R"), ("round-shield", "L", dict(R=0.33, paint=((0.3, 0.025, 0.02), (0.6, 0.42, 0.15), "ring"), rim="brass", boss="brass"))],
    "warrior-infantry": [("spear", "R")],
    "warrior-veteran": [("greatsword", "R")],
    "druid": [("staff", "R", dict(head="crook", glow=(0.3, 0.9, 0.25)))],
    "cultist": [("sickle", "R")],
    "cultist-fanatic": [("longsword", "R"), ("dagger", "L")],
    # giants and big folk: the Body's reference size, so a hill giant's greatclub is a tree
    "hill-giant": [("greatclub", "R")],
    "stone-giant": [("greatclub", "R", dict(stone=True))],
    "frost-giant": [("greataxe", "R")],
    "fire-giant": [("greatsword", "R", dict(mat={"steel": ("iron", (0.07, 0.065, 0.06))}))],
    "cloud-giant": [("morningstar", "R", dict(mat={"iron": ("steel", (0.6, 0.6, 0.64))}))],
    "storm-giant": [("greatsword", "R", dict(mat={"steel": ("brass", (0.45, 0.3, 0.12))}))],
    "ogre": [("greatclub", "R", dict(studs=True))],
    "ettin": [("morningstar", "R"), ("battleaxe", "L")],
    # goblinoids (goblins are their own recipes: tools/build/recipes/goblin-*.py would call equip themselves)
    "goblin-warrior": [("scimitar", "R"), ("round-shield", "L", dict(R=0.3, paint=((0.1, 0.06, 0.03), (0.3, 0.03, 0.02), "bend"), rim="iron", boss="iron"))],
    "goblin-boss": [("scimitar", "R"), ("round-shield", "L", dict(R=0.32, paint=((0.25, 0.02, 0.015), (0.04, 0.035, 0.03), "saltire"), rim="iron", boss="iron"))],
    "goblin-minion": [("dagger", "R")],
    "hobgoblin-warrior": [("longsword", "R"), ("kite-shield", "L", dict(paint=((0.22, 0.02, 0.015), (0.02, 0.02, 0.022), "pale"), rim="iron"))],
    "hobgoblin-captain": [("greatsword", "R", dict(mat={"steel": ("steel", (0.3, 0.3, 0.32))}))],
    "bugbear-warrior": [("warhammer", "R", dict(light=True, mat={"steel": "iron"}))],
    "bugbear-stalker": [("morningstar", "R")],
    # other armed humanoids in people.py
    "wight": [("longsword", "R", dict(mat={"steel": ("iron", (0.2, 0.14, 0.1))}))],
    "erinyes": [("longsword", "R", dict(mat={"steel": ("steel", (0.12, 0.12, 0.13))}))],
    "skeleton": [("shortsword", "R", dict(mat={"steel": ("iron", (0.2, 0.15, 0.1))}))],
    "kobold-warrior": [("dagger", "R")],
    "gnoll-warrior": [("spear", "R", dict(mat={"steel": "bone"}))],
    "ice-devil": [("spear", "R", dict(mat={"steel": ("glow", (0.5, 0.8, 1.0))}))],
    "bearded-devil": [("glaive", "R", dict(mat={"steel": "iron"}))],
    "horned-devil": [("trident", "R", dict(mat={"steel": "iron"}))],
    "minotaur-of-baphomet": [("glaive", "R", dict(mat={"steel": "iron"}))],
    "merfolk-skirmisher": [("spear", "R")],
    "merrow": [("spear", "R", dict(mat={"steel": "bone"}))],
    "salamander": [("spear", "R", dict(mat={"steel": ("iron", (0.1, 0.05, 0.03))}))],
    "djinni": [("scimitar", "R", dict(scale=1.0))],
    "efreeti": [("scimitar", "R", dict(mat={"steel": "brass"}))],
    "azer-sentinel": [("warhammer", "R", dict(mat={"steel": "brass"}))],
    "deva": [("mace", "R", dict(mat={"steel": "gold"}))],
    "planetar": [("greatsword", "R")],
    "solar": [("greatsword", "R", dict(mat={"steel": "gold"}))],
    "pit-fiend": [("mace", "R", dict(mat={"steel": "iron"}))],
    "balor": [("longsword", "R", dict(mat={"steel": ("glow", (1.0, 0.35, 0.05))}))],
    "werebear": [("handaxe", "R")],
    "vampire-familiar": [("dagger", "R")],
}
