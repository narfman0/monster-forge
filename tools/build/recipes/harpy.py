"""Harpy (SRD 5.2.1, medium monstrosity), built in Blender.

Look: a haggard woman's upper body on a vulture's lower body, about 1.7 m tall. Her arms are vulture wings: long
fingered dark-brown primaries from the hands, secondaries and tertials along the forearm and upper arm, rows of coverts
and scapulars over them. A ruff of pale, dirty feathers rings the neck and a mantle of dark feathers covers the chest
and shoulders; the midriff is bare and gaunt. From the hips a ragged skirt of feathers and a fanned tail; the thighs are
shaggy feathered drumsticks down past the knee to a backward-pointing heel joint, then bare, scaly grey bird shanks
slant forward to splayed bird feet, three long toes forward and one back, each with a big hooked black talon.
Grey-green, sallow skin, a hollow-cheeked face with a hooked nose, pointed ears, sunken yellow eyes and a thin, cruel
mouth; long, matted black hair. Unarmed: she fights with talons (the clips' melee).

Feathers are a few large connected sheets (one row of feathers each, scalloped or fingered tips), not one closed piece
per feather: the game export keeps 48 tris for every closed piece, which put 130 loose feathers over the budget.
The bird legs ride the humanoid thigh/shin/foot/toe bones (the UAL retarget needs them): the drumstick, the heel knob
and the slanted shank are all on the shin bone, the toes on foot and toe.
"""
import math
import numpy as np
import kit as K
from kit import A, Part, sphere, ellipsoid, cone, sstep, unit
from humanoid import Body, MIR

LOOK = __doc__
M = {}
part = lambda b: (b or "").split(".")[0]


def feather_mat(name, dark, light, rough=0.6):
    m, nt, b = K._new(name); N = K.Nodes(nt)
    col = N.ramp(N.attr("along"), [(0.0, tuple(c * 1.4 for c in dark)), (0.55, dark), (0.92, light), (1.0, tuple(c * 0.6 for c in light))])
    rach = N.ramp(N.attr("across"), [(0.0, (1, 1, 1)), (0.07, (0, 0, 0))])                  # the shaft
    col = N.mix(N.math("MULTIPLY", rach, 0.6), col, (0.4, 0.36, 0.3))
    vane = N.node("ShaderNodeTexWave"); vane.inputs["Scale"].default_value = 60.0; vane.inputs["Distortion"].default_value = 1.5
    N.link(N.rest(), vane.inputs["Vector"])
    v = K._o(vane, "Factor", "Fac")
    col = N.mix(N.math("MULTIPLY", v, 0.25), col, N.mix(1.0, col, (0.6, 0.6, 0.6), "MULTIPLY"))
    N.link(N.grime(col, 0.45), b.inputs["Base Color"])
    K._set(b, rough=rough, sheen=0.3)
    N.link(N.bump(N.math("ADD", v, N.math("MULTIPLY", rach, 1.5)), 0.35, 0.0015), b.inputs["Normal"])
    return m


# ------------------------------------------------------------------ feather rows as single sheets
def tips(n, per, notch, closed, phase=0.0, rag=0.0, seed=0):
    """Per column of a row of n feathers (per columns each): u across its feather (0.5 = the shaft) and the fraction of
    the feather length kept, so every feather ends in a rounded tip and neighbours part in a notch (notch: its depth).
    rag: some feathers are broken short by up to this fraction (filthy, ragged plumage)."""
    nc = n * per + (0 if closed else 1)
    f = np.arange(nc) / per + phase
    u = f % 1.0
    prof = np.sqrt(np.clip(1 - (2 * u - 1) ** 2, 0, 1))
    short = np.random.default_rng(seed).uniform(0, 1, n + 2) ** 2 * rag
    fr = 1 - np.asarray(notch, float) * (1 - prof) - short[np.floor(f).astype(int) % n] * prof
    return u, fr


def scallop(G, fr):
    """Shorten each column j of a grid G[nc, nz] to the fraction fr[j] of its length (resampled, same vertex count)."""
    nc, nz = G.shape[:2]
    s = np.linspace(0, 1, nz)[None, :] * (fr[:, None] * (nz - 1))
    i0 = np.clip(np.floor(s).astype(int), 0, nz - 2); t = (s - i0)[..., None]
    J = np.arange(nc)[:, None]
    return G[J, i0] * (1 - t) + G[J, i0 + 1] * t


def sheet(G, u, closed=False, thick=0.0025):
    """The feather row G[nc, nz] (root to tip along nz) as one closed piece: (V, faces, attrs for feather_mat)."""
    nc, nz = G.shape[:2]
    V, Fs = K.sheet(G, thick, closed_u=closed)
    along = np.tile(np.linspace(0, 1, nz), nc)
    across = np.repeat(np.abs(2 * u - 1), nz)
    return V, Fs, {"along": np.concatenate([along, along]), "across": np.concatenate([across, across])}


def per_vertex(x, nz):
    """A per-column value as a per-vertex array of a sheet (both layers)."""
    v = np.repeat(np.asarray(x, float), nz)
    return np.concatenate([v, v])


def fan(roots, dirs, lens, notch, per=6, nz=8, bow=None, cup=0.06, rag=0.0, seed=0):
    """A row of feathers from given roots/directions/lengths (one each), interpolated into one connected sheet."""
    R, D, L = A(roots).astype(float), A(dirs).astype(float), np.asarray(lens, float)
    n = len(R)
    Nt = np.broadcast_to(np.asarray(notch, float), (n,))
    u, _ = tips(n, per, 0.0, False)
    short = np.random.default_rng(seed).uniform(0, 1, n) ** 2 * rag
    f = np.clip(np.arange(n * per + 1) / per - 0.5, 0, n - 1)
    idx = np.arange(n)
    Rc = np.stack([np.interp(f, idx, R[:, i]) for i in range(3)], 1)
    Dc = np.stack([np.interp(f, idx, D[:, i]) for i in range(3)], 1); Dc /= np.linalg.norm(Dc, axis=1)[:, None]
    Lc = np.interp(f, idx, L); Nc = np.interp(f, idx, Nt)
    prof = np.sqrt(np.clip(1 - (2 * u - 1) ** 2, 0, 1))
    Lc = Lc * (1 - Nc * (1 - prof) - short[np.clip(np.round(f).astype(int), 0, n - 1)] * prof)
    t = np.linspace(0, 1, nz)
    G = Rc[:, None, :] + Dc[:, None, :] * (Lc[:, None] * t[None, :])[..., None]
    if bow is not None:
        G = G + A(bow)[None, None, :] * (cup * Lc[:, None] * t[None, :] ** 2)[..., None]
    return G, u, f


def drape(shape, centre, z0, z1, n, per, nz, off0, off1, notch, side=None, slope=0.3, phase=0.0, rag=0.25, seed=0):
    """A ring of n feathers hugging `shape` from height z0 down to z1 (rays out from centre(z) -> (x, y)); each feather
    stands off a little more toward its tip and never tucks in under a bulge (slope). side(angle) -> length fraction."""
    u, fr = tips(n, per, notch, True, phase, rag, seed)
    nc = len(u)
    a = 2 * np.pi * np.arange(nc) / nc
    D = np.stack([np.cos(a), np.sin(a), np.zeros(nc)], 1)
    zs = np.linspace(z0, z1, nz)
    G = np.zeros((nc, nz, 3)); r_prev = None
    for k, z in enumerate(zs):
        cx, cy = centre(z)
        O = np.tile([cx, cy, z], (nc, 1))
        r = np.clip(((K.trace(shape, O, D, 0.45) - O) * D).sum(1), 0.0, 0.45)
        for _ in range(2):
            r = (np.roll(r, 1) + 2 * r + np.roll(r, -1)) / 4
        if r_prev is not None:
            r = np.maximum(r, r_prev - slope * abs(zs[1] - zs[0]))
        r_prev = r
        t = k / (nz - 1)
        G[:, k] = O + D * (r + off0 + (off1 - off0) * t)[:, None]
    if side is not None:
        fr = fr * side(a)
    return scallop(G, fr), u


# ------------------------------------------------------------------ wings
def wings(B, arm):
    """Each arm carries a vulture wing hanging from it, as four sheets: the flight feathers (fingered primaries from the
    hand, secondaries along the forearm, tertials at the elbow), greater coverts, lesser coverts, scapulars."""
    p = Part("Hrp_Wings")
    UP, W = B.UP, B.W
    for S, sg in (("L", 1), ("R", -1)):
        R = B.arm_R(sg)                                                        # already mirrored for the right arm
        m = MIR if sg < 0 else np.ones(3)

        def ap(x, y, z):
            return B.arm_pt((x, y, z), sg)

        def ad(x, y, z):
            return unit(R @ np.array([x, y, z], float))
        nrm = ad(0, 1, 0.42)                                                   # the hanging wing's back face

        def rows():
            fl = []
            for i in range(10):                                                # primaries: fanned from the hand
                t = i / 9.0; ang = math.radians(10 + 72 * t)
                fl.append((W + 0.06 - 0.05 * t, (0.012, -0.004), (math.cos(ang), 0.28, -math.sin(ang)), 0.64 - 0.2 * t, 0.42 - 0.12 * t))
            for i in range(11):                                                # secondaries along the forearm
                t = i / 10.0
                fl.append((W - 0.01 - (B.FORE + 0.05) * t, (0.02, -0.006), (0.12 - 0.2 * t, 0.42, -1.0), 0.46 - 0.06 * t, 0.2))
            for i in range(6):                                                 # tertials at the elbow
                t = i / 5.0
                fl.append((UP + 0.02 - 0.18 * t, (0.03, -0.004), (-0.2 - 0.25 * t, 0.5, -1.0), 0.38 - 0.1 * t, 0.22))
            gc = [(W + 0.04 - (W + 0.04 - UP + 0.12) * (i / 13.0), (0.018, 0.006), (0.2 - 0.4 * i / 13.0, 0.45, -1.0), 0.26, 0.22)
                  for i in range(14)]
            lc = [(W + 0.02 - (W - UP + 0.1) * (i / 11.0), (0.012, 0.02), (0.1 - 0.3 * i / 11.0, 0.5, -1.0), 0.13, 0.25) for i in range(12)]
            sc = [(0.02 + 0.22 * (i / 6.0), (0.03, 0.03), (-0.3, 0.6, -1.0), 0.2 + 0.06 * (i / 6.0), 0.25) for i in range(7)]
            return ((fl, 0.0, "Flight"), (gc, 0.008, "Cov"), (lc, 0.016, "Les"), (sc, 0.012, "Sca"))

        for fs, lift, kind in rows():
            xs = np.array([f[0] for f in fs])
            roots = [ap(x, yz[0], yz[1]) + nrm * lift for x, yz, _, _, _ in fs]
            dirs = [ad(*d) for _, _, d, _, _ in fs]
            G, u, f = fan(roots, dirs, [f[3] for f in fs], [f[4] for f in fs], per=6 if kind == "Flight" else 4,
                          nz=9 if kind == "Flight" else 6, bow=nrm, cup=0.05, rag=0.15, seed=len(fs) + (0 if sg > 0 else 50))
            nz = G.shape[1]
            x = np.interp(f, np.arange(len(xs)), xs)                           # where along the arm each column is rooted
            hand = sstep(W - 0.03, W + 0.02, x)
            upper = (1 - hand) * (1 - sstep(UP - 0.04, UP + 0.05, x))
            shld = upper * 0.5 * (1 - sstep(0.02, 0.12, x))
            wts = {f"hand.{S}": hand, f"forearm.{S}": (1 - hand) - upper, f"upper_arm.{S}": upper - shld, f"shoulder.{S}": shld}
            V, Fs, at = sheet(G, u)
            p.add((V, Fs), M["flight"] if kind == "Flight" else M["plume"], weights={k: per_vertex(v, nz) for k, v in wts.items()}, attrs=at)
    p.object(arm)


# ------------------------------------------------------------------ plumage: ruff, mantle, skirt, tail, thighs
def plumage(B, arm):
    T, KZ = B.T, B.KNEE[2]
    keep_m = lambda b: part(b) in ("chest", "spine", "neck", "shoulder")
    Sm = B.S.only(keep_m)
    ctr = lambda z: (0.0, 0.012)
    p = Part("Hrp_Plumage")
    side = lambda a: 0.42 + 0.58 * np.abs(np.sin(a)) ** 0.7                   # short over the shoulders, long front and back
    for z0, z1, n, off0, off1, notch, mat, ph in ((T + 0.585, T + 0.27, 18, 0.006, 0.022, 0.3, "plume", 0.0),
                                                  (T + 0.635, T + 0.47, 16, 0.014, 0.032, 0.35, "ruff", 0.5)):
        G, u = drape(Sm, ctr, z0, z1, n, 5, 8, off0, off1, notch, side=side, phase=ph, rag=0.3, seed=int(z0 * 100))
        V, Fs, at = sheet(G, u, closed=True)
        p.add((V, Fs), M[mat], weights=B.weights(V, Sm), attrs=at)
    # a ragged skirt of feathers from the hips, two layers, weighted hips-dominant like any skirt
    trunk = B.S.only(lambda b: part(b) in ("hips", "spine"))
    for z0, z1, off, flare, ph in ((T + 0.14, T - 0.12, 0.02, 0.05, 0.0), (T + 0.04, T - 0.23, 0.01, 0.035, 0.5)):
        n, per, nz = 16, 6, 10
        G, _, _ = B.skirt(z0, z1, off=off, flare=flare, ripple=0.004, folds=n, na=n * per, nz=nz, loose=0.5)
        for k in range(nz):                                                 # the roots grow from the skin, no waistband
            t = k / (nz - 1)
            O = np.tile([0.0, 0.012, G[0, k, 2]], (len(G), 1))
            D = G[:, k] - O; D[:, 2] = 0; r = np.linalg.norm(D, axis=1); D /= r[:, None]
            rb = ((K.trace(trunk, O, D, 0.45) - O) * D).sum(1) + 0.005
            G[:, k] = O + D * (rb + (r - rb) * sstep(0.0, 0.4, t))[:, None]
        u, fr = tips(n, per, 0.3, True, ph, rag=0.3, seed=int(z0 * 100))
        G = scallop(G, fr)
        V, Fs, at = sheet(G, u, closed=True)
        p.add((V, Fs), M["plume"], weights=B.skirt_weights(V), attrs=at)
    # a fanned tail at the back of the hips
    Sh = B.S.only(lambda b: part(b) == "hips")
    xs = np.linspace(-0.07, 0.07, 9)
    O = np.stack([xs, np.zeros(9), np.full(9, T - 0.02)], 1)
    roots = K.trace(Sh, O, np.tile([0, 1.0, 0], (9, 1)), 0.4) + np.array([0, 0.02, 0])
    dirs = [unit((x * 3.5, 0.75, -1.0)) for x in xs]
    G, u, _ = fan(roots, dirs, 0.36 - 0.9 * np.abs(xs), 0.3, per=5, nz=8, bow=(0, 1.0, 0), cup=0.12, rag=0.25, seed=5)
    V, Fs, at = sheet(G, u, thick=0.003)
    p.add((V, Fs), M["flight"], bone="hips", attrs=at)
    # shaggy feathered thighs: overlapping rings down each leg to the heel joint, each ring on its own leg only
    for S, sg in (("L", 1), ("R", -1)):
        m = MIR if sg < 0 else np.ones(3)
        Sl = B.S.only(lambda b, S=S: b in (f"thigh.{S}", f"shin.{S}"))
        H, Kn, Hl = B.HIP * m, B.KNEE * m, B.HEEL * m

        def ctr_leg(z, H=H, Kn=Kn, Hl=Hl):
            a, b = (H, Kn) if z >= Kn[2] else (Kn, Hl)
            t = (a[2] - z) / (a[2] - b[2])
            c = a + (b - a) * t
            return c[0], c[1]
        step = (T - 0.06 - 0.15 - (B.HEEL[2] + 0.03)) / 5
        for i in range(6):                                                  # six shingled rows, the last one ending at the heel
            z0 = T - 0.06 - step * i
            G, u = drape(Sl, ctr_leg, z0, z0 - 0.15, 14, 5, 7, 0.006, 0.024, 0.32, slope=0.5, phase=0.5 * (i % 2),
                         rag=0.3, seed=10 * i + (1 if sg > 0 else 2))
            G[..., 0] = sg * np.maximum(sg * G[..., 0], 0.014)               # flat on the inner side: never across the crotch
            V, Fs, at = sheet(G, u, closed=True)
            zz = V[:, 2]
            ws = sstep(KZ + 0.02, KZ - 0.06, zz)
            p.add((V, Fs), M["plume"], weights={f"thigh.{S}": 1 - ws, f"shin.{S}": ws}, attrs=at)
    p.object(arm)


# ------------------------------------------------------------------ legs
def bird_legs(B):
    """Swap the human shins and feet for a vulture's: the feathered drumstick runs back from the knee to a heel knob,
    the bare scaly shank slants forward from there to the foot, and three toes splay forward, one back."""
    B.S.ops = [o for o in B.S.ops if not (o[0] == "u" and part(o[3]) in ("shin", "foot", "toe"))]
    Kn = B.KNEE
    B.HEEL = np.array([0.104, 0.07, Kn[2] - 0.2])
    B.ANKP = np.array([0.105, -0.004, 0.072])
    B.PAD = np.array([0.105, -0.03, 0.042])
    B.TOES = []
    s = B.S; n0 = len(s.ops)
    for S, sg in (("L", 1), ("R", -1)):
        m = MIR if sg < 0 else np.ones(3)
        sh, ft, to = f"shin.{S}", f"foot.{S}", f"toe.{S}"
        s.add(sphere((Kn + (0, -0.006, 0)) * m, 0.05), 0.025, sh, 0.05)
        s.add(cone(Kn * m, B.HEEL * m, 0.055, 0.034), 0.03, sh, 0.05)                                      # the drumstick
        s.add(ellipsoid(((Kn + B.HEEL) / 2 + (0, 0.004, 0.02)) * m, (0.05, 0.056, 0.11)), 0.03, sh, 0.05)
        s.add(sphere(B.HEEL * m, 0.03), 0.02, sh, 0.04)                                                      # the heel joint
        s.add(cone(B.HEEL * m, B.ANKP * m, 0.025, 0.02), 0.015, sh, 0.04)                                  # the shank
        s.add(sphere(B.ANKP * m, 0.024), 0.012, ft, 0.03)
        s.add(ellipsoid(B.PAD * m, (0.034, 0.04, 0.024)), 0.015, ft, 0.03)
        for ang, L, r0 in ((-30, 0.13, 0.016), (0, 0.16, 0.018), (30, 0.13, 0.016), (180, 0.07, 0.016)):
            d = np.array([math.sin(math.radians(ang)), -math.cos(math.radians(ang)), 0.0])
            p0 = B.PAD + d * 0.015 + (0, 0, -0.004)
            p1 = p0 + d * L * 0.5 + (0, 0, -0.008)
            p2 = p0 + d * L + (0, 0, -0.02)
            dist = to if ang != 180 else ft
            s.add(cone(p0 * m, p1 * m, r0, r0 * 0.85), 0.01, ft, 0.03)
            s.add(cone(p1 * m, p2 * m, r0 * 0.85, r0 * 0.62), 0.008, dist, 0.03)
            B.TOES.append((S, sg, p2 * m, unit(d * m), r0 * 0.62, dist))
    # move the new pieces in after the thighs, ahead of the floor cut: a sub-shape of just shins and feet (the scale
    # shell) must not start with a cut, or the cut's half-space becomes the field and meshes as a floor slab
    new = s.ops[n0:]; del s.ops[n0:]
    i = max(j for j, o in enumerate(s.ops) if o[0] == "u" and part(o[3]) == "thigh") + 1
    s.ops[i:i] = new


def talons(B, arm):
    """A big hooked black talon on every toe (8 closed pieces in all)."""
    p = Part("Hrp_Talons")
    z = np.array([0, 0, 1.0])
    for S, sg, tip, d, r, bone in B.TOES:
        big = 1.5 if bone.startswith("foot") else 1.35
        t0 = tip - d * 0.01
        path = K.smooth_path([t0, t0 + d * 0.035 * big + z * 0.014, t0 + d * 0.065 * big + z * 0.002, t0 + d * 0.075 * big - z * 0.016], 12)
        path[:, 2] = np.maximum(path[:, 2], 0.004)
        p.add(K.tube(path, np.linspace(r * 1.25, 0.0012, 12) ** 1.0, 10), M["talon"], bone=bone)
    p.object(arm, sharp=50)


def hair(B, arm):
    from kit import Shape, Offset, Union, chain
    hp, H, T = B.hp, B.head, B.T
    cap = Shape(); cap.add(ellipsoid(hp(0, 0.016, 0.02), np.array((0.088, 0.106, 0.104)) * H), bone="head", r=0.1)
    n = unit((0.0, 0.5, 0.86)); p0 = hp(0, -0.08, 0.05)
    locks = Shape()
    rng = np.random.default_rng(3)
    zs = np.linspace(B.N1[2] + 0.05, T + 0.28, 7)
    for x0 in np.linspace(-0.075, 0.075, 7):
        sway = rng.normal(0, 0.012, 7)
        pts = [hp(x0, 0.07, 0.06), hp(x0 * 1.1, 0.1, 0.0)] + [np.array([x0 * (1.3 + 0.4 * i / 6) + sway[i], 0.11 + 0.02 * i, zs[i]]) for i in range(7)]
        locks.add(chain(pts, [0.026 * H, 0.03 * H] + list(np.linspace(0.03, 0.012, 7))), 0.02, "head", 0.1)
    for sg in (1, -1):                                                                  # strands falling past the face
        pts = [hp(sg * 0.06, -0.06, 0.06), hp(sg * 0.085, -0.05, -0.03), hp(sg * 0.095, -0.04, -0.1), np.array([sg * 0.11, -0.03, B.N0[2]]),
               np.array([sg * 0.12, -0.06, T + 0.46])]
        locks.add(chain(pts, [0.016 * H, 0.02 * H, 0.018 * H, 0.014, 0.008]), 0.014, "head", 0.1)
    hairf = Union(Offset(cap, 0.0, [lambda P: -((P - A(p0)) @ A(n))]), locks)
    lo = np.array([-0.26, -0.2, T + 0.24]); hi = np.array([0.26, 0.34, B.top + 0.04])
    V, Q = hairf.mesh(lo, hi, 0.005 if B.fast else 0.0026, band=8)
    Nn = K.vertex_normals(V, Q)
    V = V + Nn * (0.003 * K.lumps(V * np.array([1.0, 1.0, 0.2]), 240, 3, 11) + 0.005 * K.lumps(V * np.array([1.0, 1.0, 0.3]), 45, 4, 7))[:, None]
    wh = sstep(B.N0[2] + 0.01, B.N1[2] + 0.03, V[:, 2])
    Part("Hrp_Hair").add((V, Q), M["hair"], weights={"head": wh, "chest": 1 - wh}).object(arm, sharp=40)


def build(fast):
    B = Body("Hrp", fast=fast, height=1.7, legs=1.04, arms=1.08, hands=1.15, feet=1.1, shoulders=0.92, hips=0.98, waist=0.78,
             neck=0.85, bulk=0.82, bust=0.5, jaw=0.95, chin=1.05, brow=1.15, nose=1.12, snub=0.0, lips=0.65, mouth=1.1,
             cheek=0.75, ears="point", ear=1.15, eyes=0.95, lid=8.0, lid_low=17.0, gaunt=0.6)
    hp, H = B.hp, B.head
    for sg in (1, -1):
        B.S.cut(ellipsoid(hp(sg * 0.05, -0.05, -0.05), np.array((0.014, 0.02, 0.018)) * H), 0.012)          # hollow cheeks
    bird_legs(B)
    M["skin"] = K.skin("Hrp_Skin", (0.2, 0.21, 0.15), lip=(0.12, 0.07, 0.07), scale=K.SCALE, wrinkles=0.8, blotch=0.5)
    M["eye"] = K.eye("Hrp_Eye", (0.75, 0.6, 0.05), white=(0.6, 0.55, 0.35), size=1.1)
    M["flight"] = feather_mat("Hrp_Flight", (0.016, 0.012, 0.009), (0.05, 0.04, 0.03))
    M["plume"] = feather_mat("Hrp_Plume", (0.022, 0.016, 0.011), (0.065, 0.05, 0.035), rough=0.7)
    M["ruff"] = feather_mat("Hrp_Ruff", (0.09, 0.08, 0.06), (0.2, 0.18, 0.14), rough=0.75)
    M["scales"] = K.scales("Hrp_Scales", (0.16, 0.15, 0.13), (0.04, 0.04, 0.035), size=300.0, metal=0.0, rough=0.6)
    M["talon"] = K.flat("Hrp_Talon", (0.015, 0.013, 0.012), 0.25, coat=0.6)
    M["hair"] = K.hair("Hrp_Hair", (0.02, 0.02, 0.022), rough=0.55, sheen=0.05)
    arm = K.armature("Hrp_Rig", B.bones())
    B.build(arm, M["skin"], M["eye"])
    # the bare shanks and feet wear scales (a shell over the skin from just under the feathered hem down)
    V, Q, w = B.wear(0.0035, lambda b: part(b) in ("shin", "foot", "toe"), [lambda P: P[:, 2] - (B.HEEL[2] + 0.06)])
    Part("Hrp_LegScales").add((V, Q), M["scales"], weights=w).object(arm, sharp=40)
    wings(B, arm)
    plumage(B, arm)
    talons(B, arm)
    hair(B, arm)
    return arm
