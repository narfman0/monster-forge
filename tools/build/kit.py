"""Building blocks for creatures modelled in code (tools/build/recipes/<id>.py -> a rigged hero .blend).

Organic parts (head, limbs) are signed-distance shapes meshed with surface nets; each primitive is tagged with
the bone it belongs to, so skin weights come from the same shapes. Hard parts (shell, straps, metal, glass) are
grids, tubes, lathes and ribbons. Every mesh ends up as real geometry with vertex groups and one Armature
modifier, nothing else, so the result exports to glTF and can be re-rigged by another pipeline.
Conventions: metres, Z up, the character faces -Y, its left side is +X, bone names as in humanoid.py
(the names tools/ext_rig.py map_bones understands).
"""
import bpy, bmesh, math
import numpy as np
from mathutils import Vector, Matrix

F = np.float32


def A(v):
    return np.asarray(v, F)


def unit(v):
    v = np.asarray(v, float)
    return v / max(1e-12, np.linalg.norm(v))


# ---------------------------------------------------------------- signed distance shapes
def sphere(c, r):
    c = A(c)
    return lambda P: np.linalg.norm(P - c, axis=1) - F(r)


def ellipsoid(c, r, R=None):
    """R: 3x3 whose columns are the ellipsoid's axes in world space."""
    c = A(c); r = A(r); R_ = None if R is None else A(R)

    def f(P):
        Q = P - c
        if R_ is not None:
            Q = Q @ R_
        k0 = np.linalg.norm(Q / r, axis=1); k1 = np.linalg.norm(Q / (r * r), axis=1)
        return k0 * (k0 - 1.0) / np.maximum(k1, 1e-9)
    return f


def cone(a, b, ra, rb=None):
    """Capsule from a to b whose radius runs from ra to rb."""
    a = A(a); b = A(b); rb = ra if rb is None else rb
    ba = b - a; bb = float(ba @ ba)

    def f(P):
        pa = P - a
        h = np.clip((pa @ ba) / bb, 0.0, 1.0)
        return np.linalg.norm(pa - h[:, None] * ba, axis=1) - (ra + (rb - ra) * h)
    return f


def chain(pts, radii):
    fs = [cone(pts[i], pts[i + 1], radii[i], radii[i + 1]) for i in range(len(pts) - 1)]
    return lambda P: np.minimum.reduce([f(P) for f in fs])


def torus(c, axis, R, r):
    c = A(c); ax = A(unit(axis))

    def f(P):
        Q = P - c; h = Q @ ax
        rad = np.linalg.norm(Q - h[:, None] * ax, axis=1)
        return np.sqrt((rad - R) ** 2 + h * h) - r
    return f


def rbox(c, half, R=None, rnd=0.0):
    c = A(c); half = A(half) - rnd; R_ = None if R is None else A(R)

    def f(P):
        Q = P - c
        if R_ is not None:
            Q = Q @ R_
        q = np.abs(Q) - half
        return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(axis=1), 0) - rnd
    return f


def below(z):
    return lambda P: P[:, 2] - z


def above(z):
    return lambda P: z - P[:, 2]


def smin(a, b, k):
    if k <= 0:
        return np.minimum(a, b)
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b * (1 - h) + a * h - k * h * (1 - h)


def smax(a, b, k):
    return -smin(-a, -b, k)


class Shape:
    """Union of tagged primitives, minus cuts."""

    def __init__(self):
        self.ops = []

    def add(self, f, k=0.015, bone=None, r=0.05):
        """`bone`: who moves this piece; `r`: its rough thickness, which sets how wide the weight blend is."""
        self.ops.append(("u", f, k, bone, r)); return self

    def cut(self, f, k=0.004):
        self.ops.append(("c", f, k, None, 0)); return self

    def __call__(self, P):
        d = None
        for op, f, k, _, _ in self.ops:
            v = f(P)
            d = v if d is None else (smin(d, v, k) if op == "u" else smax(d, -v, k))
        return d

    def trace(self, origin, direction, far=0.5):
        """Outermost surface point along a ray from `origin` (march inward from `far` out)."""
        d = A(unit(direction)); t = float(far)
        for _ in range(96):
            v = float(self((A(origin) + d * t)[None, :])[0])
            if v < 2e-4:
                break
            t = max(t - v * 0.9, 0.0)                              # never march back past the origin (a miss ends there)
            if t == 0.0:
                break
        return A(origin) + d * t

    def weights(self, P, sharp=0.12):
        """{bone: weight per point}: each bone's nearest tagged primitive, softmax over distance."""
        per = {}
        for op, f, k, bone, r in self.ops:
            if op != "u" or bone is None:
                continue
            e = np.exp(-np.maximum(f(P), 0.0) / max(0.0015, sharp * r))
            per[bone] = np.maximum(per[bone], e) if bone in per else e
        tot = sum(per.values()) + 1e-12
        w = {b: v / tot for b, v in per.items()}
        for b in w:
            w[b][w[b] < 0.03] = 0.0
        tot = sum(w.values()) + 1e-12
        return {b: v / tot for b, v in w.items()}

    def only(self, keep, cuts=True):
        """A new Shape of just the pieces whose bone passes `keep(bone)` (and, by default, every cut)."""
        s = Shape(); s.ops = [o for o in self.ops if (o[0] == "u" and keep(o[3])) or (o[0] == "c" and cuts)]
        return s

    def _band(self, lo, n, h, B):
        """Sample the field only near the surface: blocks of B^3 cells whose centre is far from it keep the centre's value."""
        nb = -(-n // B)
        cx = [(lo[a] + (np.arange(nb[a]) * B + (B - 1) / 2) * h) for a in range(3)]
        C = np.stack(np.meshgrid(*cx, indexing="ij"), -1).reshape(-1, 3).astype(F)
        d = np.concatenate([self(C[i:i + 1500000]) for i in range(0, len(C), 1500000)]).astype(F)
        vol = np.repeat(np.repeat(np.repeat(d.reshape(nb), B, 0), B, 1), B, 2)[:n[0], :n[1], :n[2]].copy()
        keep = np.nonzero(np.abs(d) < B * h * 0.87 * 2.5)[0]
        off = np.stack(np.meshgrid(np.arange(B), np.arange(B), np.arange(B), indexing="ij"), -1).reshape(-1, 3)
        bi = np.stack(np.unravel_index(keep, nb), 1) * B
        for i0 in range(0, len(keep), 2500):
            idx = (bi[i0:i0 + 2500, None, :] + off[None]).reshape(-1, 3)
            idx = idx[(idx < n).all(1)]
            vol[idx[:, 0], idx[:, 1], idx[:, 2]] = self((lo + idx * h).astype(F))
        return vol

    def mesh(self, lo, hi, h, smooth=2, band=0):
        """`band` = block size (8 is good) to sample only near the surface: for big, mostly empty boxes (a whole body)."""
        lo = np.asarray(lo, float); hi = np.asarray(hi, float)
        n = np.ceil((hi - lo) / h).astype(int) + 1
        if band:
            V, Q = surface_nets(self._band(lo, n, h, band), lo, h)
            for _ in range(smooth):
                V = relax(V, Q, 0.5)
            return V, Q
        xs = (lo[0] + h * np.arange(n[0])).astype(F); ys = (lo[1] + h * np.arange(n[1])).astype(F)
        zs = (lo[2] + h * np.arange(n[2])).astype(F)
        vol = np.empty(tuple(n), F)
        Y, Z = np.meshgrid(ys, zs, indexing="ij")
        yz = np.stack([Y.ravel(), Z.ravel()], 1)
        step = max(1, int(1.5e6 // len(yz)))
        for i0 in range(0, n[0], step):
            xx = xs[i0:i0 + step]
            P = np.empty((len(xx) * len(yz), 3), F)
            P[:, 0] = np.repeat(xx, len(yz)); P[:, 1:] = np.tile(yz, (len(xx), 1))
            vol[i0:i0 + step] = self(P).reshape(len(xx), n[1], n[2])
        V, Q = surface_nets(vol, lo, h)
        for _ in range(smooth):
            V = relax(V, Q, 0.5)
        return V, Q


class Offset(Shape):
    """Another Shape grown by `off` and kept only where every clip function is negative. Meshes and weighs like the
    Shape it wraps, so a garment made this way follows the body under it exactly, in rest and in motion."""

    def __init__(self, base, off=0.0, clips=()):
        self.base = base; self.off = off; self.clips = list(clips); self.ops = base.ops

    def __call__(self, P):
        d = self.base(P) - F(self.off)
        for g in self.clips:
            d = np.maximum(d, g(P))
        return d


def trace(f, O, D, far=0.5, it=80):
    """Many rays at once: for each origin and direction, the outermost point of the field f along it (march inward
    from `far` out). A ray that meets nothing ends up back at its origin."""
    O = A(O); D = A(D); D = D / np.maximum(np.linalg.norm(D, axis=1), 1e-9)[:, None]
    t = np.full(len(O), far, F)
    for _ in range(it):
        v = f(O + D * t[:, None])
        t = np.maximum(t - np.maximum(v, 0.0) * 0.9, 0.0)
    return O + D * t[:, None]


def grad(f, P, e=0.002):
    """Unit outward normals of the field f at points P."""
    P = A(P)
    g = np.stack([f(P + d) - f(P - d) for d in (np.eye(3) * e).astype(F)], 1)
    return g / np.maximum(np.linalg.norm(g, axis=1), 1e-9)[:, None]


def lumps(V, freq, seed=0, n=5):
    """Cheap smooth noise in -1..1 (a few sine waves in random directions) for roughing up fur and hems."""
    r = np.random.default_rng(seed); out = 0.0
    for i in range(n):
        d = unit(r.normal(size=3))
        out = out + np.sin(np.asarray(V, float) @ d * freq * (1 + 0.37 * i) + r.uniform(0, 6.28))
    return out / n


class Hang(Shape):
    """A garment field that falls: `base` plus the cross-sections of `drape` (the torso) above each point extruded
    straight down (a few drops, each pulled in a little), so fabric hangs from the chest over the waist and from the
    belly over the hips instead of wrapping every contour. Only sections below `zmax` hang."""

    def __init__(self, base, drape, zmax, drops=(0.025, 0.05, 0.08, 0.12, 0.17, 0.23), pull=0.12):
        self.base, self.drape, self.zmax, self.drops, self.pull = base, drape, F(zmax), drops, F(pull)
        self.ops = base.ops

    def __call__(self, P):
        d = self.base(P)
        for dz in self.drops:
            Q = P.copy(); Q[:, 2] += F(dz)
            h = self.drape(Q) + self.pull * F(dz)
            h = np.where(Q[:, 2] <= self.zmax, h, F(1e3))
            d = np.minimum(d, h)
        return d


class Union(Shape):
    """Several fields as one (hard union): Union(Offset(cap, 0, [hairline]), locks)."""

    def __init__(self, *fs):
        self.fs = fs; self.ops = []

    def __call__(self, P):
        return np.minimum.reduce([f(P) for f in self.fs])


def surface_nets(vol, origin, h):
    """Quad mesh of the zero surface of a sampled field (negative inside)."""
    s = vol < 0
    nx, ny, nz = vol.shape
    cnt = np.zeros((nx - 1, ny - 1, nz - 1), np.int8)
    corners = [(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)]
    for i, j, k in corners:
        cnt += s[i:nx - 1 + i, j:ny - 1 + j, k:nz - 1 + k]
    act = (cnt > 0) & (cnt < 8)
    ci, cj, ck = np.nonzero(act)
    m = len(ci)
    idx = -np.ones(act.shape, np.int64); idx[act] = np.arange(m)
    acc = np.zeros((m, 3)); num = np.zeros(m)
    for a in corners:
        for ax in range(3):
            if a[ax] == 1:
                continue
            b = list(a); b[ax] = 1
            va = vol[ci + a[0], cj + a[1], ck + a[2]].astype(float); vb = vol[ci + b[0], cj + b[1], ck + b[2]].astype(float)
            cross = (va < 0) != (vb < 0)
            t = np.where(cross, va / np.where(cross, va - vb, 1.0), 0.0)
            p = np.array(a, float)[None, :].repeat(m, 0); p[:, ax] += t
            acc[cross] += p[cross]; num[cross] += 1
    V = np.asarray(origin, float) + (np.stack([ci, cj, ck], 1) + acc / num[:, None]) * h
    quads = []
    a = s[:-1, 1:-1, 1:-1]; b = s[1:, 1:-1, 1:-1]; e = a != b
    i, j, k = np.nonzero(e); j = j + 1; k = k + 1
    q = np.stack([idx[i, j - 1, k - 1], idx[i, j, k - 1], idx[i, j, k], idx[i, j - 1, k]], 1)
    fl = ~a[e]; q[fl] = q[fl][:, ::-1]; quads.append(q)
    a = s[1:-1, :-1, 1:-1]; b = s[1:-1, 1:, 1:-1]; e = a != b
    i, j, k = np.nonzero(e); i = i + 1; k = k + 1
    q = np.stack([idx[i - 1, j, k - 1], idx[i - 1, j, k], idx[i, j, k], idx[i, j, k - 1]], 1)
    fl = ~a[e]; q[fl] = q[fl][:, ::-1]; quads.append(q)
    a = s[1:-1, 1:-1, :-1]; b = s[1:-1, 1:-1, 1:]; e = a != b
    i, j, k = np.nonzero(e); i = i + 1; j = j + 1
    q = np.stack([idx[i - 1, j - 1, k], idx[i, j - 1, k], idx[i, j, k], idx[i - 1, j, k]], 1)
    fl = ~a[e]; q[fl] = q[fl][:, ::-1]; quads.append(q)
    Q = np.concatenate(quads)
    return V, Q[(Q >= 0).all(axis=1)]


def relax(V, Q, lam=0.5):
    acc = np.zeros_like(V); num = np.zeros(len(V))
    for a, b in ((0, 1), (1, 2), (2, 3), (3, 0)):
        np.add.at(acc, Q[:, a], V[Q[:, b]]); np.add.at(num, Q[:, a], 1)
        np.add.at(acc, Q[:, b], V[Q[:, a]]); np.add.at(num, Q[:, b], 1)
    return V + lam * (acc / np.maximum(num, 1)[:, None] - V)


def vertex_normals(V, Q):
    n = np.cross(V[Q[:, 1]] - V[Q[:, 0]], V[Q[:, 3]] - V[Q[:, 0]])
    N = np.zeros_like(V)
    for c in range(Q.shape[1]):
        np.add.at(N, Q[:, c], n)
    return N / np.maximum(np.linalg.norm(N, axis=1), 1e-12)[:, None]


def sstep(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


# ---------------------------------------------------------------- hard-surface generators (return V, [faces])
def xf(V, M):
    M = np.asarray(M, float)
    return np.asarray(V, float) @ M[:3, :3].T + M[:3, 3]


def frame(origin, z, x=None):
    """4x4 with its Z along `z` (and X near `x`) at `origin`."""
    z = unit(z)
    x = np.array([1.0, 0, 0]) if x is None else np.asarray(x, float)
    if abs(z @ unit(x)) > 0.95:
        x = np.array([0, 1.0, 0])
    y = unit(np.cross(z, x)); x = np.cross(y, z)
    M = np.eye(4); M[:3, 0] = x; M[:3, 1] = y; M[:3, 2] = z; M[:3, 3] = origin
    return M


def roty(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    M = np.eye(4); M[0, 0] = c; M[0, 2] = s; M[2, 0] = -s; M[2, 2] = c
    return M


def rotz(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    M = np.eye(4); M[0, 0] = c; M[0, 1] = -s; M[1, 0] = s; M[1, 1] = c
    return M


def rotx(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    M = np.eye(4); M[1, 1] = c; M[1, 2] = -s; M[2, 1] = s; M[2, 2] = c
    return M


def move(v):
    M = np.eye(4); M[:3, 3] = v
    return M


def grid_quads(nu, nv, closed_u=False, closed_v=False, flip=False, offset=0):
    I, J = np.meshgrid(np.arange(nu if closed_u else nu - 1), np.arange(nv if closed_v else nv - 1), indexing="ij")
    I2 = (I + 1) % nu; J2 = (J + 1) % nv
    q = np.stack([I * nv + J, I2 * nv + J, I2 * nv + J2, I * nv + J2], -1).reshape(-1, 4)
    return (q[:, ::-1] if flip else q) + offset


def grid_normals(G, closed_u=False, closed_v=False):
    du = (np.roll(G, -1, 0) - np.roll(G, 1, 0)) if closed_u else np.gradient(G, axis=0)
    dv = (np.roll(G, -1, 1) - np.roll(G, 1, 1)) if closed_v else np.gradient(G, axis=1)
    n = np.cross(du, dv)
    return n / np.maximum(np.linalg.norm(n, axis=2), 1e-12)[:, :, None]


def sheet(G, t, closed_u=False, flip=False):
    """Give a grid surface G[nu, nv, 3] a thickness t, growing away from its normal (du x dv; `flip` reverses)."""
    nu, nv = G.shape[:2]
    n = grid_normals(G, closed_u) * (-1.0 if flip else 1.0)
    V = np.concatenate([G.reshape(-1, 3), (G - n * t).reshape(-1, 3)])
    o = nu * nv
    Fs = [grid_quads(nu, nv, closed_u, flip=flip), grid_quads(nu, nv, closed_u, flip=not flip, offset=o)]
    iu = np.arange(nu if closed_u else nu - 1); iu2 = (iu + 1) % nu; jv = np.arange(nv - 1)
    Fs.append(np.stack([iu2 * nv, iu * nv, iu * nv + o, iu2 * nv + o], 1))
    Fs.append(np.stack([iu * nv + nv - 1, iu2 * nv + nv - 1, iu2 * nv + nv - 1 + o, iu * nv + nv - 1 + o], 1))
    if not closed_u:
        Fs.append(np.stack([jv, jv + 1, jv + 1 + o, jv + o], 1))
        b = (nu - 1) * nv
        Fs.append(np.stack([b + jv + 1, b + jv, b + jv + o, b + jv + 1 + o], 1))
    return V, [np.concatenate(Fs)]


def path_frames(pts, up=None):
    pts = np.asarray(pts, float); n = len(pts)
    T = np.gradient(pts, axis=0); T /= np.maximum(np.linalg.norm(T, axis=1), 1e-12)[:, None]
    N = np.zeros_like(T)
    ref = np.array([0, 0, 1.0]) if up is None else np.asarray(up, float)
    if abs(T[0] @ unit(ref)) > 0.92:
        ref = np.array([1.0, 0, 0])
    N[0] = unit(ref - T[0] * (ref @ T[0]))
    for i in range(1, n):
        v = N[i - 1] - T[i] * (N[i - 1] @ T[i]); N[i] = unit(v)
    return T, N, np.cross(T, N)


def smooth_path(pts, n=40, closed=False):
    """Catmull-Rom through the points, n samples."""
    P = np.asarray(pts, float)
    if closed:
        P = np.concatenate([P[-1:], P, P[:2]])
    else:
        P = np.concatenate([2 * P[:1] - P[1:2], P, 2 * P[-1:] - P[-2:-1]])
    m = len(P) - 3
    ts = np.linspace(0, m, n, endpoint=not closed)
    out = []
    for t in ts:
        i = min(int(t), m - 1); u = t - i
        p0, p1, p2, p3 = P[i], P[i + 1], P[i + 2], P[i + 3]
        out.append(0.5 * ((2 * p1) + (-p0 + p2) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u * u + (-p0 + 3 * p1 - 3 * p2 + p3) * u ** 3))
    return np.array(out)


def tube(pts, r, n=12, caps=True, up=None, squash=1.0):
    """Tube along pts; r a number or one per point. squash < 1 flattens it along its normal (oval hoses, straps)."""
    pts = np.asarray(pts, float); m = len(pts)
    r = np.full(m, r, float) if np.isscalar(r) else np.asarray(r, float)
    T, N, B = path_frames(pts, up)
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    V = pts[:, None, :] + r[:, None, None] * (np.cos(a)[None, :, None] * N[:, None, :] * squash + np.sin(a)[None, :, None] * B[:, None, :])
    V = V.reshape(-1, 3)
    Fs = [grid_quads(m, n, closed_v=True, flip=True)]
    if caps:
        V = np.concatenate([V, pts[:1], pts[-1:]])
        j = np.arange(n); j2 = (j + 1) % n
        Fs.append(np.stack([np.full(n, m * n), j, j2], 1))
        Fs.append(np.stack([np.full(n, m * n + 1), (m - 1) * n + j2, (m - 1) * n + j], 1))
    return V, Fs


def lathe(profile, n=24, M=None, caps=True):
    """Spin (radius, z) pairs round the Z axis."""
    pr = np.asarray(profile, float); m = len(pr)
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    V = np.stack([pr[:, 0:1] * np.cos(a)[None, :], pr[:, 0:1] * np.sin(a)[None, :], np.repeat(pr[:, 1:2], n, 1)], -1).reshape(-1, 3)
    Fs = [grid_quads(m, n, closed_v=True)]
    c0, c1 = caps if isinstance(caps, (tuple, list)) else (caps, caps)      # close the first / last end of the profile
    V = np.concatenate([V, [[0, 0, pr[0, 1]]], [[0, 0, pr[-1, 1]]]])
    j = np.arange(n); j2 = (j + 1) % n
    if c0:
        Fs.append(np.stack([np.full(n, m * n), j2, j], 1))
    if c1:
        Fs.append(np.stack([np.full(n, m * n + 1), (m - 1) * n + j, (m - 1) * n + j2], 1))
    if M is not None:
        V = xf(V, M)
    return V, Fs


def ball(c, r, n=16, squash=(1, 1, 1)):
    t = np.linspace(-np.pi / 2, np.pi / 2, n // 2 + 1)[1:-1]
    V, Fs = lathe(np.stack([np.cos(t) * r, np.sin(t) * r], 1), n)
    V[-2] = (0, 0, -r); V[-1] = (0, 0, r)
    return V * np.asarray(squash, float) + np.asarray(c, float), Fs


def cyl(a, b, r, n=20, r2=None):
    a = np.asarray(a, float); b = np.asarray(b, float); L = np.linalg.norm(b - a)
    return lathe([(r, 0), (r if r2 is None else r2, L)], n, frame(a, b - a))


def ribbon(pts, nrm, width, thick, closed=False):
    """Flat strap along pts, lying on the surface whose outward normals are nrm; sits `thick` proud of it."""
    pts = np.asarray(pts, float); nrm = np.asarray(nrm, float); m = len(pts)
    T = (np.roll(pts, -1, 0) - np.roll(pts, 1, 0)) if closed else np.gradient(pts, axis=0)
    T /= np.maximum(np.linalg.norm(T, axis=1), 1e-12)[:, None]
    S = np.cross(T, nrm); S /= np.maximum(np.linalg.norm(S, axis=1), 1e-12)[:, None]
    N = np.cross(S, T)
    w = width / 2; e = min(thick, w) * 0.35
    prof = [(-w, 0), (-w, thick - e), (-w + e, thick), (w - e, thick), (w, thick - e), (w, 0)]
    V = np.stack([pts + S * s_ + N * h_ for s_, h_ in prof], 1).reshape(-1, 3)
    Fs = [grid_quads(m, len(prof), closed_u=closed, closed_v=True)]
    if not closed:
        k = len(prof)
        Fs.append(np.array([list(range(k))[::-1]])); Fs.append(np.array([[(m - 1) * k + j for j in range(k)]]))
    return V, Fs


def superbox(size, M=None, e=0.3, n=20):
    """Rounded box (a superellipsoid)."""
    u = np.linspace(-np.pi / 2, np.pi / 2, n // 2 + 1); v = np.linspace(-np.pi, np.pi, n, endpoint=False)
    U, W = np.meshgrid(u, v, indexing="ij")

    def p(x):
        return np.sign(x) * np.abs(x) ** e
    V = np.stack([p(np.cos(U)) * p(np.cos(W)), p(np.cos(U)) * p(np.sin(W)), p(np.sin(U))], -1).reshape(-1, 3)
    V = V * (np.asarray(size, float) / 2)
    Fs = [grid_quads(len(u), n, closed_v=True)]
    return (V if M is None else xf(V, M)), Fs


def helix(a, b, radius, turns, wire, n=8, per=14):
    a = np.asarray(a, float); b = np.asarray(b, float); M = frame(a, b - a); L = np.linalg.norm(b - a)
    t = np.linspace(0, 1, int(turns * per) + 1)
    pts = np.stack([radius * np.cos(2 * np.pi * turns * t), radius * np.sin(2 * np.pi * turns * t), L * t], 1)
    return tube(xf(pts, M), wire, n)


def join(*parts):
    """Several (V, faces) into one."""
    Vs = []; Fs = []; n = 0
    for V, F_ in parts:
        V = np.asarray(V, float)
        for f in (F_ if isinstance(F_, (list, tuple)) else [F_]):
            f = np.asarray(f)
            if len(f):
                Fs.append(f + n)
        Vs.append(V); n += len(V)
    return np.concatenate(Vs), Fs


def gear(r, teeth=12, thick=0.008, M=None, depth=None, hole=None, spokes=4, hub=None):
    """Cog wheel in the XY plane: toothed rim down to radius `hole`, then (with spokes) a hub and spokes."""
    depth = r * 0.16 if depth is None else depth
    r_in = r - depth * 2.2 if hole is None else hole
    fr = np.array([0.0, 0.2, 0.5, 0.7]); rad = np.array([r - depth, r, r, r - depth])
    a = (np.arange(teeth)[:, None] + fr[None, :]).ravel() * 2 * np.pi / teeth
    ro = np.tile(rad, teeth); nu = len(a)
    prof = [(ro, thick / 2), (np.full(nu, r_in), thick / 2), (np.full(nu, r_in), -thick / 2), (ro, -thick / 2)]
    G = np.stack([np.stack([rr * np.cos(a), rr * np.sin(a), np.full(nu, z)], -1) for rr, z in prof], 1)
    parts = [(G.reshape(-1, 3), [grid_quads(nu, 4, closed_u=True, closed_v=True)])]
    if spokes:
        hr = r * 0.28 if hub is None else hub
        parts.append(lathe([(hr * 0.4, -thick * 0.8), (hr, -thick * 0.8), (hr, thick * 0.8), (hr * 0.4, thick * 0.8)], 16))
        box = superbox((r_in - hr * 0.7 + 0.004, r * 0.16, thick * 0.7), e=0.2, n=8)
        for k in range(spokes):
            parts.append((xf(box[0], rotz(360.0 * k / spokes) @ move(((r_in + hr * 0.7) / 2, 0, 0))), box[1]))
    V, Fs = join(*parts)
    return (V if M is None else xf(V, M)), Fs


def hoop(c, axis, R, r, n=36, m=8, squash=1.0):
    """A ring (torus) round `axis` at c."""
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pts = xf(np.stack([R * np.cos(a), R * np.sin(a), 0 * a], -1), frame(c, axis))
    return tube(np.concatenate([pts, pts[:1]]), r, m, caps=False, squash=squash)


def hull_xy(P):
    """Convex hull (counter-clockwise from above) of points' x, y."""
    pts = sorted(set(map(tuple, np.round(np.asarray(P)[:, :2], 5))))

    def half(seq):
        h = []
        for p in seq:
            while len(h) >= 2 and (h[-1][0] - h[-2][0]) * (p[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0]) <= 0:
                h.pop()
            h.append(p)
        return h
    lo = half(pts); up = half(pts[::-1])
    return np.array(lo[:-1] + up[:-1])


def resample(loop, n, closed=True):
    P = np.asarray(loop, float)
    Q = np.concatenate([P, P[:1]]) if closed else P
    d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))])
    s = np.linspace(0, d[-1], n, endpoint=not closed)
    return np.stack([np.interp(s, d, Q[:, c]) for c in range(Q.shape[1])], 1)


# ---------------------------------------------------------------- objects
GRIME_DIST = 0.03  # occlusion reach of material grime at SCALE 1 (metres)
SCALE = 1.0       # a build may model a body at a reference size and set this to grow or shrink every Part and bone
DROP = 0.0        # a build may model the upper body at one height and set this to lower every Part (not drop=False ones)


def game_proxy(ob, proxy):
    """Mark `proxy` as the surface the game export reduces instead of `ob` (fur: a smooth envelope; the hero surface's
    detail is baked onto it). Hidden from renders; tools/build/export_game.py picks it up by the custom property."""
    proxy["game_proxy_for"] = ob.name
    proxy.hide_render = True; proxy.hide_set(True)
    return proxy


class Part:
    """One mesh object made of chunks; each chunk has a material and a bone (or per-vertex weights)."""

    def __init__(self, name, drop=True):
        self.drop = drop                                   # lowered by DROP when made (see DROP)
        self.name = name; self.V = []; self.F = []; self.mi = []; self.mats = []; self.W = []; self.attrs = {}; self.n = 0

    def add(self, VF, mat, bone=None, weights=None, attrs=None, M=None):
        V, Fs = VF
        V = np.asarray(V, float)
        if M is not None:
            V = xf(V, M)
        if not isinstance(Fs, (list, tuple)):
            Fs = [Fs]
        if mat not in self.mats:
            self.mats.append(mat)
        for f in Fs:
            f = np.asarray(f)
            if len(f):
                self.F.append(f + self.n); self.mi.append(np.full(len(f), self.mats.index(mat), np.int32))
        for k, w in (weights or {}).items():                      # per-vertex arrays must match the geometry: a short one
            if w is not None and np.ndim(w) and len(w) != len(V):  # leaves vertices unweighted and tears them off in motion
                raise ValueError(f"{self.name}: weights[{k}] has {len(w)} values for {len(V)} vertices")
        self.W.append((self.n, len(V), bone, weights))
        for k, v in (attrs or {}).items():
            v = np.asarray(v, float)
            if v.ndim and len(v) != len(V):
                raise ValueError(f"{self.name}: attrs[{k}] has {len(v)} values for {len(V)} vertices")
            self.attrs.setdefault(k, []).append((self.n, v))
        self.V.append(V); self.n += len(V)
        return self

    def object(self, arm=None, sharp=None):
        V = np.concatenate(self.V)
        if self.drop and DROP:
            V = V - np.array([0.0, 0.0, DROP])
        if SCALE != 1.0:
            V = V * SCALE
        me = bpy.data.meshes.new(self.name)
        me.vertices.add(len(V)); me.vertices.foreach_set("co", V.astype(F).ravel())
        counts = np.concatenate([np.full(len(f), f.shape[1], np.int32) for f in self.F])
        idx = np.concatenate([f.ravel() for f in self.F]).astype(np.int32)
        me.loops.add(len(idx)); me.loops.foreach_set("vertex_index", idx)
        me.polygons.add(len(counts))
        me.polygons.foreach_set("loop_start", (np.cumsum(counts) - counts).astype(np.int32))
        me.polygons.foreach_set("material_index", np.concatenate(self.mi))
        me.update(calc_edges=True); me.validate()
        for m in self.mats:
            me.materials.append(m if not isinstance(m, str) else bpy.data.materials[m])
        # recalc fixes hand-built parts, but its heuristic can turn a big surface-nets mesh (already outward from the SDF)
        # inside-out: keep the recalculated winding only if it does not lower the signed volume
        v0 = _signed_volume(me)
        bm = bmesh.new(); bm.from_mesh(me); bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
        me2 = bpy.data.meshes.new(self.name + "_rc"); bm.to_mesh(me2)
        if _signed_volume(me2) >= v0 - 1e-9:
            bm.to_mesh(me)
        bpy.data.meshes.remove(me2); bm.free()
        me.shade_smooth()
        if sharp:
            me.set_sharp_from_angle(angle=math.radians(sharp))
        a = me.attributes.new("rest", "FLOAT_VECTOR", "POINT"); a.data.foreach_set("vector", V.astype(F).ravel())
        for k, chunks in self.attrs.items():
            arr = np.zeros(len(V), F)
            for start, v in chunks:
                arr[start:start + len(v)] = v
            me.attributes.new(k, "FLOAT", "POINT").data.foreach_set("value", arr)
        ob = bpy.data.objects.new(self.name, me); bpy.context.scene.collection.objects.link(ob)
        if arm is not None:
            groups = {}
            for start, n, bone, weights in self.W:
                if weights is None:
                    weights = {bone: None}
                for b, w in weights.items():
                    g = groups.get(b) or groups.setdefault(b, ob.vertex_groups.new(name=b))
                    if w is None:
                        g.add(list(range(start, start + n)), 1.0, "REPLACE")
                    else:
                        nz = np.nonzero(w > 0)[0]
                        for i in nz:
                            g.add([int(start + i)], float(w[i]), "REPLACE")
            ob.parent = arm
            md = ob.modifiers.new("Armature", "ARMATURE"); md.object = arm
        return ob


def _signed_volume(me):
    """Signed volume (divergence theorem): positive when the faces wind outward."""
    n = len(me.polygons)
    if not n:
        return 0.0
    c = np.empty(n * 3, np.float64); me.polygons.foreach_get("center", c)
    nr = np.empty(n * 3, np.float64); me.polygons.foreach_get("normal", nr)
    a = np.empty(n, np.float64); me.polygons.foreach_get("area", a)
    return float((np.einsum("ij,ij->i", c.reshape(-1, 3), nr.reshape(-1, 3)) * a).sum() / 3.0)


def armature(name, bones):
    """bones: list of (name, parent, head, tail, z_axis or None, deform). Returns the armature object."""
    ad = bpy.data.armatures.new(name); arm = bpy.data.objects.new(name, ad)
    bpy.context.scene.collection.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    for nm, parent, head, tail, zax, deform in bones:
        eb = ad.edit_bones.new(nm); eb.head = Vector(head) * SCALE; eb.tail = Vector(tail) * SCALE
        if zax is not None:
            eb.align_roll(Vector(zax))
        if parent:
            eb.parent = ad.edit_bones[parent]
        eb.use_deform = deform
    bpy.ops.object.mode_set(mode="OBJECT")
    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"
    return arm


# ---------------------------------------------------------------- materials
def _new(name):
    m = bpy.data.materials.new(name); m.use_nodes = True
    nt = m.node_tree
    return m, nt, next(n for n in nt.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")


def _o(node, *names):
    for n in names:
        if n in node.outputs:
            return node.outputs[n]
    return node.outputs[0]


def _set(b, **kw):
    names = {"color": "Base Color", "rough": "Roughness", "metal": "Metallic", "ior": "IOR", "trans": "Transmission Weight",
             "emit": "Emission Color", "strength": "Emission Strength", "coat": "Coat Weight", "sss": "Subsurface Weight",
             "film": "Thin Film Thickness", "sheen": "Sheen Weight", "alpha": "Alpha", "spec": "Specular IOR Level"}
    for k, v in kw.items():
        b.inputs[names[k]].default_value = (*v, 1.0) if isinstance(v, (tuple, list)) and len(v) == 3 else v


class Nodes:
    """Tiny helper to wire shader nodes."""

    def __init__(self, nt):
        self.nt = nt

    def node(self, kind, **props):
        n = self.nt.nodes.new(kind)
        for k, v in props.items():
            setattr(n, k, v)
        return n

    def link(self, a, b):
        self.nt.links.new(a, b)

    def rest(self):
        n = self.node("ShaderNodeAttribute", attribute_name="rest")
        return _o(n, "Vector")

    def attr(self, name):
        n = self.node("ShaderNodeAttribute", attribute_name=name)
        return _o(n, "Factor", "Fac")

    def noise(self, vec, scale, detail=3.0, rough=0.55):
        n = self.node("ShaderNodeTexNoise")
        n.inputs["Scale"].default_value = scale; n.inputs["Detail"].default_value = detail; n.inputs["Roughness"].default_value = rough
        self.link(vec, n.inputs["Vector"])
        return _o(n, "Factor", "Fac")

    def voronoi(self, vec, scale, feature="F1"):
        n = self.node("ShaderNodeTexVoronoi", feature=feature)
        n.inputs["Scale"].default_value = scale
        self.link(vec, n.inputs["Vector"])
        return n

    def ramp(self, fac, stops):
        n = self.node("ShaderNodeValToRGB")
        el = n.color_ramp.elements
        while len(el) < len(stops):
            el.new(0.5)
        for e, (pos, col) in zip(el, stops):
            e.position = pos; e.color = (*col, 1.0) if len(col) == 3 else col
        self.link(fac, n.inputs[0])
        return n.outputs[0]

    def mix(self, fac, a, b, mode="MIX"):
        n = self.node("ShaderNodeMix", data_type="RGBA", blend_type=mode)
        ins = [s for s in n.inputs if s.enabled]
        for s, v in zip(ins, (fac, a, b)):
            if hasattr(v, "is_linked") or hasattr(v, "links"):
                self.link(v, s)
            elif isinstance(v, (tuple, list)):
                s.default_value = (*v, 1.0) if len(v) == 3 else v
            else:
                s.default_value = v
        return next(s for s in n.outputs if s.enabled)

    def math(self, op, a, b=None, clamp=False):
        n = self.node("ShaderNodeMath", operation=op, use_clamp=clamp)
        for s, v in zip(n.inputs, (a, b)):
            if v is None:
                continue
            if hasattr(v, "links"):
                self.link(v, s)
            else:
                s.default_value = v
        return n.outputs[0]

    def ao(self, distance, samples=8):
        n = self.node("ShaderNodeAmbientOcclusion", samples=samples)
        n.inputs["Distance"].default_value = distance
        return _o(n, "AO")

    def grime(self, col, amount=0.5, dirt=(0.022, 0.016, 0.01), distance=None):
        """Dirt settled in creases: occlusion (Cycles AO, baked into the game texture) broken up by noise."""
        if amount <= 0:
            return col
        dist = GRIME_DIST * SCALE if distance is None else distance
        occ = self.math("SUBTRACT", 1.0, self.ao(dist))
        brk = self.noise(self.rest(), 9.0 / max(SCALE, 0.05), 3.0, 0.6)
        f = self.math("MULTIPLY", self.math("MULTIPLY", occ, self.math("ADD", 0.4, brk)), amount * 1.6, clamp=True)
        return self.mix(f, col, dirt)

    def edges(self, col, amount=0.35, lift=1.6):
        """Worn, lighter edges (Geometry pointiness: convex = above 0.5)."""
        if amount <= 0:
            return col
        geo = self.node("ShaderNodeNewGeometry")
        e = self.ramp(_o(geo, "Pointiness"), [(0.5, (0, 0, 0)), (0.58, (1, 1, 1))])
        lit = self.mix(1.0, col, (lift, lift, lift), "MULTIPLY")
        return self.mix(self.math("MULTIPLY", e, amount), col, lit)

    def bump(self, height, strength=0.3, distance=0.002):
        n = self.node("ShaderNodeBump")
        n.inputs["Strength"].default_value = strength; n.inputs["Distance"].default_value = distance
        self.link(height, n.inputs["Height"])
        return n.outputs[0]


def flat(name, color, rough=0.5, metal=0.0, **kw):
    m, nt, b = _new(name)
    _set(b, color=color, rough=rough, metal=metal, **kw)
    return m


def glow(name, color, strength, base=(0.02, 0.02, 0.02)):
    m, nt, b = _new(name)
    _set(b, color=base, rough=0.3, emit=color, strength=strength)
    return m


def goo(name, dark, bright, strength=4.0):
    """Glowing liquid, marbled: slow clouds with brighter threads through them."""
    m, nt, b = _new(name); N = Nodes(nt)
    P = N.rest()

    def cloud(scale, distortion, detail):
        n = N.node("ShaderNodeTexNoise")
        n.inputs["Scale"].default_value = scale; n.inputs["Detail"].default_value = detail
        n.inputs["Roughness"].default_value = 0.55; n.inputs["Distortion"].default_value = distortion
        N.link(P, n.inputs["Vector"])
        return _o(n, "Factor", "Fac")
    big = N.ramp(cloud(7.0, 2.2, 3.0), [(0.3, (0, 0, 0)), (0.7, (1, 1, 1))])
    thread = N.ramp(cloud(16.0, 3.5, 2.0), [(0.44, (0, 0, 0)), (0.5, (1, 1, 1)), (0.56, (0, 0, 0))])
    f = N.math("MAXIMUM", N.math("MULTIPLY", big, 0.75), thread)
    mid = tuple((a + c) / 2 for a, c in zip(dark, bright))
    N.link(N.ramp(f, [(0.0, dark), (0.45, mid), (1.0, bright)]), b.inputs["Emission Color"])
    N.link(N.math("ADD", N.math("MULTIPLY", f, strength * 0.8), strength * 0.45), b.inputs["Emission Strength"])
    _set(b, color=dark, rough=0.12, coat=1.0)
    return m


def glass(name, color=(0.9, 0.97, 1.0), rough=0.03, ior=1.45):
    m, nt, b = _new(name)
    _set(b, color=color, rough=rough, trans=1.0, ior=ior)
    return m


def metal(name, color, rough=0.3, scratches=0.25, tint=None, film=0.0, grime=0.45):
    """Worn metal: fine noise roughness and bump; `tint` = a second colour in patches (heat bloom on worked metal)."""
    m, nt, b = _new(name); N = Nodes(nt)
    _set(b, metal=1.0, rough=rough)
    P = N.rest()
    big = N.noise(P, 9.0, 4.0, 0.6); fine = N.noise(P, 180.0, 2.0, 0.5)
    col = N.mix(N.math("MULTIPLY", N.ramp(big, [(0.52, (0, 0, 0)), (0.8, (1, 1, 1))]), 0.45), color, tint) if tint else None
    geo = N.node("ShaderNodeNewGeometry")
    edge = N.ramp(_o(geo, "Pointiness"), [(0.46, (0.55, 0.55, 0.55)), (0.52, (1, 1, 1)), (0.6, (1.35, 1.35, 1.35))])
    base = N.mix(1.0, col if col is not None else color, edge, "MULTIPLY")
    N.link(N.grime(base, grime), b.inputs["Base Color"])
    N.link(N.math("ADD", N.math("MULTIPLY", fine, scratches * 0.5), rough - scratches * 0.25), b.inputs["Roughness"])
    N.link(N.bump(fine, 0.12, 0.0006), b.inputs["Normal"])
    if film:
        b.inputs["Thin Film Thickness"].default_value = film
    return m


def leather(name, color, rough=0.55, grime=0.6, wear_edges=0.45):
    m, nt, b = _new(name); N = Nodes(nt)
    P = N.rest()
    grain = N.voronoi(P, 420.0, "DISTANCE_TO_EDGE").outputs["Distance"]
    wear = N.noise(P, 14.0, 4.0, 0.6)
    dark = tuple(c * 0.55 for c in color)
    col = N.mix(N.ramp(wear, [(0.3, (0, 0, 0)), (0.7, (1, 1, 1))]), dark, color)
    scuff = N.ramp(N.noise(P, 60.0, 5.0, 0.7), [(0.62, (0, 0, 0)), (0.7, (1, 1, 1))])       # scuffs and scratches
    col = N.mix(N.math("MULTIPLY", scuff, 0.5), col, tuple(min(1.0, c * 1.7) for c in color))
    col = N.edges(col, wear_edges)
    N.link(N.grime(col, grime), b.inputs["Base Color"])
    _set(b, rough=rough)
    N.link(N.bump(N.ramp(grain, [(0.0, (0, 0, 0)), (0.12, (1, 1, 1))]), 0.25, 0.0008), b.inputs["Normal"])
    return m


def cloth(name, color, trim=None, stars=None, rough=0.85, knit=False, grime=0.55):
    """Woven cloth. With the float attributes cu, cv (metres round and down the cloth): `stars` scatters small
    dots of that colour, and `trim` colours the part where the attribute `trim` is 1."""
    m, nt, b = _new(name); N = Nodes(nt)
    P = N.rest()
    weave = N.math("MULTIPLY", N.noise(P, 900.0, 1.0, 0.5), 1.0)
    fold = N.noise(P, 5.0, 3.0, 0.5)
    col = N.mix(N.ramp(fold, [(0.3, (0, 0, 0)), (0.7, (1, 1, 1))]), tuple(c * 0.72 for c in color), color)
    if knit:                                                                   # ribbed wool
        wv = N.node("ShaderNodeTexWave"); wv.inputs["Scale"].default_value = 26.0; wv.inputs["Distortion"].default_value = 2.5
        wv.inputs["Detail"].default_value = 2.0; wv.inputs["Detail Scale"].default_value = 3.0
        mp = N.node("ShaderNodeMapping"); mp.inputs["Rotation"].default_value = (0.5, 0.3, 0.8); N.link(P, mp.inputs[0]); N.link(mp.outputs[0], wv.inputs["Vector"])
        rib = _o(wv, "Factor", "Fac")
        weave = N.math("ADD", N.math("MULTIPLY", rib, 1.0), N.math("MULTIPLY", N.noise(P, 400.0, 2.0, 0.6), 0.5))
        col = N.mix(N.math("MULTIPLY", rib, 0.35), col, tuple(c * 0.55 for c in color))
    met = None
    if stars:
        uv = N.node("ShaderNodeCombineXYZ")
        N.link(N.attr("cu"), uv.inputs[0]); N.link(N.attr("cv"), uv.inputs[1])
        vo = N.voronoi(uv.outputs[0], 11.0, "F1")
        dot = N.ramp(vo.outputs["Distance"], [(0.1, (1, 1, 1)), (0.13, (0, 0, 0))])
        pick = N.ramp(_o(vo, "Color"), [(0.5, (0, 0, 0)), (0.51, (1, 1, 1))])       # red channel of the cell colour: under half the cells
        sm = N.math("MULTIPLY", dot, pick)
        col = N.mix(sm, col, stars); met = sm
    if trim:
        t = N.attr("trim")
        col = N.mix(t, col, trim); met = N.math("MAXIMUM", met, t) if met is not None else t
    stain = N.ramp(N.noise(P, 6.0, 4.0, 0.65), [(0.55, (0, 0, 0)), (0.75, (1, 1, 1))])      # blotchy wear and stains
    col = N.mix(N.math("MULTIPLY", stain, 0.35), col, tuple(c * 0.6 for c in color))
    N.link(N.grime(col, grime), b.inputs["Base Color"])
    if met is not None:
        N.link(met, b.inputs["Metallic"])
        N.link(N.math("SUBTRACT", rough, N.math("MULTIPLY", met, rough - 0.35)), b.inputs["Roughness"])
    else:
        _set(b, rough=rough)
    b.inputs["Sheen Weight"].default_value = 0.15
    N.link(N.bump(weave, 0.6 if knit else 0.3, 0.003 if knit else 0.0005), b.inputs["Normal"])
    return m


def tartan(name, base, band, line, period=0.06):
    """Plaid from the float attributes `u` and `v` (metres across and along the cloth): broad bands of `band` over
    `base`, darker where two cross, and a thin `line` through each."""
    m, nt, b = _new(name); N = Nodes(nt)

    def fr(attr):
        return N.math("FRACT", N.math("DIVIDE", N.attr(attr), period))
    fu, fv = fr("u"), fr("v")

    def bandf(f):
        return N.ramp(f, [(0.0, (0, 0, 0)), (0.5, (0, 0, 0)), (0.52, (1, 1, 1)), (0.97, (1, 1, 1)), (0.99, (0, 0, 0))])

    def linef(f):
        return N.ramp(f, [(0.2, (0, 0, 0)), (0.22, (1, 1, 1)), (0.28, (1, 1, 1)), (0.3, (0, 0, 0))])
    col = N.mix(N.math("MULTIPLY", N.math("ADD", bandf(fu), bandf(fv)), 0.5), base, band)
    col = N.mix(N.math("MAXIMUM", linef(fu), linef(fv)), col, line)
    N.link(col, b.inputs["Base Color"])
    _set(b, rough=0.85)
    b.inputs["Sheen Weight"].default_value = 0.2
    N.link(N.bump(N.noise(N.rest(), 900.0, 1.0, 0.5), 0.3, 0.0005), b.inputs["Normal"])
    return m


def scales(name, color, edge, size=85.0, metal=0.6, rough=0.32):
    """Dragon scale: small domed cells, each a slightly different shade, dark in the seams."""
    m, nt, b = _new(name); N = Nodes(nt)
    mp = N.node("ShaderNodeMapping"); mp.inputs["Scale"].default_value = (1.0, 1.0, 0.62); N.link(N.rest(), mp.inputs[0])
    vo = N.voronoi(mp.outputs[0], size, "DISTANCE_TO_EDGE"); cell = N.voronoi(mp.outputs[0], size, "F1")
    dist = vo.outputs["Distance"]
    shade = N.ramp(_o(cell, "Color"), [(0.2, (0, 0, 0)), (0.9, (1, 1, 1))])
    col = N.mix(shade, tuple(c * 0.75 for c in color), tuple(min(1.0, c * 1.2) for c in color))
    col = N.mix(N.ramp(dist, [(0.0, (0, 0, 0)), (0.1, (1, 1, 1))]), edge, col)
    N.link(col, b.inputs["Base Color"])
    _set(b, metal=metal, rough=rough)
    N.link(N.bump(N.ramp(dist, [(0.0, (0, 0, 0)), (0.35, (1, 1, 1))]), 0.6, 0.0015), b.inputs["Normal"])
    return m


def wood(name, color):
    m, nt, b = _new(name); N = Nodes(nt)
    P = N.rest()
    mp = N.node("ShaderNodeMapping"); mp.inputs["Scale"].default_value = (30, 30, 2.5); N.link(P, mp.inputs[0])
    g = N.noise(mp.outputs[0], 3.0, 5.0, 0.65)
    N.link(N.mix(N.ramp(g, [(0.3, (0, 0, 0)), (0.7, (1, 1, 1))]), tuple(c * 0.45 for c in color), color), b.inputs["Base Color"])
    _set(b, rough=0.5)
    N.link(N.bump(g, 0.35, 0.001), b.inputs["Normal"])
    return m


def save(path):
    for b in (bpy.data.meshes, bpy.data.materials):
        for d in list(b):
            if d.users == 0:
                b.remove(d)
    bpy.ops.wm.save_as_mainfile(filepath=path, compress=True)


def finish(path):
    """Save a built creature (unused data dropped, compressed)."""
    import os
    os.makedirs(os.path.dirname(path), exist_ok=True)
    save(path); print("SAVED", path, flush=True)


def hair(name, color, rough=0.45, sheen=0.25):
    """Hair, fur or beard: fine streaks along the strands (down), a soft sheen."""
    m, nt, b = _new(name); N = Nodes(nt)
    P = N.rest()
    mp = N.node("ShaderNodeMapping"); mp.inputs["Scale"].default_value = (260, 260, 14); N.link(P, mp.inputs[0])
    st = N.noise(mp.outputs[0], 3.0, 4.0, 0.6)
    N.link(N.mix(N.ramp(st, [(0.3, (0, 0, 0)), (0.75, (1, 1, 1))]), tuple(c * 0.4 for c in color), tuple(min(1.0, c * 1.5) for c in color)), b.inputs["Base Color"])
    _set(b, rough=rough)
    b.inputs["Sheen Weight"].default_value = sheen
    N.link(N.bump(st, 0.7, 0.002), b.inputs["Normal"])
    return m


def skin(name, color, mark=None, lip=None, scale=1.0, grime=0.25, wrinkles=0.5, blotch=0.35):
    """Skin with slight mottling. Vertex attributes: `mark` (0..1) lets dark markings show, `lip` (0..1) is lip colour."""
    m, nt, b = _new(name); N = Nodes(nt)
    P = N.rest()
    mott = N.noise(P, 26.0 / scale, 4.0, 0.6)
    col = N.mix(N.ramp(mott, [(0.3, (0, 0, 0)), (0.75, (1, 1, 1))]), tuple(c * 0.82 for c in color), tuple(min(1.0, c * 1.1) for c in color))
    if mark:
        n = N.node("ShaderNodeTexNoise")
        n.inputs["Scale"].default_value = 3.4 / scale; n.inputs["Detail"].default_value = 1.5; n.inputs["Distortion"].default_value = 2.2
        N.link(P, n.inputs["Vector"])
        band = N.ramp(_o(n, "Factor", "Fac"), [(0.5, (0, 0, 0)), (0.51, (1, 1, 1)), (0.535, (1, 1, 1)), (0.545, (0, 0, 0))])
        col = N.mix(N.math("MULTIPLY", band, N.attr("mark")), col, mark)
    if lip:
        col = N.mix(N.attr("lip"), col, lip)
    if blotch:                                                                  # warmer and cooler patches
        bl = N.ramp(N.noise(P, 4.0 / scale, 3.0, 0.6), [(0.35, (0, 0, 0)), (0.65, (1, 1, 1))])
        col = N.mix(N.math("MULTIPLY", bl, blotch), col, tuple(min(1.0, c * 1.35 + 0.01) for c in color))
    col = N.grime(col, grime, dirt=tuple(c * 0.3 for c in color))
    N.link(col, b.inputs["Base Color"])
    _set(b, rough=0.5)
    b.inputs["Subsurface Weight"].default_value = 0.08
    h = N.noise(P, 300.0 / scale, 2.0, 0.5)
    if wrinkles:                                                                # creases: stretched ridged noise
        mp = N.node("ShaderNodeMapping"); mp.inputs["Scale"].default_value = (1.0, 1.0, 4.0); N.link(P, mp.inputs[0])
        wr = N.ramp(N.noise(mp.outputs[0], 40.0 / scale, 4.0, 0.6), [(0.45, (0, 0, 0)), (0.5, (1, 1, 1)), (0.55, (0, 0, 0))])
        h = N.math("ADD", h, N.math("MULTIPLY", wr, wrinkles))
    N.link(N.bump(h, 0.18, 0.0008), b.inputs["Normal"])
    return m


def eye(name, iris, pupil=(0.01, 0.01, 0.01), white=(0.85, 0.83, 0.8), size=1.0):
    """Eyeball; the attribute `eye` is the angle (radians) from the eye's own forward axis. `size` scales the iris."""
    m, nt, b = _new(name); N = Nodes(nt)
    col = N.ramp(N.attr("eye"), [(p_ * size, c_) for p_, c_ in ((0.0, pupil), (0.19, pupil), (0.22, tuple(c * 0.45 for c in iris)), (0.42, iris), (0.5, tuple(c * 0.25 for c in iris)), (0.54, white))])
    N.link(col, b.inputs["Base Color"])
    _set(b, rough=0.06, coat=1.0)
    return m


# ---------------------------------------------------------------- fur (clumped, as real geometry)
def _hash3(C, seed):
    """Per-cell pseudo-random offsets in [0, 1)^3 for integer cell coordinates C (N, 3)."""
    C = C.astype(np.int64)
    h = (C[:, 0] * 73856093) ^ (C[:, 1] * 19349663) ^ (C[:, 2] * 83492791) ^ (seed * 2654435761)
    out = []
    for k in range(3):
        x = (h * (2 * k + 1) * 0x9E3779B1 + k * 0x7F4A7C15) & 0xFFFFFFFF
        x = ((x ^ (x >> 15)) * 0x2C1B3C6D) & 0xFFFFFFFF
        x = ((x ^ (x >> 12)) * 0x297A2D39) & 0xFFFFFFFF
        out.append(((x ^ (x >> 15)) & 0xFFFFFF) / float(0x1000000))
    return np.stack(out, 1).astype(F)


def worley(Q, seed=0):
    """Cellular noise on unit cells: (F1, F2, offset from the nearest feature point) for points Q (N, 3)."""
    B = np.floor(Q)
    f1 = np.full(len(Q), 9.0, F); f2 = np.full(len(Q), 9.0, F); v1 = np.zeros_like(Q)
    for o in [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)]:
        C = B + np.array(o, F)
        fp = C + 0.15 + 0.7 * _hash3(C, seed)
        dv = Q - fp; dd = np.sqrt((dv * dv).sum(1))
        n1 = dd < f1
        f2 = np.where(n1, f1, np.minimum(f2, dd)); v1 = np.where(n1[:, None], dv, v1); f1 = np.where(n1, dd, f1)
    return f1, f2, v1


def locks(Q, Nq, Fq, seed=0, length=1.8, width=0.55, slab=0.55, per_cell=2, strands=4.0, round_tip=0.0):
    """Overlapping tapered locks of hair lying on a surface, in cell space Q (N, 3) with the surface normal Nq and the
    flow direction Fq (unit, tangent) per point: each jittered feature point near the surface (within `slab` cells
    along the normal) lays one lock along the flow; the height is the highest lock at each point (they overlap like
    shingles): buried at the root, rising toward the tip, tapering to a point, with a few strand ridges."""
    Cq = np.cross(Nq, Fq)                                                # across the flow, in the surface
    B = np.floor(Q)
    best = np.zeros(len(Q), F)
    for o in [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)]:
        C = B + np.array(o, F)
        for m in range(per_cell):
            r = _hash3(C, seed + 101 * m)
            dv = Q - (C + 0.05 + 0.9 * r)
            dn = np.abs((dv * Nq).sum(1))
            s = (dv * Fq).sum(1) / length + 0.12                         # -0.5 root .. +0.5 tip
            across = np.abs((dv * Cq).sum(1))
            taper = 1.0 - 0.94 * sstep(-0.1, 0.55, s)
            if round_tip:                                                # feathers: full width to a rounded end
                taper = (1 - round_tip) * taper + round_tip * np.sqrt(np.clip(1.0 - (np.maximum(s - 0.05, 0) / 0.45) ** 2, 0, 1))
            w = width * (0.7 + 0.6 * r[:, 1]) * sstep(-0.62, -0.32, s) * taper
            prof = np.clip(1.0 - across / np.maximum(w, 1e-4), 0.0, 1.0)
            h = np.sqrt(prof) * (0.3 + 0.7 * sstep(-0.6, 0.38, s)) * sstep(slab, slab * 0.5, dn)
            h = h * (0.88 + 0.12 * np.cos((dv * Cq).sum(1) * strands * np.pi / width + r[:, 2] * 6.0))
            best = np.maximum(best, h.astype(F))
    return best


def _frame_rows(f):
    f = unit(f); a = unit(np.cross(f, (0.0, 0.0, 1.0) if abs(f[2]) < 0.9 else (1.0, 0.0, 0.0))); b = np.cross(f, a)
    return np.stack([f, a, b]).astype(F)


class Fur(Shape):
    """A Shape's surface grown into clumped, shingled fur: elongated cells along the flow direction, grooves between
    them, each clump rising toward its tip. Meshes and weighs like the Shape it wraps.
      depth: fur thickness (m), cell: clump width (m), stretch: clump length / width,
      flows: [(direction, weight(P) -> 0..1 or None)]: blended clump patterns (first one is the default),
      length(P) -> multiplier of depth (0 = bare skin), or None.
    The value is divided by `soft` so a band or ray march never steps past the steep clump sides."""

    def __init__(self, base, depth=0.02, cell=0.03, stretch=2.4, flows=(((0, 1, -0.3), None),), length=None, seed=3, soft=2.5,
                 envelope=False, feathers=None, feather_cell=None):
        """envelope=True: no clumps, the surface at the fur's mean height (the smooth game mesh the clumps bake onto).
        feathers(P) -> 0..1: where the locks become broad, round-tipped feathers of width feather_cell."""
        self.envelope = envelope; self.feathers = feathers; self.feather_cell = feather_cell or cell * 1.6
        self.base = base; self.ops = base.ops; self.depth = depth; self.cell = cell; self.stretch = stretch
        self.flows = [(_frame_rows(f), w) for f, w in flows]; self.length = length; self.seed = seed; self.soft = soft

    def clump(self, P):
        """0..1 fur height at points P: overlapping tapered locks along the local flow, laid on the surface."""
        P = A(P); tot = np.zeros(len(P), F); wsum = np.zeros(len(P), F)
        Nq = grad(self.base, P, 0.25 * self.cell)
        for i, (R, wf) in enumerate(self.flows):
            w = np.ones(len(P), F) if wf is None else np.asarray(wf(P), F)
            if i and not (w > 1e-3).any():
                continue
            f = R[0][None, :] - (Nq @ R[0])[:, None] * Nq                # the flow, laid flat on the surface
            ok = np.linalg.norm(f, axis=1) > 0.2
            f = np.where(ok[:, None], f, R[1][None, :] - (Nq @ R[1])[:, None] * Nq)
            f = f / np.maximum(np.linalg.norm(f, axis=1), 1e-6)[:, None]
            Q = P / F(self.cell)
            h = locks(Q, Nq, f.astype(F), self.seed + 17 * i, length=1.8 * self.stretch / 2.4)
            if self.feathers is not None:                                 # feathers where feathers(P) -> 1
                fw = np.asarray(self.feathers(P), F)
                if (fw > 1e-3).any():
                    m = fw > 1e-3
                    hf = np.zeros(len(P), F)
                    hf[m] = locks(Q[m] * F(self.cell / self.feather_cell), Nq[m], f[m].astype(F), self.seed + 5 + 17 * i,
                                  length=1.15, width=0.85, strands=7.0, round_tip=0.9, per_cell=2)
                    h = h * (1 - fw) + hf * fw
            tot += w * h; wsum += w
        return np.clip(tot / np.maximum(wsum, 1e-6), 0.0, 1.0)

    def __call__(self, P):
        P = A(P)
        d = self.base(P)
        near = np.abs(d) < self.depth * 3.5
        out = d.copy()
        if near.any():
            Pn = P[near]
            L = np.ones(len(Pn), F) if self.length is None else np.asarray(self.length(Pn), F)
            out[near] = d[near] - self.depth * L * (0.58 if self.envelope else (0.2 + 0.8 * self.clump(Pn)))
        return out / F(self.soft)


def fur_mat(name, base, dark, pale, bare=(0.02, 0.018, 0.017), accent=None, rough=0.72, scale=1.0, spec=None):
    """Fur coloured from vertex attributes: `tone` 0 pale .. 0.5 base .. 1 dark, `accent` 0..1 toward `accent`,
    `groove` 0..1 (deep between clumps: darker), `bare` 0..1 (nose, pads, lips, eye rims: `bare` colour, glossier).
    Fine strands along the fur in the bump and a streaked colour, so a baked texture keeps them."""
    m, nt, b = _new(name); N = Nodes(nt)
    P = N.rest()
    col = N.ramp(N.attr("tone"), [(0.0, pale), (0.5, base), (1.0, dark)])
    if accent:
        col = N.mix(N.attr("accent"), col, accent)
    mp = N.node("ShaderNodeMapping"); mp.inputs["Scale"].default_value = (520 / scale, 520 / scale, 520 / scale); N.link(P, mp.inputs[0])
    strand = N.noise(mp.outputs[0], 1.0, 3.0, 0.6)
    col = N.mix(N.math("MULTIPLY", N.ramp(strand, [(0.3, (0, 0, 0)), (0.75, (1, 1, 1))]), 0.45), col,
                N.mix(1.0, col, (1.45, 1.45, 1.45), "MULTIPLY"))
    col = N.mix(N.math("MULTIPLY", N.attr("groove"), 0.75), col, N.mix(1.0, col, (0.32, 0.3, 0.28), "MULTIPLY"))
    col = N.mix(N.attr("bare"), col, bare)
    N.link(col, b.inputs["Base Color"])
    N.link(N.math("SUBTRACT", rough, N.math("MULTIPLY", N.attr("bare"), rough - 0.3)), b.inputs["Roughness"])
    b.inputs["Sheen Weight"].default_value = 0.06
    if spec is not None:                                       # dull the specular on dark hairy hides that read grey under the key
        b.inputs["Specular IOR Level"].default_value = spec
    N.link(N.bump(N.math("ADD", strand, N.math("MULTIPLY", N.attr("groove"), -0.6)), 0.45, 0.0015 * scale), b.inputs["Normal"])
    return m
