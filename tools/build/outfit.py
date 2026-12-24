"""Clothes, armour, hair and small body extras for humanoid.Body: the garments a table of people (tools/build/people.py)
picks from. Every function takes the Body, the armature and materials, makes one Part and returns it.

Units are the Body's reference metres (Z up, facing -Y, left +X, A-pose); `B.T` is the hip-joint height, `B.J` the left
shoulder joint, `B.KNEE`/`B.ANK` the left knee/ankle, `B.HC` the head centre, `B.hp(x, y, z)` a point on the head.
Shell garments are the body grown outward over chosen bones (B.wear) and clipped; skirts, cloaks and tabards are grids
traced around the body; straps are ribbons traced on an offset surface.
"""
import math
import numpy as np
import kit as K
from kit import Part, Offset, Shape, Union, sphere, ellipsoid, cone, chain, sstep, unit, A
from humanoid import MIR

part = lambda b: (b or "").split(".")[0]


def zclip(lo=None, hi=None):
    out = []
    if lo is not None:
        out.append(lambda P, lo=lo: lo - P[:, 2])
    if hi is not None:
        out.append(lambda P, hi=hi: P[:, 2] - hi)
    return out


def ring(field, c, n=64, far=0.4):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    D = np.stack([np.cos(a), np.sin(a), np.zeros(n)], 1)
    P = K.trace(field, np.tile(c, (n, 1)), D, far=far)
    return P, K.grad(field, P)


def _h(B):
    return 0.006 if B.fast else 0.0032


def _folds(V, Q, amt=0.004, freq=60, B=None):
    """Cloth folds pushed along the normals. Give B on a shell over the legs: the slot between them stays open."""
    V1 = V + K.vertex_normals(V, Q) * (amt * K.lumps(V * np.array([1, 1, 0.35]), freq, 2, 6))[:, None]
    return _reslot(B, V1, V) if B is not None else V1


def _reslot(B, V, V0):
    """Reopen the slot between the legs (Body.leg_clip) after smoothing or folds moved a shell: every point below the
    slot top is held at least the slot's half-width out on the side it started on (V0). The 60-pass smoothing in
    _loosen, its push back out along the normals (the slot walls face the midline) and the folds closed the slot of
    loose trousers: the walls crossed x=0 and the export bridged them with verts split between thigh.L and thigh.R, so
    the crotch tore 15-20x in a run or a sword swing (efreeti pantaloons, fire giant mail trousers)."""
    if B.leg_clip() is None:
        return V
    g, zc = B.leg_gap, B.T - 0.1
    side = np.sign(V0[:, 0])
    m = (V[:, 2] < zc) & (side != 0) & (side * V[:, 0] < g)
    if not m.any():
        return V
    V = V.copy(); V[m, 0] = side[m] * g
    return V


def _sleeve_clips(B, upto):
    """Keep the arms out to `upto` along them (0 = none, B.UP = to the elbow, B.W = to the wrist)."""
    out = []
    for sg in (1, -1):
        axf = B.arm_x(sg)
        Jm = A(B.J * (MIR if sg < 0 else 1.0)); ax = A(B.arm_R(sg) @ np.array([1.0, 0, 0]))
        # only near the arm itself: in the A-pose the arm axis runs out and down, so points on the side of the waist
        # also lie "along the arm" and a sleeveless top lost its flanks below the armpit
        near = lambda P, Jm=Jm, ax=ax: np.linalg.norm((P - Jm) - np.outer((P - Jm) @ ax, ax), axis=1) < 0.12 * B.bulk
        out.append(lambda P, axf=axf, near=near: np.where(near(P), axf(P) - upto, -1.0).astype(P.dtype))
    return out


def _loosen(B, V, Q, its=None):
    """Fabric bridges the muscle grooves: smooth a garment shell hard, then push it all back out by one amount (the 95th
    percentile of what smoothing shrank), so bumps stay covered and the cloth no longer shows abs, pecs or kneecaps."""
    V0 = V
    e = np.sort(np.concatenate([Q[:, [0, 1]], Q[:, [1, 2]], Q[:, [2, 3]], Q[:, [3, 0]]]), axis=1)
    uq, cnt = np.unique(e, axis=0, return_counts=True)
    pin = np.zeros(len(V), bool); pin[uq[cnt == 1].ravel()] = True   # open edges (hem, cuffs, collar) stay put, or smoothing
    for _ in range(its or (30 if B.fast else 90)):                      # pulls them up and the hem retracts
        Vn = K.relax(V, Q, 0.6); Vn[pin] = V[pin]; V = Vn
    Nn = K.vertex_normals(V, Q)
    sink = np.einsum("ij,ij->i", V0 - V, Nn)
    return _reslot(B, V + Nn * (min(0.02, float(np.percentile(np.maximum(sink, 0.0), 95))) + 0.002), V0)


# ------------------------------------------------------------------ shells
def shirt(B, arm, mat, name, sleeves="long", hem=None, off=0.012, folds=0.0035, neck=0.03, loose=True, back_v=None):
    """A shirt, tunic, jerkin or gambeson: torso and arms to `sleeves` (none|short|elbow|long), down to `hem` (z).
    back_v: a V-shaped opening down the back from the collar to that height (a mane shows through: gnolls)."""
    T = B.T
    hem = T + 0.02 if hem is None else hem
    upto = {"none": 0.07, "short": B.UP * 0.45, "elbow": B.UP + 0.03, "long": B.W - 0.015}[sleeves]
    bones = {"spine", "chest", "shoulder", "upper_arm", "forearm", "neck"} | ({"hips", "thigh"} if hem < T + 0.1 else set())
    keep = lambda b: part(b) in bones
    clips = zclip(hem, B.neck_z() - 0.025 + neck) + _sleeve_clips(B, upto)
    if back_v is not None:
        clips.append(lambda P, z0=back_v: np.minimum.reduce([0.012 + 0.3 * (P[:, 2] - z0) - np.abs(P[:, 0]), P[:, 1] - 0.03, P[:, 2] - z0]))
    V, Q, w = B.wear(off, keep, clips, h=_h(B), hang=(B.J[2] - 0.06) if loose else None)
    if loose:
        V = _loosen(B, V, Q)
    if folds:
        V = _folds(V, Q, folds, B=B)
    return Part(name).add((V, Q), mat, weights=w).object(arm, sharp=40)


def trousers(B, arm, mat, name, bottom=None, off=0.014, folds=0.004, loose=True):
    T, KZ = B.T, B.KNEE[2]
    bottom = B.ANK[2] + 0.06 if bottom is None else bottom
    keep = lambda b: part(b) in ("hips", "thigh", "shin")
    V, Q, w = B.wear(off, keep, zclip(bottom, T + 0.1), lo=(-0.34, -0.3, bottom - 0.05), hi=(0.34, 0.3, T + 0.14), h=_h(B))
    if loose:
        V = _loosen(B, V, Q, its=20 if B.fast else 60)
    if folds:
        V = _folds(V, Q, folds, B=B)
    return Part(name).add((V, Q), mat, weights=w).object(arm, sharp=40)


def boots(B, arm, mat, name, top=None, off=0.013, sole=None):
    top = B.KNEE[2] - 0.06 if top is None else top
    keep = lambda b: part(b) in ("shin", "foot", "toe")
    V, Q, w = B.wear(off, keep, zclip(None, top), lo=(-0.32, -0.36, -0.02), hi=(0.32, 0.25, top + 0.04), h=_h(B))
    p = Part(name).add((V, Q), mat, weights=w)
    if sole is not None:                                         # a dark sole band and a turned-down cuff
        for sg, S in ((1, "L"), (-1, "R")):
            field = Offset(B.S.only(lambda b, S=S: part(b) in ("shin",) and b.endswith(S)), off + 0.004)
            m = MIR if sg < 0 else np.ones(3)
            P, N = ring(field, np.array([B.KNEE[0] * 0.98, 0.0, top - 0.02]) * m, 48, far=0.15)
            p.add(K.ribbon(P + N * 0.002, N, 0.035, 0.006, closed=True), sole, bone=f"shin.{S}")
    return p.object(arm, sharp=40)


def gloves(B, arm, mat, name, off=0.004, cuff=0.07):
    """Gloves over the hands up past the wrist."""
    p = Part(name)
    for sg, S in ((1, "L"), (-1, "R")):
        g = B.hand_region(sg)
        axf = B.arm_x(sg)
        sub = B.S.only(lambda b, S=S: b.endswith(S) and part(b) not in ("thigh", "shin", "foot", "toe", "shoulder", "upper_arm"))
        f = Offset(sub, off, [lambda P, axf=axf: (B.W - cuff) - axf(P)])
        c = B.arm_pt((B.W + 0.05 * B.hands, 0, 0), sg); rad = 0.2 * B.hands
        V, Q = f.mesh(c - rad, c + rad, 0.003 if B.fast else 0.0018, band=8)
        p.add((V, Q), mat, weights=B.weights(V, sub))
    return p.object(arm, sharp=40)


def breastplate(B, arm, mat, name, off=0.032, top=None, bottom=None, ridge=True):
    T = B.T
    top = B.neck_z() - 0.05 if top is None else top
    bottom = T + 0.1 if bottom is None else bottom
    keep = lambda b: part(b) in ("chest", "spine")
    V, Q, w = B.wear(off, keep, zclip(bottom, top) + _sleeve_clips(B, 0.02), h=_h(B))
    p = Part(name).add((V, Q), mat, weights=w)
    if ridge:                                                  # a raised rim round the neck and the bottom edge
        field = Offset(B.S.only(keep), off + 0.002)
        for z, wd in ((bottom + 0.012, 0.022), (top - 0.01, 0.018)):
            P, N = ring(field, np.array([0, 0.012, z]), 96, far=0.4)
            p.add(K.tube(np.concatenate([P + N * 0.003, P[:1] + N[:1] * 0.003]), 0.007, 8, caps=False), mat, bone="chest" if z > T + 0.3 else "spine")
    return p.object(arm, sharp=30)


def greaves(B, arm, mat, name, off=0.02):
    keep = lambda b: part(b) == "shin"
    lo, hi = B.ANK[2] + 0.05, B.KNEE[2] + 0.04
    V, Q, w = B.wear(off, keep, zclip(lo, hi), lo=(-0.3, -0.3, lo - 0.03), hi=(0.3, 0.25, hi + 0.03), h=_h(B))
    p = Part(name).add((V, Q), mat, weights=w)
    for sg, S in ((1, "L"), (-1, "R")):                         # a knee cop
        m = MIR if sg < 0 else np.ones(3)
        c = B.KNEE * m + np.array([0, -0.05, 0.0])
        p.add(K.ball(c, 0.055 * math.sqrt(B.bulk), 18, squash=(1.0, 0.6, 1.0)), mat, bone=f"shin.{S}")
    return p.object(arm, sharp=30)


def bracers(B, arm, mat, name, straps=None, off=0.012):
    T, J, b, W, UP = B.T, B.J, B.bulk, B.W, B.UP
    p = Part(name)
    for S, sg in (("L", 1), ("R", -1)):
        axf = B.arm_x(sg)
        clips = [lambda P, axf=axf: (UP + 0.06) - axf(P), lambda P, axf=axf: axf(P) - (W - 0.004)]
        s2 = B.S.only(lambda bn, S=S: bn == f"forearm.{S}")
        e0, e1 = B.arm_pt((UP, 0, 0), sg), B.arm_pt((W + 0.02, 0, 0), sg)
        V, Q = Offset(s2, off, clips).mesh(np.minimum(e0, e1) - 0.09, np.maximum(e0, e1) + 0.09, _h(B), band=8)
        p.add((V, Q), mat, bone=f"forearm.{S}")
        if straps is not None:
            axis = B.arm_pt((1, 0, 0), sg) - B.arm_pt((0, 0, 0), sg)
            for x in np.linspace(UP + 0.07, W - 0.015, 3):
                rr = 0.04 * b + (0.027 * math.sqrt(b) - 0.04 * b) * (x - UP) / (W - UP) + off + 0.005
                p.add(K.hoop(B.arm_pt((x, 0, 0.002), sg), axis, rr, 0.0045, 28, 6, squash=0.6), straps, bone=f"forearm.{S}")
    return p.object(arm, sharp=40)


def pauldrons(B, arm, mat, name, trim=None, lames=2, size=1.0):
    """A domed cap on each shoulder and `lames` overlapping plates below it."""
    J, b = B.J, B.bulk
    p = Part(name)
    ax = unit((0.55, 0.0, 0.84)); Fm = K.frame(J, ax, (1, 0, 0))
    rows = [(0.1, 4, 50)] + [(0.106 + 0.008 * k, 40 + 14 * k, 66 + 12 * k) for k in range(lames)]
    for k, (rad, th0, th1) in enumerate(rows):
        t_, az = np.meshgrid(np.radians(np.linspace(th0, th1, 10)), np.linspace(0, 2 * np.pi, 40, endpoint=False), indexing="ij")
        rr = rad * b ** 0.5 * size
        G = np.stack([rr * np.sin(t_) * np.cos(az), rr * np.sin(t_) * np.sin(az), rr * np.cos(t_)], -1)
        V, Fs = K.sheet(np.transpose(G, (1, 0, 2)), 0.006, closed_u=True, flip=True)
        bone = "shoulder.L" if k < 1 else "upper_arm.L"
        for sg in (1, -1):
            mm = MIR if sg < 0 else np.ones(3)
            bn = bone if sg > 0 else bone.replace(".L", ".R")
            p.add((K.xf(V, Fm) * mm, [f[:, ::-1] for f in Fs] if sg < 0 else Fs), mat, bone=bn)
            if trim is not None:
                rim = K.xf(G[-1], Fm) * mm
                p.add(K.tube(np.concatenate([rim, rim[:1]]), 0.005, 8, caps=False), trim, bone=bn)
    return p.object(arm, sharp=40)


def helmet(B, arm, mat, name, style="cap", trim=None, off=0.016):
    """style: cap (skullcap with a nasal bar) | full (cap, cheek plates and neck guard, face open) | hood_mail (a mail coif)."""
    H, hp, HC = B.head, B.hp, B.HC
    p = Part(name)
    sub = B.S.only(lambda b: b == "head")
    brow = HC[2] + 0.015 * H
    if style == "cap":
        clips = [lambda P: brow - P[:, 2]]
    elif style == "great":                                       # a closed helm with an eye slit
        ez = B.hp(0, 0, B.EYE[2])[2]
        slit = lambda P: np.minimum.reduce([0.012 * H - np.abs(P[:, 2] - ez), (HC[1] - 0.02 * H) - P[:, 1], 0.075 * H - np.abs(P[:, 0])])
        clips = [lambda P: (B.neck_z() - 0.04) - P[:, 2], slit]
    else:
        low = B.neck_z() - (0.0 if style == "full" else 0.04)
        face = lambda P: np.minimum.reduce([(HC[1] - 0.02 * H) - P[:, 1], 0.062 * H - np.abs(P[:, 0]), P[:, 2] - (HC[2] - 0.1 * H), (brow + 0.005) - P[:, 2]])
        clips = [lambda P: low - P[:, 2], face]
    lo = HC + np.array([-0.17, -0.2, -0.2]) * H; hi = HC + np.array([0.17, 0.18, 0.2]) * H
    f = Offset(sub if style not in ("hood_mail", "great") else B.S.only(lambda b: b in ("head", "neck")), off * (1.6 if style == "hood_mail" else 1.8 if style == "great" else 1.0), clips)
    V, Q = f.mesh(lo, hi, 0.0045 if B.fast else 0.0024, band=8)
    p.add((V, Q), mat, weights=B.weights(V, B.S.only(lambda b: b in ("head", "neck"))))
    if style == "cap":
        top = B.S.trace(hp(0, -0.06, 0.06), (0, -1.0, 0.25), 0.3)
        a = B.S.trace(hp(0, -0.05, 0.01), (0, -1.0, 0.0), 0.3) + np.array([0, -off, 0])
        b = a + np.array([0, -0.006, -0.055 * H])
        p.add(K.tube(np.array([a + np.array([0, 0.004, 0.02]), a, b]), np.array([0.008, 0.008, 0.006]) * H, 8, squash=0.5), trim or mat, bone="head")
        P, N = ring(Offset(sub, off + 0.002), np.array([HC[0], HC[1] + 0.005, brow + 0.01]), 80, far=0.4)
        p.add(K.tube(np.concatenate([P, P[:1]]), 0.006 * H, 8, caps=False), trim or mat, bone="head")
    return p.object(arm, sharp=35)


# ------------------------------------------------------------------ hanging cloth
def skirt(B, arm, mat, name, z0=None, z1=None, under=None, off=0.024, flare=0.05, ripple=0.008, folds=16, loose=0.78,
          arc=None, thick=0.005, hem_ragged=0.0, seed=7, trim=None):
    """A skirt, kilt, robe bottom or tassets from z0 down to z1; `arc`=(a0, a1) degrees keeps only that part
    (0 = left side, 90 = back, 270 = front)."""
    z0 = B.T + 0.08 if z0 is None else z0
    z1 = B.KNEE[2] - 0.05 if z1 is None else z1
    G, D, a = B.skirt(z0, z1, under=under, off=off, flare=flare, ripple=ripple, folds=folds, loose=loose)
    if arc is not None:
        deg = np.degrees(a) % 360
        a0, a1 = arc
        idx = np.where(((deg - a0) % 360) <= ((a1 - a0) % 360))[0]
        idx = idx[np.argsort((deg[idx] - a0) % 360)]
        G = G[idx]
    if hem_ragged:
        rng = np.random.default_rng(seed)
        hem = hem_ragged * np.abs(np.sin(np.linspace(0, 7 * np.pi, len(G)))) + rng.uniform(0, hem_ragged * 0.5, len(G))
        for i in range(len(G)):
            z0_ = G[i, 0, 2]; zb = G[i, -1, 2] + hem[i]
            G[i, :, 2] = z0_ + (G[i, :, 2] - z0_) * (z0_ - zb) / max(1e-6, z0_ - G[i, -1, 2])
    V, Fs = K.sheet(G, thick, closed_u=arc is None)
    p = Part(name).add((V, Fs), mat, weights=B.skirt_weights(V))
    if trim is not None:                                         # a band along the hem (and the open edges)
        Nh = K.grid_normals(G, closed_u=arc is None)
        edges = [(G[:, -2] + Nh[:, -2] * 0.004, arc is None)]
        if arc is not None:
            edges += [(G[0] + Nh[0] * 0.004, False), (G[-1] + Nh[-1] * 0.004, False)]
        for e, closed in edges:
            e = np.concatenate([e, e[:1]]) if closed else e
            tv = K.tube(e, 0.006, 8, caps=False)
            p.add(tv, trim, weights=B.skirt_weights(tv[0]))
    return p.object(arm, sharp=50)


def cloak(B, arm, mat, name, z1=None, lining=None, hood_up=False, off=0.05):
    """A cloak from the shoulders down the back to z1, clear of the A-pose arms (it hangs behind them)."""
    T, J = B.T, B.J
    z1 = B.ANK[2] + 0.12 if z1 is None else z1
    trunk = Offset(B.S.only(lambda b: part(b) in ("chest", "spine", "hips", "thigh", "shin", "neck", "shoulder")), off)
    na, nz = 56, 30
    a = np.radians(np.linspace(-14, 194, na))                   # round the back, from the left side to the right
    D = np.stack([np.cos(a), np.sin(a), np.zeros(na)], 1)
    G = np.zeros((na, nz, 3))
    zt = J[2] + 0.06
    for j, z in enumerate(np.linspace(zt, z1, nz)):
        t = j / (nz - 1)
        O = np.tile([0, 0.02, z], (na, 1))
        r = np.clip(((K.trace(trunk, O, D, far=0.6) - O) * D).sum(1), 0.05, 0.5)
        r = np.maximum(r, (0.15 + 0.06 * t) * (0.7 + 0.3 * np.abs(np.sin(a))) * B.shoulders)
        if j == 0:                                              # gathered at the neck
            r = r * (0.65 + 0.35 * np.abs(np.cos(a)))
        for _ in range(4):
            r = (np.roll(r, 1) + 2 * r + np.roll(r, -1)) / 4
        r = r + 0.05 * t ** 1.4 + 0.012 * np.sin(a * 11) * sstep(0.1, 0.6, t)
        G[:, j] = O + D * r[:, None]
        G[:, j, 1] += 0.03 * t                                  # hangs a little back
    V, Fs = K.sheet(G, 0.006, flip=True)
    z = V[:, 2]
    wc = sstep(T + 0.25, T + 0.42, z)
    sk = B.skirt_weights(V)
    wh = sk["hips"] * (1 - wc)
    w = {"chest": wc, "spine": (1 - wc) * sstep(T + 0.02, T + 0.2, z) * (1 - sk["hips"]) * 0 + (1 - wc) * sstep(T, T + 0.25, z) * 0.5,
         "hips": wh * 0.5 + (1 - wc) * sstep(T, T + 0.25, z) * 0.5}
    w["thigh.L"] = sk["thigh.L"] * (1 - wc); w["thigh.R"] = sk["thigh.R"] * (1 - wc)
    tot = sum(w.values()) + 1e-9
    w = {k: v / tot for k, v in w.items()}
    p = Part(name).add((V, Fs), mat, weights=w)
    return p.object(arm, sharp=50)


def hood(B, arm, mat, name, off=0.032, peak=0.04):
    """A hood up over the head, open at the face, a cowl over the shoulders. The head is clamped by `_HeadBound`, or a
    thin-lipped face (lips ~0.2) grows a slab out to the mesh box at mouth height."""
    H, HC = B.head, B.HC
    sub = _HeadBound(B, B.S.only(lambda b: b in ("head", "neck") or part(b) == "chest"))
    zc = HC[2] - 0.025 * H                                       # an oval opening round the face
    face = lambda P: np.minimum((HC[1] - 0.0 * H) - P[:, 1],
                                (1.0 - np.sqrt((P[:, 0] / (0.08 * H)) ** 2 + ((P[:, 2] - zc) / (0.115 * H)) ** 2)) * 0.08 * H)
    clips = [lambda P: (B.J[2] - 0.0) - P[:, 2], face, lambda P: np.abs(P[:, 0]) - 0.2 * B.shoulders]
    f = Offset(sub, off, clips)
    lo = np.array([-0.3, HC[1] - 0.2 * H, B.J[2] - 0.04]); hi = np.array([0.3, HC[1] + 0.22 * H, B.top + 0.08])
    V, Q = f.mesh(lo, hi, _h(B), band=8)
    V = V + np.array([0, 1, 0.6])[None, :] * (peak * sstep(HC[2] + 0.05 * H, B.top + 0.03, V[:, 2]) * sstep(HC[1] - 0.05, HC[1] + 0.1, V[:, 1]))[:, None]
    V = _folds(V, Q, 0.003)
    return Part(name).add((V, Q), mat, weights=B.weights(V, B.S.only(lambda b: b in ("head", "neck", "chest")))).object(arm, sharp=50)


def tabard(B, arm, mat, name, z1=None, width=72, trim=None):
    """Front and back panels hanging from the shoulders past the belt (a surcoat or vestment)."""
    T = B.T
    z1 = B.KNEE[2] + 0.02 if z1 is None else z1
    body = Offset(B.S.only(lambda b: part(b) in ("chest", "spine", "hips", "thigh")), 0.035)
    p = Part(name)
    for c_deg in (270, 90):
        a = np.radians(np.linspace(c_deg - width / 2, c_deg + width / 2, 18))
        D = np.stack([np.cos(a), np.sin(a), np.zeros(len(a))], 1)
        nz = 26
        G = np.zeros((len(a), nz, 3))
        rprev = None
        for j, z in enumerate(np.linspace(B.neck_z() - 0.06, z1, nz)):
            O = np.tile([0, 0.012, z], (len(a), 1))
            r = np.clip(((K.trace(body, O, D, far=0.5) - O) * D).sum(1), 0.05, 0.45)
            if rprev is not None and z < T + 0.1:                 # hangs straight below the belt
                r = np.maximum(r, rprev)
            for _ in range(2):
                r = np.concatenate([r[:1], (r[:-2] + 2 * r[1:-1] + r[2:]) / 4, r[-1:]])
            rprev = r
            G[:, j] = O + D * r[:, None]
        V, Fs = K.sheet(G, 0.004, flip=c_deg == 90)
        p.add((V, Fs), mat, weights=_torso_skirt_weights(B, V))
        if trim is not None:
            for edge in (G[0], G[-1], G[:, -1]):
                tv = K.tube(edge + 0.002, 0.004, 6, caps=False)      # weigh the tube's own vertices, not the edge polyline's
                p.add(tv, trim, weights=_torso_skirt_weights(B, tv[0]))
    return p.object(arm, sharp=50)


def _torso_skirt_weights(B, V):
    V = np.asarray(V, float)
    T = B.T
    sk = B.skirt_weights(V)
    wc = sstep(T + 0.2, T + 0.35, V[:, 2])
    ws = sstep(T + 0.05, T + 0.15, V[:, 2]) * (1 - wc)
    rest = 1 - wc - ws
    return {"chest": wc, "spine": ws, "hips": rest * sk["hips"], "thigh.L": rest * sk["thigh.L"], "thigh.R": rest * sk["thigh.R"]}


# ------------------------------------------------------------------ straps
def belt(B, arm, mat, name, buckle=None, z=None, width=0.05, under=None, pouch=None):
    T = B.T
    z = T + 0.085 if z is None else z
    sub = B.S.only(lambda b: part(b) in ("hips", "spine"))
    field = Offset(sub, 0.022) if under is None else (lambda P: np.minimum(Offset(sub, 0.022)(P), under(P) - 0.004))
    P, N = ring(field, np.array([0, 0.012, z]), 96, far=0.4)
    p = Part(name)
    V, Fs = K.ribbon(P + N * 0.002, N, width, 0.009, closed=True)
    p.add((V, Fs), mat, weights=B.weights(V, sub))
    f = int(np.argmin(P[:, 1]))
    Fm = K.frame(P[f] + np.array([0, -0.012, 0]), (0, -1, 0), (1, 0, 0))
    if buckle is not None:
        p.add(K.superbox((0.055, width * 1.1, 0.01), Fm, e=0.3, n=12), buckle, bone="hips")
    if pouch is not None:
        k = int(np.argmin(np.abs(np.arctan2(P[:, 1], P[:, 0]) - np.radians(-30))))
        c = P[k] * np.array([-1, 1, 1]) + N[k] * np.array([-1, 1, 1]) * 0.03 + np.array([0, 0, -0.05])
        Fp = K.frame(c, N[k] * np.array([-1, 1, 1]), (0, 0, 1))
        p.add(K.superbox((0.07, 0.085, 0.04), Fp, e=0.35, n=14), pouch, bone="hips")
    return p.object(arm, sharp=40)


def baldric(B, arm, mat, name, width=0.045, left=True):
    """A strap from one shoulder across the chest to the opposite hip."""
    T = B.T
    sub = B.S.only(lambda b: b in ("spine", "chest", "shoulder.L", "shoulder.R", "hips"))
    field = Offset(sub, 0.016)
    zt, zb = B.J[2] + 0.06, T + 0.05
    sx = 1 if left else -1
    c = np.array([0.0, 0.012, (zt + zb) / 2])
    e1 = unit((sx * 0.3, 0.0, zt - zb)); e2 = np.array([0.0, 1.0, 0.0])
    th = np.linspace(0, 2 * np.pi, 120, endpoint=False)
    Dd = np.cos(th)[:, None] * e1 + np.sin(th)[:, None] * e2
    P = K.trace(field, np.tile(c, (120, 1)), Dd, far=0.7); N = K.grad(field, P)
    V, Fs = K.ribbon(P + N * 0.002, N, width, 0.008, closed=True)
    return Part(name).add((V, Fs), mat, weights=B.weights(V, sub)).object(arm, sharp=40)


# ------------------------------------------------------------------ head and body extras
def hair(B, arm, mat, name, style="short", length=1.0, seed=3, tufts=True):
    """style: short | long | ponytail | topknot | wild. Locks are chains of balls, lumped for strands."""
    hp, H, HC, T = B.hp, B.head, B.HC, B.T
    skull = B.S.only(lambda b: b == "head")                       # the scalp: the head grown a little above the hairline
    n = unit((0.0, 0.55, 0.84)); p0 = hp(0, -0.07, 0.045)
    sides = lambda P: (HC[2] - 0.03 * H) - P[:, 2] - 0.6 * np.maximum(0, P[:, 1] - HC[1])   # down to the ears, lower behind
    parts = [Offset(skull, 0.009 * H * (1.3 if style == "wild" else 1.0), [lambda P: -((P - A(p0)) @ A(n)), sides])]
    locks = Shape()
    rng = np.random.default_rng(seed)
    # tufts: tapered clumps rooted on the scalp, combed back and down, so the silhouette breaks up and the hair has
    # grooves between locks instead of reading as a knit cap
    L = {"short": 0.05, "long": 0.075, "wild": 0.07, "ponytail": 0.06, "topknot": 0.055}.get(style, 0.05) * H
    gold = np.pi * (3 - 5 ** 0.5)
    nt = 150 if tufts else 0
    for i in range(nt):
        zz = 1 - (i + 0.5) / nt * 1.25                            # upper part of a sphere of directions
        if zz < -0.25:
            continue
        r_ = (1 - min(1.0, zz * zz)) ** 0.5
        d = np.array([r_ * np.cos(gold * i), r_ * np.sin(gold * i), zz])
        root = skull.trace(A(HC) + d * 0.02, d, 0.25 * H)
        if -((root - A(p0)) @ A(n)) > 0.004 or sides(root[None, :])[0] > 0.004:      # outside the hairline: no tuft
            continue
        nrm = unit(root - A(HC))
        comb = np.array([np.sign(root[0]) * 0.35, 1.0, -0.55]) + rng.normal(0, 0.25 if style == "wild" else 0.12, 3)
        flow = unit(comb - nrm * (comb @ nrm))
        ln = L * rng.uniform(0.75, 1.25)
        lift = (0.016 if style == "wild" else 0.011) * H
        pts = [root - nrm * 0.004 * H, root + nrm * lift + flow * ln * 0.45, root + nrm * lift * 0.5 + flow * ln]
        locks.add(chain(pts, [0.014 * H, 0.012 * H, 0.003 * H]), 0.004, "head", 0.1)
    if style in ("long", "wild"):
        zs = np.linspace(B.N1[2] + 0.04, B.N1[2] - 0.22 * length, 6)
        for x0 in np.linspace(-0.08, 0.08, 7):
            sway = rng.normal(0, 0.012 if style == "long" else 0.03, 6)
            pts = [hp(x0, 0.06, 0.06), hp(x0 * 1.1, 0.1, 0.0)] + [np.array([x0 * (1.3 + 0.4 * i / 5) * H + sway[i], 0.1 + 0.018 * i, zs[i]]) for i in range(6)]
            locks.add(chain(pts, [0.016 * H, 0.018 * H] + list(np.linspace(0.018, 0.006, 6))), 0.012, "head", 0.1)
        for sg in (1, -1):                                       # strands behind the ears, clear of the face
            pts = [hp(sg * 0.075, 0.01, 0.05), hp(sg * 0.092, 0.03, -0.03), hp(sg * 0.1, 0.05, -0.1), np.array([sg * 0.11 * H, 0.06, B.N0[2] + 0.02])]
            locks.add(chain(pts, [0.014 * H, 0.015 * H, 0.012 * H, 0.006]), 0.01, "head", 0.1)
    elif style == "ponytail":
        pts = [hp(0, 0.09, 0.05), hp(0, 0.14, 0.0), hp(0, 0.15, -0.08), np.array([0, 0.11, B.N0[2] - 0.08 * length])]
        locks.add(chain(pts, [0.03 * H, 0.026 * H, 0.02 * H, 0.01]), 0.02, "head", 0.1)
    elif style == "topknot":
        locks.add(sphere(hp(0, 0.04, 0.115), 0.035 * H), 0.02, "head", 0.1)
    if locks.ops:
        parts.append(locks)
    f = Union(*parts) if len(parts) > 1 else parts[0]
    lo = np.array([-0.26, -0.22, min(T + 0.22, B.N0[2] - 0.3 * length)]); hi = np.array([0.26, 0.34, B.top + 0.05])
    V, Q = f.mesh(lo, hi, 0.005 if B.fast else 0.0026, band=8)
    Nn = K.vertex_normals(V, Q)
    V = V + Nn * (0.0025 * K.lumps(V * np.array([1.0, 1.0, 0.12]), 420, 3, 11) + 0.003 * K.lumps(V * np.array([1.0, 1.0, 0.2]), 160, 5, 9)
                  + 0.003 * K.lumps(V * np.array([1.0, 1.0, 0.3]), 45, 4, 7))[:, None]
    wh = sstep(B.N0[2] + 0.01, B.N1[2] + 0.03, V[:, 2])
    return Part(name).add((V, Q), mat, weights={"head": wh, "chest": 1 - wh}).object(arm, sharp=40)


def beard(B, arm, mat, name, length=1.0, width=1.0, moustache=True, style=None):
    """style: goatee (moustache + chin tuft) | short (close-trimmed along the jaw) | full; by default from length."""
    hp, H = B.hp, B.head
    s = Shape()
    L = length
    style = style or ("goatee" if L < 0.25 else "short" if L < 0.45 else "full")
    if style == "goatee":
        s.add(chain([hp(0, -0.1, -0.085), hp(0, -0.105, -0.12), hp(0, -0.095, -0.15 - 0.15 * L)], [0.014 * H, 0.016 * H, 0.006 * H]), 0.01, "head", 0.1)
    else:
        thin = 0.55 if style == "short" else 1.0                   # a trimmed beard hugs the jaw
        for x in np.linspace(-0.055, 0.055, 7):                  # strands of beard across the jaw, meeting below the chin
            top = hp(x * width, -0.085 + 0.25 * abs(x), -0.07 + 0.3 * abs(x))
            mid = hp(x * 0.75 * width, -0.1 + 0.1 * abs(x), -0.13 - 0.03 * L)
            end = hp(x * 0.3 * width, -0.085, -0.15 - 0.1 * L * (0.4 if style == "short" else 1.0))
            s.add(chain([top, mid, end], [0.02 * H * width * thin, 0.021 * H * width * thin, 0.008 * H]), 0.014 * thin, "head", 0.1)
    for sg in (1, -1):                                             # sideburns into the jaw line
        if style != "goatee":
            k = 0.6 if style == "short" else 1.0
            s.add(chain([hp(sg * 0.07, -0.02, -0.02), hp(sg * 0.068, -0.05, -0.07), hp(sg * 0.05, -0.08, -0.1)],
                        [0.016 * H * k, 0.022 * H * k, 0.026 * H * width * k]), 0.02 * k, "head", 0.1)
        if moustache:
            s.add(chain([hp(sg * 0.004, -0.106, -0.052), hp(sg * 0.03, -0.1, -0.062), hp(sg * 0.045, -0.088, -0.085)], [0.008 * H, 0.009 * H, 0.004 * H]), 0.006, "head", 0.1)
    a, b = hp(-0.15, -0.2, -0.4), hp(0.15, 0.05, 0.0)
    V, Q = s.mesh(np.minimum(a, b), np.maximum(a, b), 0.0035 if B.fast else 0.002, band=8)
    Nn = K.vertex_normals(V, Q)
    V = V + Nn * (0.003 * K.lumps(V * np.array([1.0, 1.0, 0.1]), 420, 5, 11) + 0.0035 * K.lumps(V * np.array([1.0, 1.0, 0.18]), 140, 6, 9))[:, None]
    return Part(name).add((V, Q), mat, weights={"head": np.ones(len(V))}).object(arm, sharp=40)


def horns(B, arm, mat, name, kind="ram", size=1.0):
    """kind: ram (curled), swept (back), straight (up), bull (out and forward), bovine (a bull's: out to the sides, then
    sweeping forward and up to forward-pointing tips, thick at the root), small (nubs)."""
    hp, H = B.hp, B.head
    p = Part(name)
    for sg in (1, -1):
        base = B.S.trace(hp(sg * 0.045, -0.035, 0.07), (sg * 0.4, -0.15, 1.0), 0.3)
        L = 0.16 * H * size
        if kind == "ram":
            pts = [base, base + np.array([sg * 0.3, 0.5, 0.6]) * L, base + np.array([sg * 0.85, 0.9, 0.1]) * L,
                   base + np.array([sg * 1.0, 0.35, -0.6]) * L, base + np.array([sg * 0.85, -0.3, -0.5]) * L]
        elif kind == "swept":
            pts = [base, base + np.array([sg * 0.2, 0.5, 0.7]) * L, base + np.array([sg * 0.35, 1.4, 0.9]) * L, base + np.array([sg * 0.4, 2.2, 0.7]) * L]
        elif kind == "straight":
            pts = [base, base + np.array([sg * 0.15, 0.15, 0.8]) * L, base + np.array([sg * 0.22, 0.45, 1.4]) * L]
        elif kind == "bull":
            pts = [base, base + np.array([sg * 0.9, 0.1, 0.25]) * L, base + np.array([sg * 1.5, -0.2, 0.8]) * L, base + np.array([sg * 1.6, -0.6, 1.3]) * L]
        elif kind == "bovine":
            base = B.S.trace(hp(sg * 0.06, -0.005, 0.06), (sg * 1.0, 0.1, 0.45), 0.3)
            pts = [base - np.array([sg * 0.12, 0, 0]) * L, base + np.array([sg * 0.75, 0.1, 0.05]) * L, base + np.array([sg * 1.3, -0.25, 0.28]) * L,
                   base + np.array([sg * 1.4, -0.8, 0.58]) * L, base + np.array([sg * 1.12, -1.25, 0.8]) * L]
        else:
            pts = [base, base + np.array([sg * 0.05, 0.1, 0.25]) * L, base + np.array([sg * 0.1, 0.2, 0.45]) * L]
        n = 22
        path = K.smooth_path(pts, n)
        rr = (0.04 if kind == "bovine" else 0.03) * H * size * np.linspace(1.0, 0.06, n) ** 0.8
        V, Fs = K.tube(path, rr, 12)
        along = np.concatenate([np.repeat(np.linspace(0, 1, n), 12), [0.0, 1.0]])
        p.add((V, Fs), mat, bone="head", attrs={"along": along})
    return p.object(arm, sharp=50)


def tail(B, arm, mat, name, length=1.0, r=0.022, tip=None, attrs=None, bushy=False):
    """A tail from the base of the spine curving down to the floor and back (static: weighted to the hips).
    bushy: a furred brush hanging clear of the floor, fat in the middle."""
    T = B.T
    L = 0.9 * length
    if bushy:
        pts = [np.array([0, 0.09, T + 0.04]), np.array([0, 0.2, T - 0.06]), np.array([0, 0.3, T - 0.35 * length]),
               np.array([0.02, 0.36, T - 0.7 * length]), np.array([0.03, 0.38, T - 0.95 * length])]
    else:
        pts = [np.array([0, 0.09, T + 0.04]), np.array([0, 0.2, T - 0.08]), np.array([0, 0.34, T - 0.35 * length]),
               np.array([0.06, 0.48, max(0.04, T - 0.75 * length)]), np.array([0.14, 0.62 * length, 0.03])]
    n = 28
    path = K.smooth_path(pts, n)
    tt = np.linspace(0, 1, n)
    rr = r * (0.55 + 0.75 * np.sin(np.pi * np.clip(tt * 1.1, 0, 1)) ** 0.7 - 0.3 * tt) if bushy else r * np.linspace(1.0, 0.25, n)
    V, Fs = K.tube(path, rr, 12)
    t = np.concatenate([np.repeat(np.linspace(0, 1, n), 12), [0.0, 1.0]])
    wl = sstep(0.4, 1.0, t) * 0.5
    w = {"hips": 1 - wl, "thigh.L": wl * 0.5, "thigh.R": wl * 0.5}
    p = Part(name).add((V, Fs), mat, weights=w, attrs=attrs and {k: np.full(len(V), v) for k, v in attrs.items()})
    if tip == "spade":
        d = unit(path[-1] - path[-2]); side = unit(np.cross(d, (0, 0, 1)))
        G = np.array([[path[-1] + d * v * 0.07 + side * x * (1 - abs(v - 0.3)) * 0.05 for v in np.linspace(-0.2, 1, 7)] for x in np.linspace(-1, 1, 7)])
        p.add(K.sheet(G, 0.006), mat, weights={"hips": np.full(98, 0.5), "thigh.L": np.full(98, 0.25), "thigh.R": np.full(98, 0.25)})
    return p.object(arm, sharp=40)


def ears_long(B, arm, mat, name, length=1.0, upright=False, shape="point", spread=0.0, width=1.0, tone=0.6, lift=0.0, tuft=0.0):
    """Long pointed ears on top of the Body's own ears: swept out and back (elves, fey, fiends), or upright on the crown
    (wolves, jackals; furred: they carry fur attrs at `tone`). shape="round": a rounded cup (bears, tigers, rats,
    hyenas); spread 0..1 sets an upright ear lower and further out to the side; width scales it across.
    lift 0..1: a swept ear raised toward upright; tuft: a fan of hair locks off the tip that long (head units x 0.06;
    the ear then carries fur attrs too: bugbears)."""
    H = B.head
    p = Part(name)
    for sg in (1, -1):
        if upright:
            root = B.hp(sg * (0.05 + 0.02 * spread), 0.02, 0.075 - 0.03 * spread)
            e1 = unit((sg * (0.35 + 0.65 * spread), 0.15, 1.0 - 0.5 * spread)); e2 = unit(np.cross((0, -1.0, 0), e1)) * sg
            Wm = 0.05 * H * width
        else:
            root = B.hp(sg * 0.07, 0.012, 0.01)
            e1 = unit((sg * 0.7, 0.45 - 0.3 * lift, 0.55 + 0.6 * lift)); e2 = unit(np.cross((0, -1.0, 0), e1)) * sg
            Wm = 0.035 * H * width
        e2 = unit(e2 - e1 * (e2 @ e1))
        L = 0.12 * H * length
        u = np.linspace(0, 1, 20)[:, None]; v = np.linspace(-1, 1, 10)[None, :]
        hw = Wm * (1 - u) ** 1.1 if shape != "round" else Wm * np.sqrt(np.clip(1 - ((u - 0.35) / 0.65) ** 2, 0.0, 1.0)) + 1e-4
        G = root + e1 * (u * L)[..., None] + e2 * (v * hw)[..., None]
        G = np.broadcast_to(G, (20, 10, 3)).copy()
        if upright:                                                 # cupped forward
            G = G + np.array([0, -1.0, 0]) * (0.012 * H * (1 - v ** 2))[..., None] * np.ones((20, 1, 1))
        EV, EF = K.sheet(G, 0.008 if upright else 0.006)
        furred = upright or tuft
        at = {"tone": np.full(len(EV), tone), "groove": np.full(len(EV), 0.4), "bare": np.zeros(len(EV)), "accent": np.zeros(len(EV))} if furred else None
        p.add((EV, EF), mat, bone="head", attrs=at)
        if tuft:                                                    # flat locks of hair off the tip, swept back and drooping
            nrm = unit(np.cross(e1, e2))
            back = np.array([0, 1.0, -0.35])
            for i, (u0, a, s_) in enumerate(((0.5, 0.45, 0.55), (0.6, 0.3, 0.7), (0.7, 0.15, 0.85), (0.8, 0.0, 1.0), (0.88, -0.15, 0.95),
                                             (0.95, -0.3, 0.8), (0.75, -0.45, 0.6))):
                b0 = root + e1 * (u0 * L) + e2 * (0.6 * Wm * (1 - u0) * np.sign(a + 1e-3))
                d = unit(e1 + e2 * a)
                Lt = 0.07 * H * tuft * s_
                path = K.smooth_path([b0 - d * 0.006 * H, b0 + d * 0.45 * Lt + back * 0.12 * Lt,
                                      b0 + d * 0.8 * Lt + back * 0.45 * Lt + nrm * 0.004 * H * (i % 2 - 0.5)], 10)
                TV, TF = K.tube(path, np.linspace(0.008, 0.0008, 10) * H, 8, up=nrm, squash=0.4)
                p.add((TV, TF), mat, bone="head", attrs={"tone": np.full(len(TV), min(1.0, tone + 0.1)), "groove": np.full(len(TV), 0.5),
                                                          "bare": np.zeros(len(TV)), "accent": np.zeros(len(TV))})
    return p.object(arm, sharp=50)


def bandages(B, arm, mat, name, off=0.008, rows=1.0, loose=0.25, seed=5):
    """Strips of linen wound round the legs, arms, torso and neck (a mummy), each a tilted ring traced on the body."""
    rng = np.random.default_rng(seed)
    p = Part(name)
    T = B.T
    def wind(field, centres, axis_pts, bones, width):
        for c, bn in zip(centres, bones):
            P, N = ring(field, c, 56, far=0.35)
            tilt = np.sin(np.linspace(0, 2 * np.pi, 56, endpoint=False) + rng.uniform(0, 6.3))[:, None] * np.array([0, 0, 1.0]) * width * 0.8
            jit = (rng.normal(0, 0.0015, (56, 1)) * N) * loose * 4
            V, Fs = K.ribbon(P + N * 0.002 + tilt + jit, N, width * rng.uniform(0.85, 1.15), 0.003, closed=True)
            p.add((V, Fs), mat, bone=bn)
    trunk = Offset(B.S.only(lambda b: part(b) in ("hips", "spine", "chest")), off)
    zs = np.arange(T - 0.02, B.neck_z() - 0.06, 0.035 / rows)
    wind(trunk, [np.array([0, 0.012, z]) for z in zs], None, ["hips" if z < T + 0.12 else "spine" if z < T + 0.32 else "chest" for z in zs], 0.04)
    head = Offset(B.S.only(lambda b: b == "head"), off * 0.6)
    zs = np.arange(B.neck_z(), B.top - 0.02, 0.026 / rows)
    eyes_z = B.hp(0, 0, B.EYE[2])[2]
    zs = zs[np.abs(zs - eyes_z) > 0.012]                        # a gap for the eyes
    wind(head, [np.array([B.HC[0], B.HC[1], z]) for z in zs], None, ["head"] * len(zs), 0.03)
    neck = Offset(B.S.only(lambda b: b in ("neck",)), off)
    zs = np.arange(B.neck_z() - 0.03, B.N1[2], 0.03 / rows)
    wind(neck, [np.array([0, B.N0[1], z]) for z in zs], None, ["neck"] * len(zs), 0.035)
    for sg, S in ((1, "L"), (-1, "R")):
        m = MIR if sg < 0 else np.ones(3)
        leg = Offset(B.S.only(lambda b, S=S: part(b) in ("thigh", "shin") and b.endswith(S)), off)
        zs = np.arange(B.ANK[2] + 0.05, B.T - 0.02, 0.04 / rows)
        cs = []
        for z in zs:
            if z > B.KNEE[2]:
                x = B.KNEE[0] + (B.HIP[0] - B.KNEE[0]) * (z - B.KNEE[2]) / (B.T - B.KNEE[2])
            else:
                x = B.ANK[0] + (B.KNEE[0] - B.ANK[0]) * (z - B.ANK[2]) / (B.KNEE[2] - B.ANK[2])
            cs.append(np.array([x, 0.0, z]) * m)
        wind(leg, cs, None, [f"thigh.{S}" if z > B.KNEE[2] else f"shin.{S}" for z in zs], 0.045)
        # arms: rings perpendicular to the arm axis
        armf = Offset(B.S.only(lambda b, S=S: part(b) in ("upper_arm", "forearm") and b.endswith(S)), off)
        ax = unit(B.arm_pt((1, 0, 0), sg) - B.arm_pt((0, 0, 0), sg))
        for x in np.arange(0.08, B.W - 0.01, 0.04 / rows):
            c = B.arm_pt((x, 0, 0), sg)
            a = np.linspace(0, 2 * np.pi, 40, endpoint=False)
            e1 = unit(np.cross(ax, (0, 1.0, 0))); e2 = np.cross(ax, e1)
            D = np.cos(a)[:, None] * e1 + np.sin(a)[:, None] * e2
            P = K.trace(armf, np.tile(c, (40, 1)), D, far=0.2); N = K.grad(armf, P)
            V, Fs = K.ribbon(P + N * 0.002, N, 0.035, 0.003, closed=True)
            p.add((V, Fs), mat, bone=f"upper_arm.{S}" if x < B.UP else f"forearm.{S}")
    return p.object(arm, sharp=50)


def wings(B, arm, mat, name, kind="bat", span=1.0, membrane=None, droop=0.0):
    """A pair of wings from the shoulder blades, half spread (rigid to the chest; the biped clips do not beat them).
    kind: bat (bone spars with a membrane between them; `membrane` its material) | feather (layered feather blades)."""
    T = B.T
    p = Part(name)
    for sg in (1, -1):
        m = np.array([sg, 1.0, 1.0])
        root = np.array([0.07, 0.11, T + 0.47]) * m
        sh = root + np.array([sg * 0.22, 0.12, 0.2]) * span
        wr = sh + np.array([sg * 0.32, 0.08, 0.12 - 0.2 * droop]) * span
        if kind == "insect":                                     # dragonfly wings: two long narrow blades a side, veined film
            base = np.array([0.045, 0.1, T + 0.47]) * m
            for j, (ang, L, Wd) in enumerate(((22.0, 0.62, 0.085), (-8.0, 0.55, 0.095))):
                a = np.radians(ang)
                e1 = unit(np.array([sg * math.cos(a), 0.18, math.sin(a)]))           # along the blade, out and a little back
                e2 = unit(np.cross(e1, np.array([0, 1.0, 0])))                       # across it, in the wing plane
                if e2[2] < 0:
                    e2 = -e2
                r0 = base + np.array([0, 0.015 * j, -0.05 * j])
                nu, nv = 18, 9
                u = np.linspace(0, 1, nu)[:, None]; v = np.linspace(-1, 1, nv)[None, :]
                hw = Wd * span * np.sqrt(np.clip(np.sin(np.pi * np.clip(u * 1.05, 0, 1)), 0, 1)) * (0.75 + 0.25 * (1 - u)) + 0.004 * span
                G = r0 + e1 * (u * L * span)[..., None] + e2 * ((v + 0.25 * (1 - v ** 2)) * hw)[..., None]
                G = np.broadcast_to(G, (nu, nv, 3)).copy()
                G += np.array([0, 1.0, 0]) * (0.012 * span * np.sin(np.pi * u) * (1 - v ** 2))[..., None]    # a slight camber
                V, Fs = K.sheet(G, 0.0025 * max(span, 0.5), flip=sg < 0)
                n = len(V)
                p.add((V, Fs), membrane or mat, bone="chest", attrs={"along": np.tile(np.repeat(u[:, 0], nv), 2)[:n],
                                                                    "across": np.tile(np.tile(v[0], nu), 2)[:n]})
                lead = G[:, -1] if e2[2] > 0 else G[:, 0]
                p.add(K.tube(K.smooth_path([r0, lead[nu // 3], lead[-3]], 12), np.linspace(0.006, 0.0015, 12) * max(span, 0.5), 6), mat, bone="chest")
            continue
        if kind == "bat":
            fingers = [wr + np.array([sg * a, b_, c]) * span for a, b_, c in ((0.55, 0.0, 0.25), (0.6, 0.2, -0.05), (0.45, 0.35, -0.35), (0.25, 0.4, -0.6))]
            for a_, b_, r0, r1 in ((root, sh, 0.035, 0.03), (sh, wr, 0.03, 0.022)):
                p.add(K.tube(K.smooth_path([a_, (a_ + b_) / 2 + np.array([0, 0, 0.02]), b_], 8), np.linspace(r0, r1, 8) * max(span, 0.6), 10), mat, bone="chest")
            p.add(K.ball(wr, 0.03 * max(span, 0.6), 12), mat, bone="chest")
            p.add(K.tube(K.smooth_path([wr, wr + np.array([sg * 0.02, -0.06, 0.06]) * span], 6), np.linspace(0.015, 0.002, 6) * span, 8), mat, bone="chest")   # thumb claw
            for f in fingers:
                p.add(K.tube(K.smooth_path([wr, (wr + f) / 2 + np.array([0, 0, 0.03]) * span, f], 10), np.linspace(0.018, 0.004, 10) * max(span, 0.6), 8), mat, bone="chest")
            # membrane: fans between neighbouring rays from the wrist (the forearm back to the shoulder, the fingers, the body side)
            rays = [sh] + fingers + [np.array([0.12 * sg, 0.12, T + 0.12])]
            for a_, b_ in zip(rays[:-1], rays[1:]):
                nu, nv = 10, 8
                G = np.zeros((nu, nv, 3))
                for i_, t in enumerate(np.linspace(0, 1, nu)):
                    for j_, v in enumerate(np.linspace(0, 1, nv)):
                        q = wr + (a_ - wr) * t * (1 - v) + (b_ - wr) * t * v
                        G[i_, j_] = q - (q - wr) * 0.22 * math.sin(math.pi * v) * t ** 2 + np.array([0, 0.012, 0]) * math.sin(math.pi * v) * t
                V, Fs = K.sheet(G, 0.004, flip=sg < 0)
                p.add((V, Fs), membrane or mat, bone="chest")
        else:
            from bird import feather
            hand = wr + np.array([sg * 0.38, 0.06, 0.05]) * span
            for a_, b_, r0 in ((root, sh, 0.035), (sh, wr, 0.028), (wr, hand, 0.022)):
                p.add(K.tube(K.smooth_path([a_, (a_ + b_) / 2, b_], 6), np.linspace(r0, r0 * 0.7, 6), 10), mat, bone="chest")
            back = np.array([0, 0.35, -1.0]) if droop else np.array([0, 0.6, -0.8])
            rows = []
            for i in range(10):
                t = i / 9.0
                rows.append((wr + (hand - wr) * (1 - 0.8 * t), unit(unit(hand - wr) * (1 - 0.9 * t) + unit(back) * (0.2 + 0.9 * t)), (0.55 - 0.15 * t) * span, 0.07 * span))
            for i in range(12):
                t = i / 11.0
                rows.append((wr + (root - wr) * t * 0.95, unit(back + (wr - root) * 0.2 * (1 - t)), (0.42 - 0.12 * t) * span, 0.08 * span))
            for i in range(16):
                t = i / 15.0
                rows.append((hand + (root - hand) * t + np.array([0, -0.01, 0.02]), unit(back), 0.2 * span, 0.06 * span))
            rng = np.random.default_rng(4)
            for root_, d, L, w in rows:
                d = unit(d + rng.normal(0, 0.03, 3))
                sd = unit(np.cross(d, np.array([0, 1.0, 0])))
                # no face reversal for sg < 0: side = d x Y already keeps the winding outward (reversing it left
                # every -x feather inside out, baked black in the game mesh)
                V, Fs, al, ac = feather(root_, d, sd, L, w, curl=0.05)
                p.add((V, Fs), membrane or mat, bone="chest", attrs={"along": al, "across": ac})
    return p.object(arm, sharp=50)


def pelt(B, arm, mat, name, depth=0.03, cell=0.045, up=0.035, belly=0.5, hands=False, top=None, head=False,
         face=None, face_len=0.4, muzzle=None, pattern=None, mane=0.0, feathers=0.0, seed=7, mane_w=None, mane_z=None,
         mane_tone=0.95, shag=0.0, stretch=2.4):
    """A fur coat grown over the body below the jaw (werebeasts, apes, gnolls); the head keeps its skin and wears
    hair/beard. Clumped locks flowing down (kit.Fur) on the full mesh, a smooth envelope as the game proxy.
    `mat`: a kit.fur_mat (attrs tone, groove, bare, accent). belly: how much paler the front of the trunk is.
    head=True: the back and top of the head too. face (with head): None keeps the old hood (the face cut off by a plane
    in front of the ears: a fur hood round a bare mask); "fur" furs the whole head and muzzle, the fur thinning to
    `face_len` of the depth over the face and opening round the eyes, the nose and the mouth line (Body.SNOUT, the beast
    snouts); "bare" leaves a gorilla's face bare inside an oval, the fur thinning toward its edge.
    muzzle: fur tone (0 pale .. 1 dark) on the muzzle, cheeks and throat. pattern: "stripes" (tiger) | "spots" (hyena)
    paint the `accent` attr (fur_mat accent colour). mane: a crest of longer, dark fur from the brow down the nape
    (that many times the depth); mane_w: its half-width (default 4.5 cm), mane_z: the height it runs down to (default
    just above the shoulders; lower carries it down the spine), mane_tone its fur tone. shag: that many times the depth
    of extra, shaggy fur over the crown, the neck and the shoulders (not the face: minotaurs).
    feathers 0..1: the locks become broad, round-tipped feathers. stretch: lock length / width (longer, straighter
    locks read as hair rather than tufts: bugbears)."""
    zc = B.neck_z() + up if top is None else top
    gl, gr = B.hand_region(1), B.hand_region(-1)
    H, HC = B.head, B.HC
    hole = None                                                    # face="fur"/"bare": a field, negative in the bare spots
    if head and face:
        SN = getattr(B, "SNOUT", None) or {}
        fs = []
        if face == "bare":
            fs.append(ellipsoid(B.hp(0, -0.1, -0.028), np.array((0.066, 0.075, 0.082)) * H))
        else:
            er = B.EYE_R * H
            for sg in (1, -1):
                fs.append(sphere(B.hp(sg * B.EYE[0], B.EYE[1] - 0.004, B.EYE[2]), 1.3 * er + 0.003 * H))
            if SN.get("tip") is not None:
                fs.append(sphere(SN["tip"], 1.1 * B.nosepad * H if B.nosepad else 0.02 * H))
            if isinstance(SN.get("bare"), tuple):
                fs.append(sphere(SN["bare"][0], SN["bare"][1]))
            if SN.get("mouth") is not None:
                fs.append(chain(SN["mouth"], [0.0075 * H] * len(SN["mouth"])))
        hole = (lambda P, fs=fs: np.minimum.reduce([f(P) for f in fs]).astype(P.dtype)) if fs else None
        body_or_head = None
    elif head:                                                     # also the back and top of the head; the face stays bare
        fy = B.HC[1] - 0.02 * B.head
        body_or_head = lambda P: np.minimum(P[:, 2] - zc, fy - P[:, 1])
    else:
        body_or_head = lambda P: P[:, 2] - zc
    clips = ([body_or_head] if body_or_head else []) + ([lambda P: -hole(P)] if hole else []) + ([] if hands else [lambda P: -gl(P), lambda P: -gr(P)])
    if B.leg_clip() is not None:                                   # fur on bulky legs met between the knees and tore
        clips.append(B.leg_clip())

    mx0, mx1 = (0.045, 0.012) if mane_w is None else (mane_w, 0.3 * mane_w)
    mz0, mz1 = (B.J[2] - 0.14, B.J[2] - 0.02) if mane_z is None else (mane_z, mane_z + 0.12)

    def ridge(P, wide=1.0):                                        # the line of a mane: brow, crown, nape, upper back
        behind = np.where(P[:, 2] > B.N1[2], P[:, 1] - (HC[1] - 0.05 * H), P[:, 1] - (B.N0[1] + 0.01))
        return sstep(mx0 * wide, mx1 * wide, np.abs(P[:, 0])) * sstep(-0.01, 0.02, behind) * sstep(mz0, mz1, P[:, 2])

    def shagf(P):                                                  # crown, nape and the tops of the shoulders: not the face or throat
        notface = 1 - sstep(HC[1] - 0.02 * H, HC[1] - 0.07 * H, P[:, 1]) * sstep(B.N1[2] - 0.01, B.N1[2] + 0.05, P[:, 2])
        back = sstep(B.N0[1] - 0.07, B.N0[1] - 0.01, P[:, 1])
        return sstep(B.J[2] - 0.12, B.J[2] + 0.02, P[:, 2]) * notface * back

    def flen(P):                                                   # fur length: short on the face, none at its openings
        L = np.ones(len(P), K.F)
        if face:
            hd = sstep(B.N1[2] - 0.01, B.N1[2] + 0.05, P[:, 2])
            fr = sstep(HC[1] + 0.01 * H, HC[1] - 0.07 * H, P[:, 1]) * hd
            L = L * (1 - (1 - face_len) * (fr if face == "fur" else 0.6 * fr))
        if hole is not None:
            L = L * (0.2 + 0.8 * sstep(0.0, 0.025 * H, hole(P)))
        if mane:
            L = L + mane * ridge(P)
        if shag:
            L = L + shag * shagf(P)
        return L.astype(K.F)
    flows = [((0, 0.25, -1.0), None)]
    if head and face:                                              # on the head the fur lies back from the nose
        flows.append(((0, 1.0, 0.2), lambda P: sstep(B.N1[2], B.N1[2] + 0.06, P[:, 2])))
    length = flen if (face or mane or shag) else None
    fw = (lambda P: np.full(len(P), feathers, K.F)) if feathers else None
    fur = K.Fur(B.S, depth, cell, stretch, flows, length, soft=2.0, feathers=fw)
    lo, hi = B.box(pad=0.06 + depth * 2 * (1 + max(mane, shag)))
    h = 0.007 if B.fast else 0.0032
    V, Q = Offset(fur, 0.0, clips).mesh(lo, hi, h, band=8)
    Vf = V.astype(K.F)
    Nn = K.vertex_normals(V, Q)
    front = sstep(-0.2, -0.8, Nn[:, 1]) * sstep(B.HIP[2] - 0.1, B.HIP[2] + 0.1, V[:, 2]) * sstep(zc, zc - 0.15, V[:, 2])
    tone = np.clip(0.5 - belly * 0.45 * front + 0.1 * sstep(0.3, 0.9, Nn[:, 2]), 0, 1)
    acc = np.zeros(len(V))
    hd = sstep(B.N1[2] - 0.01, B.N1[2] + 0.05, V[:, 2])
    snout = sstep(HC[1] - 0.06 * H, HC[1] - 0.09 * H, V[:, 1]) * sstep(HC[2] - 0.005 * H, HC[2] - 0.03 * H, V[:, 2]) * hd
    throat = sstep(B.N0[1] - 0.01, B.N0[1] - 0.045, V[:, 1]) * sstep(B.J[2] - 0.0, B.J[2] + 0.05, V[:, 2]) * sstep(0.075, 0.035, np.abs(V[:, 0])) * (1 - hd)
    pale = np.clip(snout + throat, 0, 1)
    if muzzle is not None:
        tone = tone * (1 - pale) + muzzle * pale
    if mane:
        rg = ridge(V) if mane_w is None else ridge(V, 1.5)         # the locks spread wider than the ridge they grow from
        tone = tone * (1 - rg) + mane_tone * rg
    if pattern == "stripes":                                       # dark bands round the body, tighter on the head, broken
        ph = V[:, 2] * (2 * np.pi / 0.075) * (1 + 1.4 * hd) + 2.4 * K.lumps(V, 9.0, seed, 3) + 9.0 * np.abs(V[:, 0]) * (1 - hd)
        brk = sstep(-0.35, 0.05, K.lumps(V, 22.0, seed + 1, 3))
        acc = sstep(0.62, 0.8, np.sin(ph)) * brk * (1 - 0.85 * pale) * (1 - front)
    elif pattern == "spots":
        f1, _, _ = K.worley((V / 0.045).astype(K.F), seed)
        acc = sstep(0.34, 0.24, f1) * (1 - pale) * (1 - front) * (1 - hd * 0.7)
    attrs = {"tone": tone, "groove": 1 - fur.clump(Vf), "bare": np.zeros(len(V)), "accent": np.asarray(acc, float)}
    ob = Part(name).add((V, Q), mat, weights=B.weights(V), attrs=attrs).object(arm)
    env = K.Fur(B.S, depth, cell, stretch, flows, length, soft=2.0, envelope=True)
    EV, EQ = Offset(env, 0.0, clips).mesh(lo, hi, h * 1.6, band=8)
    K.game_proxy(ob, Part(name + "_GameProxy").add((EV, EQ), mat, weights=B.weights(EV)).object(arm))
    return ob


def snake_hair(B, arm, mat, name, n=26, length=1.0, eye=None, seed=8):
    """Writhing snakes for hair: each a tapering S-curved tube from the scalp ending in a small head."""
    rng = np.random.default_rng(seed)
    H = B.head
    p = Part(name)
    for i in range(n):
        a = rng.uniform(-2.6, 2.6); el = rng.uniform(0.15, 1.3)
        d = unit(np.array([math.sin(a) * math.cos(el), math.cos(a) * math.cos(el) * 0.9 + 0.1, math.sin(el)]))
        if d[1] < -0.3 and d[2] < 0.6:
            d = unit(d + np.array([0, 0.6, 0.3]))
        root = B.S.trace(B.hp(0, 0.01, 0.03), d, 0.3) - d * 0.004
        L = 0.17 * H * length * rng.uniform(0.75, 1.15)
        out = unit(d + np.array([0, 0.25, -0.35]))
        side = unit(np.cross(out, (0, 0, 1.0)) + 1e-6)
        pts = [root, root + d * 0.25 * L, root + out * 0.55 * L + side * 0.15 * L, root + out * 0.8 * L - side * 0.15 * L + np.array([0, 0, 0.06]) * L,
               root + out * 1.0 * L + np.array([0, -0.05, 0.12]) * L]
        nn = 24
        path = K.smooth_path(pts, nn)
        rr = 0.011 * H * np.concatenate([np.linspace(1.0, 0.75, nn - 4), [0.95, 1.15, 1.0, 0.45]])
        V, Fs = K.tube(path, rr, 10)
        p.add((V, Fs), mat, bone="head")
    return p.object(arm, sharp=50)


def tail_scales(B, arm, mat, name, top=None, off=0.006):
    """A scaly skin over a snake / fish tail (Body legless=2) from just below the navel down: a shell of the tail and hips."""
    zt = (B.T + 0.06) if top is None else top
    V, Q, w = B.wear(off, lambda b: (b or "").startswith("tail") or b == "hips", [lambda P: P[:, 2] - zt])
    n = len(V)
    return Part(name).add((V, Q), mat, weights=w, attrs={"tone": np.full(n, 0.5), "belly": np.zeros(n), "bare": np.zeros(n), "accent": np.zeros(n)}).object(arm)


def branches(B, arm, mat, name, leaves=None, n=9, size=1.0, seed=11):
    """Gnarled branches growing up and out of the head and shoulders, forking once, with clumps of leaves (`leaves`)."""
    rng = np.random.default_rng(seed)
    p = Part(name)
    roots = [(B.hp(0, 0.01, 0.08), "head")] + [(np.array([sg * 0.16, 0.06, B.T + 0.5]), "chest") for sg in (1, -1)]
    for k in range(n):
        root, bone = roots[k % len(roots)]
        d = unit(np.array([rng.uniform(-0.8, 0.8), rng.uniform(-0.2, 0.6), 1.0]))
        L = rng.uniform(0.25, 0.45) * size
        mid = root + d * L * 0.5 + rng.normal(0, 0.03, 3)
        tip = root + d * L + np.array([d[0] * 0.15, 0, 0])
        p.add(K.tube(K.smooth_path([root, mid, tip], 12), np.linspace(0.035, 0.008, 12) * size, 10), mat, bone=bone)
        f = mid + unit(np.array([-d[0] + rng.uniform(-0.5, 0.5), rng.uniform(-0.3, 0.3), 0.6])) * L * 0.4
        p.add(K.tube(K.smooth_path([mid, (mid + f) / 2 + np.array([0, 0, 0.02]), f], 8), np.linspace(0.018, 0.005, 8) * size, 8), mat, bone=bone)
        if leaves is not None:
            for c in (tip, f):
                for j in range(5):
                    q = c + rng.normal(0, 0.04 * size, 3)
                    p.add(K.ball(q, rng.uniform(0.035, 0.06) * size, 10, squash=(1.0, 1.0, 0.6)), leaves, bone=bone)
    return p.object(arm, sharp=40)


def pincers(B, arm, mat, name, size=1.0):
    """Crab-like pincers over both hands (a glabrezu's great arms): an upper and lower jaw from the wrist, tips curving in."""
    p = Part(name)
    for sg, S in ((1, "L"), (-1, "R")):
        w0 = B.arm_pt((B.W - 0.02, 0, 0), sg)
        w1 = B.arm_pt((B.W + 0.09 * B.hands, 0, 0), sg)
        d = unit(w1 - w0)
        side = unit(np.cross(d, (0, 0, 1.0)))
        up = unit(np.cross(side, d))
        L = 0.34 * size
        for jaw, r0 in ((1, 0.075), (-1, 0.06)):
            pts = [w0 + up * jaw * 0.02, w0 + d * L * 0.35 + up * jaw * 0.09 * size, w0 + d * L * 0.75 + up * jaw * 0.07 * size,
                   w0 + d * L + up * jaw * 0.005]
            p.add(K.tube(K.smooth_path(pts, 18), np.linspace(r0, 0.006, 18) * size * np.array([1] * 18), 12), mat, bone=f"hand.{S}")
        p.add(K.ball(w0, 0.075 * size, 14), mat, bone=f"hand.{S}")
    return p.object(arm, sharp=50)


# ------------------------------------------------------------------ undead and spirit garments
def tatters(B, arm, mat, name, z0=None, z1=None, strips=18, split=0.45, tip=0.3, ragged=0.12, off=0.03, flare=0.1,
            loose=0.84, ripple=0.012, folds=18, arc=None, thick=0.004, lift=0.006, seed=13, swirl=0.0, wave=0.0,
            taper=0.0, trail=0.0):
    """Cloth hanging in ragged tongues: a skirt grid from z0 down to z1 cut into `strips` strips that meet edge to edge
    above `split` (fraction of the way down) and narrow below it into rounded, uneven ends `tip` of their width (a
    tattered robe hem, or the smoking lower edge of a shadow), each strip up to `ragged` m shorter than z1. Every other
    strip sits `lift` further out so neighbours overlap instead of z-fighting. Hips-dominant skirt weights (the walk
    shears the cloth instead of tearing it). arc=(a0, a1) degrees keeps only those strips (0 = left, 90 = back, 270 = front).
    Smoke: `swirl` degrees twists the strips round the body toward their ends, `wave` m sways each one sideways, `taper`
    draws the ring in toward the middle going down (0.6 = the hem 60% narrower: a column of tendrils, not a bell) and
    `trail` m sweeps the lower strips back."""
    z0 = B.T + 0.08 if z0 is None else z0
    z1 = B.ANK[2] + 0.08 if z1 is None else z1
    m = 5                                                        # columns per strip; neighbours share their edge column
    na = strips * (m - 1)
    G, D, a = B.skirt(z0, z1, off=off, flare=flare, ripple=ripple, folds=folds, loose=loose, na=na, nz=26)
    deg = np.degrees(a) % 360
    t = np.linspace(0, 1, G.shape[1])
    cy = 0.012 + trail * t ** 2                                  # the ring's middle, swept back going down
    if taper or trail:                                           # narrower going down, but never inside the body
        G = G.copy()
        R = np.hypot(G[..., 0], G[..., 1] - 0.012)
        under = Offset(B.S.only(lambda b: (b or "").split(".")[0] in ("hips", "thigh", "shin")), off)
        for j in range(G.shape[1]):
            O = np.tile([0, cy[j], G[0, j, 2]], (na, 1))
            rb = np.clip(((K.trace(under, O, D) - O) * D).sum(1), 0.0, 0.45)
            G[:, j, :2] = O[:, :2] + D[:, :2] * np.maximum(R[:, j] * (1 - taper * t[j] ** 1.2), rb)[:, None]
    rng = np.random.default_rng(seed)
    p = Part(name)
    for k in range(strips):
        idx = (np.arange(m) + k * (m - 1)) % na
        short, ts = rng.uniform(0, 1) ** 0.7 * ragged, split + rng.uniform(0, 0.3) * (1 - split)
        ph = rng.uniform(0, 2 * np.pi)
        if arc is not None and ((deg[idx[m // 2]] - arc[0]) % 360) > ((arc[1] - arc[0]) % 360):
            continue
        S = G[idx].copy()
        zt, zb = S[:, :1, 2], S[:, -1:, 2]
        S[..., 2] = zt + (S[..., 2] - zt) * (zt - zb - short) / np.maximum(1e-6, zt - zb)
        u = np.clip((t - ts) / max(1e-3, 1 - ts), 0, 1)
        wf = tip + (1 - tip) * np.sqrt(np.clip(1 - u ** 2, 0, 1))  # a rounded tongue, not a spike
        c = S[m // 2]
        S = c[None] + (S - c[None]) * wf[None, :, None]
        S = S + (D[idx] * lift * (k % 2))[:, None, :]
        if wave:
            dc = D[idx[m // 2]]
            S = S + np.array([-dc[1], dc[0], 0.0])[None, None, :] * (wave * t * np.sin(2 * np.pi * 1.3 * t + ph))[None, :, None]
        if swirl:
            th = np.radians(swirl) * t ** 1.5
            x, y = S[..., 0], S[..., 1] - cy[None, :]
            S[..., 0], S[..., 1] = x * np.cos(th) - y * np.sin(th), x * np.sin(th) + y * np.cos(th) + cy[None, :]
        V, Fs = K.sheet(S, thick)
        p.add((V, Fs), mat, weights=B.skirt_weights(V))
    return p.object(arm, sharp=50)


class _HeadBound(Shape):
    """A head/neck/chest Shape clamped from below by a cheap distance bound (a sphere round the head, a capsule round the
    neck, a plane over the chest). Very flat ellipsoids (thin lips, lips=0.2) underestimate their distance far from the
    face, so an Offset of the head grows a slab out to the mesh box at mouth height; the bound cuts it back."""

    def __init__(self, B, base):
        self.base, self.ops = base, base.ops
        self.hc, self.hr = B.hp(0, -0.015, -0.01), 0.15 * B.head
        self.n0, self.n1, self.zc = B.N0 - np.array([0, 0, 0.05]), B.N1, B.J[2] + 0.06

    def __call__(self, P):
        d = self.base(P)
        sph = np.linalg.norm(P - self.hc, axis=1) - self.hr
        ab = self.n1 - self.n0
        t = np.clip((P - self.n0) @ ab / (ab @ ab), 0, 1)
        cap = np.linalg.norm(P - (self.n0 + t[:, None] * ab), axis=1) - 0.1
        return np.maximum(d, np.minimum.reduce([sph, cap, P[:, 2] - self.zc]).astype(d.dtype))


def cowl(B, arm, mat, name, off=0.035, peak=0.035, face=(0.085, 0.105), face_z=-0.03, flare=0.45, crown_mat=None, gem=None,
         points=7, crown_h=0.13, crown_z=0.075, bottom=0.03):
    """A soft cloth hood pulled up round the head: a rounded dome `off` m clear of the skull (its crown drawn `peak` m up
    and back), falling smoothly onto the shoulders as a round drape that ends `bottom` m above the shoulder joints
    (tucked under a mantle). Built from two smooth primitives rather than an offset of the head, so the face's flat
    pieces (thin lips) can't grow a slab and nothing boxes in the neck below the chin. The oval opening (`face` = half
    width, half height in head units, centred `face_z` head units below the skull's middle) widens by `flare` toward its
    rim, so the face shows in front and three-quarter views and the hood's shadowed inside frames it. `crown_mat`: a
    tall spiked crown worn over the hood above the opening (`points` spikes, tallest at the front, `crown_h` head units;
    `gem` at the front), so the silhouette keeps the crown at full-body distance."""
    H, HC, J = B.head, B.HC, B.J
    S = Shape()                                                  # dome over the skull + a round drape over the shoulders
    S.add(ellipsoid(B.hp(0, 0.015, 0.025), np.array([0.077 * H + off, 0.105 * H + off, 0.095 * H + off])), 0.0, "head", 0.1)
    S.add(ellipsoid(np.array([0, 0.03, J[2] + 0.02]), np.array([0.95 * J[0], 0.075 * B.bulk + 0.07, 0.15])), 0.05, "chest", 0.1)
    zc, fw, fh = HC[2] + face_z * H, face[0] * H, face[1] * H

    def hole(P):                                                 # the opening, flaring toward the front rim
        s = 1 + flare * np.clip((HC[1] - 0.06 * H - P[:, 1]) / (0.08 * H), 0, 1)
        return np.minimum(HC[1] - P[:, 1], (1.0 - np.sqrt((P[:, 0] / (fw * s)) ** 2 + ((P[:, 2] - zc) / (fh * s)) ** 2)) * 0.08 * H)
    clips = [lambda P: (J[2] + bottom) - P[:, 2], hole]

    def deform(P):
        P = np.array(P, float)
        up = sstep(HC[2] + 0.04 * H, B.top + 0.03, P[:, 2]) * sstep(HC[1] - 0.05, HC[1] + 0.1, P[:, 1])
        return P + np.array([0, 1.0, 0.7])[None, :] * (peak * up)[:, None]
    lo = np.array([-0.32, HC[1] - 0.22 * H, J[2] - 0.05]); hi = np.array([0.32, HC[1] + 0.24 * H, B.top + 0.1])
    V, Q = Offset(S, 0.0, clips).mesh(lo, hi, _h(B), band=8)
    V = _folds(deform(V), Q, 0.003)
    p = Part(name).add((V, Q), mat, weights=B.weights(V, B.S.only(lambda b: b in ("head", "neck", "chest"))))
    if crown_mat is not None:
        hf = Offset(S.only(lambda b: b == "head"), 0.007)
        c0 = np.array([HC[0], HC[1] + 0.01 * H, HC[2] + crown_z * H])
        P, N = ring(hf, c0, 72); P2, N2 = ring(hf, c0 + np.array([0, 0, 0.016 * H]), 72)
        P, P2 = deform(P), deform(P2)
        for R in (P, P2):
            p.add(K.tube(np.concatenate([R, R[:1]]), 0.0065 * H, 8, caps=False), crown_mat, bone="head")
        front = int(np.argmin(P[:, 1]))
        for k in range(points):
            i = (front + int(round(k * len(P) / points))) % len(P)
            h = crown_h * H * (0.6 + 0.4 * np.cos(2 * np.pi * k / points))
            out = N2[i] * np.array([1.0, 1.0, 0.0]) * 0.25 * h            # flaring outward as they rise
            pts = np.array([P[i] - (0, 0, 0.004 * H), P2[i] + (0, 0, h * 0.35) + out * 0.4, P2[i] + (0, 0, h) + out])
            p.add(K.tube(pts, np.array([0.013, 0.008, 0.0012]) * H, 8), crown_mat, bone="head")
        if gem is not None:
            q = (P[front] + P2[front]) / 2 + N[front] * 0.006 * H
            p.add(K.ball(q, 0.012 * H, 12), gem, bone="head")
    return p.object(arm, sharp=50)


def spiked_mantle(B, arm, mat, name, off=0.05, drop=0.15, scallops=8, collar=0.22, flare=0.14, spikes=None, n_spikes=3,
                  spike=0.13, teeth=5):
    """A stiff shoulder mantle and a tall standing collar: a short cape shell over the shoulders, chest and back down to
    `drop` m below the shoulder joints and over the shoulder caps, its lower edge cut into `scallops` points per half
    turn; a collar rising `collar` m from the neck behind and beside the head, flaring `flare` m outward to a jagged top
    of `teeth` points per side (open at the front); `n_spikes` spikes (material `spikes`) standing up and out from each
    shoulder. The collar is rigid to the chest, the shell follows the shoulders."""
    J = B.J
    p = Part(name)
    keep = lambda b: part(b) in ("chest", "spine", "shoulder", "upper_arm", "neck")
    zl = J[2] - drop
    lower = lambda P: (zl + 0.045 * np.abs(np.sin(np.arctan2(P[:, 1] - 0.01, P[:, 0]) * scallops))) - P[:, 2]
    clips = [lower, lambda P: P[:, 2] - (B.neck_z() - 0.01)] + _sleeve_clips(B, B.UP * 0.42)
    V, Q, w = B.wear(off, keep, clips, lo=(-0.45, -0.3, zl - 0.06), hi=(0.45, 0.3, B.neck_z() + 0.04), h=_h(B))
    V = _loosen(B, V, Q, its=15 if B.fast else 40)
    p.add((_folds(V, Q, 0.002), Q), mat, weights=w)
    if collar:                                                   # a fan standing round the back of the head, open in front
        na, nz = 48, 10
        ang = np.radians(np.linspace(4, 176, na))                # from the left side round the back to the right side
        s_ = (ang - ang[0]) / (ang[-1] - ang[0])
        tz = collar * (0.6 + 0.4 * np.sin(np.pi * s_)) + 0.05 * (1 - np.abs(np.sin(2 * np.pi * teeth * s_))) ** 2   # points on top
        zb = J[2] - 0.02
        G = np.zeros((na, nz, 3))
        for j, tt in enumerate(np.linspace(1, 0, nz)):          # top row first: normals outward like the skirts
            f = flare * tt ** 1.3
            G[:, j, 0] = (0.17 * B.shoulders + f) * np.cos(ang)
            G[:, j, 1] = 0.02 + (0.12 * np.sqrt(B.bulk) + f) * np.sin(ang) + 0.03 * tt ** 1.5
            G[:, j, 2] = zb + tz * tt
        V2, F2 = K.sheet(G, 0.008)
        p.add((V2, F2), mat, bone="chest")
    if spikes is not None:
        shell = Offset(B.S.only(lambda b: part(b) in ("chest", "shoulder", "upper_arm")), off, [lambda P: P[:, 2] - B.neck_z()])
        for sg, S in ((1, "L"), (-1, "R")):
            for k in range(n_spikes):
                x = J[0] * (1.08 + 0.35 * k / max(1, n_spikes - 1))   # along the shoulder cap, clear of a hood's cowl
                b0 = shell.trace(np.array([sg * x, 0.02, J[2] - 0.05]), (0, 0, 1.0), 0.4)   # the shell's top
                d = unit((sg * (0.35 + 0.25 * k / max(1, n_spikes - 1)), 0.12, 1.0))
                L = spike * (1.0 - 0.25 * k / max(1, n_spikes - 1))
                pts = np.array([b0 - d * 0.01, b0 + d * L * 0.5, b0 + d * L])
                p.add(K.tube(pts, np.array([0.016, 0.009, 0.0012]), 8), spikes, bone=f"shoulder.{S}")
    return p.object(arm, sharp=45)
