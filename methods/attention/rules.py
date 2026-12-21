"""Pure geometry, calibration rules, order statistics and precommitted gate. No inference."""

import itertools

import numpy as np

from .storage import require

HEADS = (1, 3)
ROTS = tuple("rot%d" % j for j in range(7))
POLICIES = ("proposed", "fixed", "direct", "native", *ROTS)
STD = ("proposed", "fixed", "rotated", "one", "direct", "native")
R = np.array([1.0, 1.0])
V = np.array([1.0, -1.0])
EYES = np.eye(2)
QUAD = np.array([R, -R, V, -V])[:, :, None]
PAIRS = tuple(itertools.combinations(range(4), 2))
PERM = np.array(list(itertools.permutations(range(4))))


def opt(G):
    G = np.asarray(G, dtype=float)
    require(G.shape == (2, 2) and np.isfinite(G).all(), "response matrix")
    cand = [(1, np.array(v, dtype=float)) for v in [(0, 0), (1, 1), (-1, -1), (-1, 1), (1, -1)]]
    a, b = G.sum(0)
    if max(abs(a), abs(b)) > 0:
        v = np.array([b, -a]) / max(abs(a), abs(b))
        cand.extend([(0, v), (0, -v)])
    choices = []
    for t, z in cand:
        x, y = G @ z
        choices.append((float(min(x, -y)), t, float(abs(x + y)), float(z @ z), tuple(z)))
    best = max(row[0] for row in choices)
    rec = min((r for r in choices if r[0] >= best - 1e-12), key=lambda row: row[1:])
    u = np.asarray(rec[-1])
    if G.min() > 0:
        closed = abs(G[0, 0] * G[1, 1] - G[1, 0] * G[0, 1]) / max(a, b)
        require(abs(best - closed) < 1e-10, "positive closed form")
    return u, best


def orient(v, g):
    return (v, g) if g[0] >= g[1] else (-v, -g)


def second(g):
    return np.array([0.5, -1.0]) if sum(g) > 0 else np.array([1.0, -0.5])


def mixed(g0, g1, v1):
    v0 = V
    h0, h1 = sum(g0), sum(g1)
    if h0 == 0:
        return orient(v0, g0)[0], "first zero"
    if h0 * h1 <= 0:
        t = h0 / (h0 - h1)
        return orient((1 - t) * v0 + t * v1, (1 - t) * g0 + t * g1)[0], "bracket"
    u0, p0 = orient(v0, g0)
    u1, p1 = orient(v1, g1)
    if min(p0[0], -p0[1]) >= min(p1[0], -p1[1]):
        return u0, "first better"
    return u1, "second better"


def rotated(W, centers, bothrows, index):
    a, b = W[0] + W[1], W[0] - W[1]
    S = np.vstack([a, np.ones(128), bothrows, centers.reshape(-1, 128)])
    _, d, t = np.linalg.svd(S, full_matrices=False)
    T = t[d > d[0] * 1e-10]

    def proj(z):
        return T.T @ (T @ z)

    bp = proj(b)
    length = np.linalg.norm(b - bp)
    result = {}
    err = 0.0
    for j, name in enumerate(ROTS):
        rng = np.random.Generator(np.random.PCG64(6202600 + 100 * index + j))
        z = rng.standard_normal(128)
        z = z - proj(z)
        if np.linalg.norm(z) < 1e-10:
            for y in np.eye(128):
                z = y - proj(y)
                if np.linalg.norm(z) > 1e-10:
                    break
        alt = bp + length * z / np.linalg.norm(z) if length else b
        new = np.array([(a + alt) / 2, (a - alt) / 2])
        for old, val in ((W @ W.T, new @ new.T), (W @ S.T, new @ S.T), (a, new.sum(0))):
            err = max(err, float(np.max(np.abs(old - val) / np.maximum(1, np.abs(old)))))
        result[name] = new
    return result, dict(
        rank=len(T), singular=d.tolist(), free_norm=float(length), rotation_error=err
    )


def dimensions(W, centers):
    norms = np.linalg.norm(W, axis=1)
    limit = 1.0e-8 * max(1.0, float(np.linalg.norm(centers, axis=-1).max()))
    sine = (
        0.0 if norms.min() == 0 else np.sqrt(max(0.0, 1.0 - ((W[0] @ W[1]) / np.prod(norms)) ** 2))
    )
    return dict(axis_lengths=norms.tolist(), minimum=limit, sine=float(sine))


def strategy(G, W, geometry, feasible):
    u, m = opt(G)
    reason = ""
    if not feasible:
        reason = "mass or slot difference"
    elif min(geometry["axis_lengths"]) <= geometry["minimum"]:
        reason = "small axis"
    elif geometry["sine"] < 0.1:
        reason = "collinear"
    elif m <= 1e-6:
        reason = "calibration"
    elif not np.linalg.norm(u @ W):
        reason = "zero edit"
    return dict(
        u=(u if not reason else np.zeros(2)).tolist(),
        reason=reason,
        matrix=G.tolist(),
        optimum=m,
        raw=u.tolist(),
    )


def scores(Y):
    """Rows r+, r-, u+, u-, neutral. Columns A,C. Last axis live,fixed."""
    a = np.asarray(Y)
    require(a.shape == (5, 2, 2), "paired endpoints")
    g = (a[[0, 2]] - a[[1, 3]]) * 0.5
    dirs = g * np.array([R, V])[:, :, None]
    shift = 0.5 * (a[[0, 2]] + a[[1, 3]]) - a[4]
    t = dirs.min(axis=(0, 1))
    q = ((a[:4] - a[4]) * QUAD).min(axis=(0, 1)) / 2
    require(
        np.max(np.abs(q - 0.5 * (dirs - np.abs(shift)).min((0, 1)))) < 1.0e-11, "midpoint identity"
    )
    return dict(
        T=float(t.min()),
        Q=float(q.min()),
        T_each=t.tolist(),
        Q_each=q.tolist(),
        half=g.tolist(),
        midpoint=shift.tolist(),
        anchor=float(g[0].min()),
    )


def ranking(y):
    """Exact monotone W and five-point one-turn uniform error on one readout."""
    A = np.asarray(y)
    dif = (A[:, None, :] - A[None, :, :]) / 2
    al = np.min(dif, axis=2).max()
    op = np.min(dif * V, axis=2).max()
    if len(A) == 5:
        sep = (dif[:, :, None, :] * QUAD[..., 0]).min(-1)
        turn = sep.max(0).min(1).max()
    else:
        require(len(A) == 4, "ranking size")
        turn = 0.0
    return float(min(al, op)), float(turn)


def onehead(y):
    """One head, four ordered versions and their own b. Require a shared assignment on both scales."""
    y = np.asarray(y)
    pairs = []
    for i, j in PAIRS:
        d = (y[i] - y[j]) / 2
        pairs.append(
            [max(float(np.min(d * s)), float(np.min(-d * s))) for s in (R[:, None], V[:, None])]
        )
    t, ii, jj = max(
        (min(pairs[i][0], pairs[j][1]), i, j) for i in range(6) for j in range(6) if i != j
    )
    e = ((y[PERM] - y[4]) * QUAD).min(axis=(1, 2, 3)) / 2
    return dict(
        T=float(t),
        Q=float(e.max()),
        pairs=[list(PAIRS[ii]), list(PAIRS[jj])],
        permutation=PERM[e.argmax()].tolist(),
        each=[ranking(y[:, :, k]) for k in range(2)],
    )


def gate(group_matrix):
    v = np.asarray(group_matrix, dtype=float)
    require(v.ndim == 2 and v.shape[1] == 6, "rate columns")
    p, f, r, o, b, n = v.mean(0)
    m = np.array([p - 0.20, p - f - 0.10, p - r - 0.10, p - o - 0.05, p - b + 0.05, p - n + 0.05])
    return dict(
        rate=dict(zip(STD, v.mean(0).tolist())),
        margin=dict(zip(STD, m.tolist())),
        score=float(m.min()),
        eligible_groups=int(np.count_nonzero(v[:, 0] >= 2 / 12 - 1e-15)),
        rate_pass=bool(m.min() >= -1e-14),
    )
