"""Comparing partitions and covariates in run I."""

from __future__ import annotations

import itertools

import numpy as np

from .blocks import rank1_fit

N_MC = 20000
N_FE = 5000
SEED = 20261208


def paired_signflip(d: dict, w: dict, seed: int = SEED) -> dict:
    """Weighted sign-flip test of per-block differences (exact up to 16 blocks), two-sided, with the interval
    that inverts it for a constant shift."""
    keys = sorted(d)
    x = np.array([d[k] for k in keys], np.float64)
    wt = np.array([w[k] for k in keys], np.float64)
    n = len(x)
    if n == 0:
        return {"Delta": None, "p": None, "ci": None, "n_blocks": 0}
    if n <= 16:
        S = np.array(list(itertools.product((1.0, -1.0), repeat=n)))
    else:
        rng = np.random.default_rng(seed)
        S = np.vstack([np.ones((1, n)), rng.choice([-1.0, 1.0], size=(N_MC, n))])
    W = wt.sum()
    obs = float((wt * x).sum() / W)

    def p_at(shift: float) -> float:
        y = wt * (x - shift)
        st = S @ y / W
        return float(np.mean(np.abs(st) >= abs(y.sum() / W) - 1e-12))

    p = p_at(0.0)
    out = {
        "Delta": round(obs, 4),
        "p": round(p, 5),
        "n_blocks": n,
        "n_signs": int(len(S)),
        "per_block": {k: round(float(v), 4) for k, v in zip(keys, x)},
    }
    if 1 / len(S) > 0.05:
        return {**out, "ci": None}
    span = max(1.0, 4 * float(np.abs(x).max()))

    def edge(lo_in: float, hi_out: float) -> float:  # p > 0.05 at lo_in, <= 0.05 at hi_out
        for _ in range(60):
            mid = 0.5 * (lo_in + hi_out)
            if p_at(mid) > 0.05:
                lo_in = mid
            else:
                hi_out = mid
        return lo_in

    return {**out, "ci": [round(edge(obs, obs - span), 4), round(edge(obs, obs + span), 4)]}


def t_raw(M: np.ndarray) -> float:
    M = np.asarray(M, np.float64)
    k = len(M)
    return float((np.trace(M) - k * M.mean()) / (k - 1))


def d_raw(M: np.ndarray) -> float:
    """The determinant statistic of one block: mean over i < j of M_ii M_jj - M_ij M_ji."""
    M = np.asarray(M, np.float64)
    i, j = np.triu_indices(len(M), 1)
    return float(np.mean(M[i, i] * M[j, j] - M[i, j] * M[j, i]))


def d_norm(M: np.ndarray) -> float:
    """Per-block D over the block's mean off-diagonal cell (floored at 0.01): a level-normalised determinant."""
    M = np.asarray(M, np.float64)
    off = M[~np.eye(len(M), dtype=bool)].mean()
    return d_raw(M) / max(off, 0.01)


def floor_fit_k(mats: dict, min_k: int, iters: int = 300) -> dict:
    """Run H's common agreement floor (mu + r_b c_b' on the off-diagonal cells), on blocks with m >= min_k."""
    keys = [t for t, M in mats.items() if len(M) >= min_k]
    if not keys:
        return {"mu": None, "blocks": []}
    mu = 0.0
    for _ in range(iters):
        tot, n = 0.0, 0
        for t in keys:
            M = np.asarray(mats[t], np.float64)
            off = ~np.eye(len(M), dtype=bool)
            r, c = rank1_fit(M - mu, 50)
            tot += (M - np.outer(r, c))[off].sum()
            n += int(off.sum())
        mu_new = tot / n
        if abs(mu_new - mu) < 1e-9:
            mu = mu_new
            break
        mu = mu_new
    return {"mu": round(float(mu), 5), "blocks": keys}


def fe_home(ys: dict, covs: list, seed: int = SEED + 21) -> dict:
    """Home coefficient of a regression of the cells on [home, covariates] with row and column effects per block
    (each block's matrices double-centred), pooled over blocks; two-sided p by within-block relabelling of sets for
    the unadjusted coefficient, and by Freedman-Lane with covariates (the covariate-only model's residuals relabelled,
    its fit added back, refitted: plain relabelling is anti-conservative when home is collinear with a covariate)."""
    keys = sorted(ys)
    if not keys:
        return {"home_coef": None}

    def dc(M):
        M = np.asarray(M, np.float64)
        return M - M.mean(1, keepdims=True) - M.mean(0, keepdims=True) + M.mean()

    def coef(perms):
        Y, X = [], []
        for b, pm in zip(keys, perms):
            k = len(ys[b])
            Y.append(dc(np.asarray(ys[b])[:, pm]).ravel())
            X.append(
                np.stack([dc(np.eye(k))] + [dc(np.asarray(c[b])[:, pm]) for c in covs], -1).reshape(
                    k * k, -1
                )
            )
        Y, X = np.concatenate(Y), np.concatenate(X)
        return np.linalg.lstsq(X, Y, rcond=None)[0]

    ident = [np.arange(len(ys[b])) for b in keys]
    obs = coef(ident)
    rng = np.random.default_rng(seed)
    if not covs:  # plain relabelling (the unadjusted coefficient equals T)
        null = np.array([coef([rng.permutation(len(ys[b])) for b in keys])[0] for _ in range(N_FE)])
    else:  # Freedman-Lane: relabel the residuals of the covariate-only model, add back its fit, refit
        Yd = {b: dc(ys[b]) for b in keys}
        Xc = np.concatenate(
            [np.stack([dc(c[b]) for c in covs], -1).reshape(len(ys[b]) ** 2, -1) for b in keys]
        )
        gam = np.linalg.lstsq(Xc, np.concatenate([Yd[b].ravel() for b in keys]), rcond=None)[0]
        fit_b, res_b, off = {}, {}, 0
        for b in keys:
            k = len(ys[b])
            fit_b[b] = (Xc[off : off + k * k] @ gam).reshape(k, k)
            res_b[b] = Yd[b] - fit_b[b]
            off += k * k
        X_obs = np.concatenate(
            [
                np.stack([dc(np.eye(len(ys[b])))] + [dc(c[b]) for c in covs], -1).reshape(
                    len(ys[b]) ** 2, -1
                )
                for b in keys
            ]
        )
        null = np.empty(N_FE)
        for t_ in range(N_FE):
            Ystar = np.concatenate(
                [(fit_b[b] + dc(res_b[b][:, rng.permutation(len(ys[b]))])).ravel() for b in keys]
            )
            null[t_] = np.linalg.lstsq(X_obs, Ystar, rcond=None)[0][0]
    p = float((1 + np.sum(np.abs(null) >= abs(obs[0]) - 1e-12)) / (N_FE + 1))
    return {
        "home_coef": round(float(obs[0]), 4),
        "p_perm": round(p, 5),
        "cov_coefs": [round(float(c), 4) for c in obs[1:]],
        "n_permutations": N_FE + 1,
    }
