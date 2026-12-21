"""Reassignment, multiplicative structure and rank diagnostics from run H."""

from __future__ import annotations

import itertools
import math

import numpy as np

DELTA = 0.03
N_MC = 20000
N_MULT = 5000
SEED = 20261207


def reading(iv: list | None, p: float, delta: float = DELTA) -> str:
    if iv is None:
        return "no interval"
    lo, hi = iv
    if lo > 0 and p < 0.05:
        return "lower above 0"
    if hi < 0 and p < 0.05:
        return "upper below 0"
    return f"{delta} or more excluded" if hi < delta else "unresolved"


def perm_test(mats: dict, seed: int = SEED) -> dict:
    """Home minus away T, within-token relabelling p (exact or Monte Carlo) and the constant-shift interval."""
    mats = {t: np.asarray(M, np.float64) for t, M in mats.items() if len(M) >= 2}
    if not mats:
        return {
            "T": None,
            "p_perm": None,
            "n_permutations": 0,
            "ci_constant_shift": None,
            "exact": None,
        }
    K = sum(len(M) - 1 for M in mats.values())
    exact = math.prod(math.factorial(len(M)) for M in mats.values()) <= 200_000
    rng = np.random.default_rng(seed)
    if exact:
        stat, shift = np.zeros(1), np.zeros(1)
        for M in mats.values():
            k = len(M)
            perms = np.array(list(itertools.permutations(range(k))))
            s = M[np.arange(k)[None, :], perms].sum(1) - k * M.mean()
            f = (perms == np.arange(k)[None, :]).sum(1) - 1
            stat, shift = (
                (stat[:, None] + s[None, :]).ravel(),
                (shift[:, None] + f[None, :]).ravel(),
            )
    else:
        stat, shift = np.zeros(N_MC + 1), np.zeros(N_MC + 1)
        for M in mats.values():
            k = len(M)
            perms = np.vstack([np.arange(k)[None, :], np.argsort(rng.random((N_MC, k)), 1)])
            stat += M[np.arange(k)[None, :], perms].sum(1) - k * M.mean()
            shift += (perms == np.arange(k)[None, :]).sum(1) - 1
    obs = stat[0] / K
    p = float(np.mean(np.abs(stat) >= abs(stat[0]) - 1e-12))
    out = {
        "T": round(float(obs), 4),
        "p_perm": round(p, 5),
        "n_permutations": int(len(stat)),
        "exact": exact,
    }
    if 1 / len(stat) > 0.05:
        return {**out, "ci_constant_shift": None}
    grid = np.linspace(obs - 2, obs + 2, 8001)
    keep = [
        d
        for d in grid
        if np.mean(np.abs(stat - d * shift) >= abs(stat[0] - d * shift[0]) - 1e-12) > 0.05
    ]
    if not keep:
        return {**out, "ci_constant_shift": None, "ci_note": "no shift accepted"}
    edge = min(keep) <= grid[0] or max(keep) >= grid[-1]
    return {
        **out,
        "ci_constant_shift": [round(float(min(keep)), 4), round(float(max(keep)), 4)],
        **({"ci_note": "interval reaches the grid edge (+-2)"} if edge else {}),
    }


def det_test(mats: dict, seed: int = SEED + 5) -> dict:
    """R1: the fit-free determinant statistic, per token the mean over i < j of M[i, i] M[j, j] - M[i, j] M[j, i]
    (zero in expectation when M is rank-1, i.e. under multiplicative main effects), tokens weighted by k - 1;
    within-token relabelling of sets (exact or Monte Carlo), two-sided."""
    mats = {t: np.asarray(M, np.float64) for t, M in mats.items() if len(M) >= 2}
    if not mats:
        return {"D": None, "p_perm": None, "n_permutations": 0, "per_token": {}}
    K = sum(len(M) - 1 for M in mats.values())
    exact = math.prod(math.factorial(len(M)) for M in mats.values()) <= 200_000
    rng = np.random.default_rng(seed)

    def per_perm(M, perms):
        k = len(M)
        X = M[np.arange(k)[None, :, None], perms[:, None, :]]  # X[n, i, j] = M[i, perms[n, j]]
        d = X[:, np.arange(k), np.arange(k)]
        iu = np.triu_indices(k, 1)
        return (d[:, iu[0]] * d[:, iu[1]] - X[:, iu[0], iu[1]] * X[:, iu[1], iu[0]]).mean(1)

    if exact:
        stat = np.zeros(1)
        for M in mats.values():
            k = len(M)
            s = (k - 1) * per_perm(M, np.array(list(itertools.permutations(range(k)))))
            stat = (stat[:, None] + s[None, :]).ravel()
    else:
        stat = np.zeros(N_MC + 1)
        for M in mats.values():
            k = len(M)
            perms = np.vstack([np.arange(k)[None, :], np.argsort(rng.random((N_MC, k)), 1)])
            stat += (k - 1) * per_perm(M, perms)
    stat /= K
    p = float(np.mean(np.abs(stat) >= abs(stat[0]) - 1e-15))
    return {
        "D": round(float(stat[0]), 6),
        "p_perm": round(p, 5),
        "n_permutations": int(len(stat)),
        "exact": exact,
        "per_token": {
            t: round(float(per_perm(M, np.arange(len(M))[None, :])[0]), 6) for t, M in mats.items()
        },
    }


def rank1_fit(M: np.ndarray, iters: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """r, c of a rank-1 fit r_i c_j to the off-diagonal cells (alternating least squares)."""
    k = len(M)
    off = ~np.eye(k, dtype=bool)
    r = np.where(off, M, 0).sum(1) / (k - 1)
    c = np.ones(k)
    for _ in range(iters):
        c = np.where(off, r[:, None] * M, 0).sum(0) / np.maximum(
            np.where(off, r[:, None] ** 2, 0).sum(0), 1e-12
        )
        r = np.where(off, c[None, :] * M, 0).sum(1) / np.maximum(
            np.where(off, c[None, :] ** 2, 0).sum(1), 1e-12
        )
    return r, c


def rank1_excess(M: np.ndarray, iters: int = 100) -> float:
    """Mean diagonal excess over a rank-1 fit r_i c_j to the off-diagonal cells."""
    r, c = rank1_fit(M, iters)
    return float(np.mean(np.diag(M) - r * c))


def floor_fit(mats: dict, iters: int = 300) -> dict:
    """A common agreement floor mu, from mu + r_t c_t' fitted jointly to the off-diagonal cells of the tokens with
    k >= 6 (one floor shared by those tokens); R1's null assumes multiplicative main effects through zero."""
    keys = [t for t, M in mats.items() if len(M) >= 6]
    if not keys:
        return {"mu": None, "tokens": []}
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
    return {"mu": round(float(mu), 5), "tokens": keys}


def mult_test(mats: dict, minus: dict | None = None, seed: int = SEED + 1) -> dict:
    """Weighted rank-1 diagonal excess (tokens with k >= 4); with `minus`, the excess of mats minus the excess of
    minus (the same column relabelling applied to both). Within-token column relabelling, the fits redone."""
    keys = [t for t, M in mats.items() if len(M) >= 4]  # k = 3 leaves the fit nearly unidentified
    if not keys:
        return {"excess": None, "p_perm": None, "n_permutations": 0, "per_token": {}}
    A = {t: np.asarray(mats[t], np.float64) for t in keys}
    Bm = {t: np.asarray(minus[t], np.float64) for t in keys} if minus is not None else None

    def ex(t, perm=None, iters=100):
        a = A[t] if perm is None else A[t][:, perm]
        v = rank1_excess(a, iters)
        if Bm is not None:
            v -= rank1_excess(Bm[t] if perm is None else Bm[t][:, perm], iters)
        return v

    rng = np.random.default_rng(seed)
    K = sum(len(A[t]) - 1 for t in keys)
    per = {t: ex(t) for t in keys}
    obs = sum((len(A[t]) - 1) * per[t] for t in keys) / K
    null = np.zeros(N_MULT)
    for t in keys:
        k = len(A[t])
        for i in range(N_MULT):
            null[i] += (k - 1) * ex(t, rng.permutation(k), iters=100)
    null /= K
    p = float((1 + np.sum(np.abs(null) >= abs(obs) - 1e-12)) / (N_MULT + 1))
    return {
        "excess": round(obs, 4),
        "p_perm": round(p, 5),
        "n_permutations": N_MULT + 1,
        "per_token": {t: round(v, 4) for t, v in per.items()},
    }


def sign_flip(values: np.ndarray, seed: int = SEED + 2) -> dict:
    v = np.asarray(values, np.float64)
    rng = np.random.default_rng(seed)
    flips = rng.choice([-1.0, 1.0], size=(N_MC, len(v)))
    null = (flips * v[None, :]).mean(1)
    p = float((1 + np.sum(np.abs(null) >= abs(v.mean()) - 1e-12)) / (N_MC + 1))
    half = 1.96 * v.std(ddof=1) / math.sqrt(len(v)) if len(v) > 1 else float("nan")
    return {
        "mean": round(float(v.mean()), 4),
        "p_sign_flip": round(p, 5),
        "n": int(len(v)),
        "n_positive": int((v > 0).sum()),
        "approx_ci": [round(float(v.mean() - half), 4), round(float(v.mean() + half), 4)],
    }


def detail(mats: dict) -> dict:
    """Per token T and p; per region the double-centred diagonal residual; leave-one-token-out range."""
    per_token = {t: perm_test({t: M}) for t, M in mats.items()}
    per_region = {}
    for t, M in mats.items():
        M = np.asarray(M, np.float64)
        R = M - M.mean(1, keepdims=True) - M.mean(0, keepdims=True) + M.mean()
        per_region[t] = [round(float(x), 4) for x in np.diag(R)]
    loo = (
        [perm_test({u: N for u, N in mats.items() if u != t})["T"] for t in mats]
        if len(mats) > 1
        else []
    )
    return {
        "per_token": per_token,
        "per_region_residual": per_region,
        "leave_one_token_out": [min(loo), max(loo)] if loo else None,
    }
