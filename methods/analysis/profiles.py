"""Shared-frame processing, prompt statistics and paired comparisons."""

from __future__ import annotations

import numpy as np


def process(plus: np.ndarray, minus: np.ndarray | None) -> np.ndarray:
    """Normalize the antisymmetric response of one unit."""
    x = plus.astype(np.float32)
    if minus is not None:
        x = 0.5 * (x - minus.astype(np.float32))
    x = x - x.mean(1, keepdims=True)
    return x / np.maximum(np.sqrt((x**2).mean(1, keepdims=True)), 1e-12)


def remove_generic(
    vecs: dict[str, np.ndarray], fit: list[str], k: int = 3
) -> dict[str, np.ndarray]:
    """Project the top-k principal directions of the fit bank's effects out of every effect."""
    f = np.stack([vecs[u].ravel() for u in fit if u in vecs]).astype(np.float64)
    _, _, vt = np.linalg.svd(f - f.mean(0), full_matrices=False)
    basis = vt[:k]
    out = {}
    for u, x in vecs.items():
        v = x.ravel().astype(np.float64)
        out[u] = (v - basis.T @ (basis @ v)).reshape(x.shape).astype(np.float32)
    return out


def z(x: np.ndarray) -> np.ndarray:
    """Centred, unit-norm float32 vector of all cells: dot products of two are Pearson correlations."""
    v = x.ravel().astype(np.float64)
    v = v - v.mean()
    return (v / max(np.linalg.norm(v), 1e-30)).astype(np.float32)


def residual_on(x: np.ndarray, regs: list[np.ndarray]) -> np.ndarray:
    if not regs:
        return x
    a = np.stack([r.ravel() for r in regs], 1).astype(np.float64)
    beta = np.linalg.lstsq(a, x.ravel().astype(np.float64), rcond=None)[0]
    return (x.ravel() - a @ beta).reshape(x.shape)


def sign_flip(s: np.ndarray, n: int = 20000, seed: int = 0) -> float:
    """One-sided p for mean(s) > 0 by random sign flips."""
    s = np.asarray(s, float)
    rng = np.random.default_rng(seed)
    flips = rng.choice([-1.0, 1.0], size=(n, len(s)))
    null = (flips * s).mean(1)
    return float((1 + (null >= s.mean()).sum()) / (1 + n))


def perm_two_sample(a: np.ndarray, b: np.ndarray, n: int = 20000, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    allv = np.r_[a, b]
    obs = abs(a.mean() - b.mean())
    cnt = 0
    for _ in range(n):
        p = rng.permutation(len(allv))
        cnt += abs(allv[p[: len(a)]].mean() - allv[p[len(a) :]].mean()) >= obs
    return float((1 + cnt) / (1 + n))


def spearman_perm(
    x: np.ndarray, y: np.ndarray, n: int = 20000, seed: int = 0
) -> tuple[float, float]:
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    rho = float(np.corrcoef(rx, ry)[0, 1])
    rng = np.random.default_rng(seed)
    null = np.array([np.corrcoef(rx, rng.permutation(ry))[0, 1] for _ in range(n)])
    return rho, float((1 + (null >= rho).sum()) / (1 + n))


def contrast_test(r: np.ndarray, n: int = 20000, seed: int = 0) -> dict:
    nn = len(r)
    off = ~np.eye(nn, dtype=bool)
    obs = np.diag(r).mean() - r[off].mean()
    rng = np.random.default_rng(seed)
    total = r.sum()
    null = np.empty(n)
    for i in range(n):
        p = rng.permutation(nn)
        d = r[np.arange(nn), p].sum()
        null[i] = d / nn - (total - d) / (nn * nn - nn)
    return {"contrast": float(obs), "p": float((1 + (null >= obs).sum()) / (1 + n))}


def holm(pvals: dict[str, float], alphas: dict[str, float]) -> dict[str, dict]:
    """Holm step-down with per-test alpha levels (each test's threshold is alpha / remaining)."""
    order = sorted(pvals, key=lambda k: pvals[k])
    out, stop = {}, False
    for i, k in enumerate(order):
        thr = alphas[k] / (len(order) - i)
        rej = (not stop) and pvals[k] <= thr
        stop = stop or not rej
        out[k] = {"p": pvals[k], "threshold": thr, "reject_null": bool(rej)}
    return out


def prompt_stats(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """[prompts, 6] sums (n, x, y, xx, yy, xy) per prompt, so a correlation under resampled prompt
    weights is a weighted sum of rows (two-level bootstrap)."""
    x, y = x.astype(np.float64), y.astype(np.float64)
    return np.stack(
        [
            np.full(len(x), x.shape[1], float),
            x.sum(1),
            y.sum(1),
            (x * x).sum(1),
            (y * y).sum(1),
            (x * y).sum(1),
        ],
        1,
    )


def weighted_corr(st: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Correlations from prompt_stats arrays [..., prompts, 6] under prompt weights w [prompts]."""
    t = np.tensordot(st, w, axes=([-2], [0]))  # [..., 6]
    n, sx, sy, sxx, syy, sxy = (t[..., i] for i in range(6))
    cov = sxy - sx * sy / n
    return cov / np.sqrt(np.maximum((sxx - sx**2 / n) * (syy - sy**2 / n), 1e-30))


def pair_scores(
    G: dict, L: dict, pairs: list[dict], hn: dict, lex_g: dict, lex_l: dict, lex_of: dict
) -> dict:
    """s, s_beyond and diagonal agreement per pair from processed effect dicts, plus per-prompt
    statistics of every (pair, partner or negative) comparison for the bootstrap."""
    zs = {}

    def zz(side, u, x):
        key = (side, u)
        if key not in zs:
            zs[key] = z(x)
        return zs[key]

    res = {"s": [], "s_beyond": [], "diag": [], "names": [], "baseline": None}
    present = [p["name"] for p in pairs if p["name"] in G and p["name"] in L]
    use_hn = all(h in L for n in present for h in hn.get(n, []))
    # hard negatives exist only in the primary cell; elsewhere the baseline is the other pairs' partners
    res["baseline"] = "hard_negatives" if use_hn else "other_pairs_partners"
    for p in pairs:
        g, partner = p["name"], p["name"]
        if g not in present:
            continue
        negs = hn.get(g, []) if use_hn else [n for n in present if n != g]
        zg, zl = zz("g", g, G[g]), zz("l", partner, L[partner])
        a_pair = float(zg @ zl)
        a_hn = [float(zg @ zz("l", h, L[h])) for h in negs]
        strings = lex_of.get(p["name"], [])
        rg = residual_on(G[g], [lex_g[s] for s in strings if s in lex_g])
        rl = residual_on(L[partner], [lex_l[s] for s in strings if s in lex_l])
        zrg, zrl = z(rg), z(rl)
        b_pair = float(zrg @ zrl)
        rh = [residual_on(L[h], [lex_l[s] for s in strings if s in lex_l]) for h in negs]
        b_hn = [float(zrg @ z(x)) for x in rh]
        res.setdefault("st", []).append(
            (
                prompt_stats(G[g], L[partner]),
                np.stack([prompt_stats(G[g], L[h]) for h in negs]),
                prompt_stats(rg, rl),
                np.stack([prompt_stats(rg, x) for x in rh]),
            )
        )
        res["names"].append(p["name"])
        res["diag"].append(a_pair)
        res["s"].append(a_pair - (np.mean(a_hn) if a_hn else 0.0))
        res["s_beyond"].append(b_pair - (np.mean(b_hn) if b_hn else 0.0))
    res["lexical_available"] = bool(lex_g) and bool(lex_l)
    return {k: (np.array(v) if k in ("s", "s_beyond", "diag") else v) for k, v in res.items()}


def bootstrap(st: list, n_boot: int, seed: int) -> dict:
    """Two-level bootstrap (pairs, then prompts) of mean s and mean s_beyond: 95% intervals."""
    rng = np.random.default_rng(seed)
    n_pairs, n_prompts = len(st), st[0][0].shape[0]
    means = np.empty((n_boot, 2))
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, n_prompts, n_prompts), minlength=n_prompts).astype(float)
        idx = rng.integers(0, n_pairs, n_pairs)
        s_ = [weighted_corr(st[i][0], w) - weighted_corr(st[i][1], w).mean() for i in idx]
        sb = [weighted_corr(st[i][2], w) - weighted_corr(st[i][3], w).mean() for i in idx]
        means[b] = np.mean(s_), np.mean(sb)
    lo, hi = np.quantile(means, [0.025, 0.975], axis=0)
    return {
        "mean_s_95ci": [float(lo[0]), float(hi[0])],
        "mean_s_beyond_95ci": [float(lo[1]), float(hi[1])],
    }
