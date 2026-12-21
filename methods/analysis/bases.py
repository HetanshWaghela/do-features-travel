"""Position residualization, paired axes, and basis checks."""

from __future__ import annotations

import numpy as np


def group_residual(x: np.ndarray, groups: np.ndarray) -> np.ndarray:
    _, inv = np.unique(groups, return_inverse=True)
    cnt = np.bincount(inv).astype(np.float64)
    out = x.copy()
    for d in range(x.shape[1]):
        out[:, d] -= (np.bincount(inv, weights=x[:, d]) / cnt)[inv]
    return out


def residualize(x: np.ndarray, tok: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """Remove per-token means, then a quadratic in log word position."""
    r = group_residual(x, tok)
    lp = np.log1p(pos)
    d = np.c_[np.ones(len(lp)), lp, lp**2]
    return r - d @ np.linalg.lstsq(d, r, rcond=None)[0]


def cca(x: np.ndarray, y: np.ndarray, k: int, lam: float = 1e-3):
    """Ridge CCA: weights A [dx, k], B [dy, k] giving unit-variance variates, and correlations."""

    def inv_sqrt(c):
        e, v = np.linalg.eigh(c)
        return v @ np.diag(np.maximum(e, 1e-12) ** -0.5) @ v.T

    xc, yc = x - x.mean(0), y - y.mean(0)
    n = len(x)
    cx = xc.T @ xc / (n - 1) + lam * np.eye(x.shape[1])
    cy = yc.T @ yc / (n - 1) + lam * np.eye(y.shape[1])
    wx, wy = inv_sqrt(cx), inv_sqrt(cy)
    u, s, vt = np.linalg.svd(wx @ (xc.T @ yc / (n - 1)) @ wy)
    return wx @ u[:, :k], wy @ vt.T[:, :k], s[:k]


def heldout_cca(x, y, fit, test, k: int) -> np.ndarray:
    a, b, _ = cca(x[fit], y[fit], k)
    mx, my = x[fit].mean(0), y[fit].mean(0)
    u, v = (x[test] - mx) @ a, (y[test] - my) @ b
    return np.array([np.corrcoef(u[:, i], v[:, i])[0, 1] for i in range(k)])


def unit_variates(x: np.ndarray, y: np.ndarray, k: int = 3):
    a, b, s = cca(x, y, k)
    ug, ul = (x - x.mean(0)) @ a, (y - y.mean(0)) @ b
    return ug / ug.std(0, ddof=1), ul / ul.std(0, ddof=1), s


def heldout(xg, xl, prompt) -> np.ndarray:
    """Split-half held-out canonical correlations (even/odd prompts, both ways, averaged)."""
    out = []
    for fit in (prompt % 2 == 0, prompt % 2 == 1):
        a, b, _ = cca(xg[fit], xl[fit], 3)
        u, v = (xg[~fit] - xg[fit].mean(0)) @ a, (xl[~fit] - xl[fit].mean(0)) @ b
        out.append([np.corrcoef(u[:, i], v[:, i])[0, 1] for i in range(3)])
    return np.mean(out, 0)


def pca_basis(
    h: np.ndarray, tid: np.ndarray, pos: np.ndarray, q: int = 10
) -> tuple[np.ndarray, float]:
    r = residualize(h, tid, pos)
    r -= r.mean(0)
    _, s, vt = np.linalg.svd(r, full_matrices=False)
    return vt[:q].T, float((s[:q] ** 2).sum() / (s**2).sum())


def adj_r2(u: np.ndarray, groups: np.ndarray) -> float:
    """Adjusted share of u's variance explained by group identity (e.g. the previous word)."""
    _, inv = np.unique(groups, return_inverse=True)
    g = inv.max() + 1
    n = len(u)
    if g >= n - 1:
        return float("nan")
    means = np.bincount(inv, weights=u) / np.bincount(inv)
    ss_tot = ((u - u.mean()) ** 2).sum()
    r2 = 1 - ((u - means[inv]) ** 2).sum() / ss_tot
    return round(float(max(0.0, 1 - (1 - r2) * (n - 1) / (n - g))), 4)
