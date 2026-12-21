"""Within-token reassignments from run G."""

from __future__ import annotations

import itertools

import numpy as np


def interaction_test(mats: dict) -> dict:
    """Home minus away T (tokens weighted by k - 1), exact within-token permutation p, and the constant-shift
    interval: H0(d) shifts the diagonal by d, so subtracting d from the diagonal must leave no interaction."""
    per = []
    for M in mats.values():
        k = M.shape[0]
        perms = np.array(list(itertools.permutations(range(k))))
        diag = M[np.arange(k)[None, :], perms].sum(1)
        fix = (perms == np.arange(k)[None, :]).sum(1)
        per.append((diag - k * M.mean(), fix - 1, k))
    K = sum(k - 1 for _, _, k in per)
    stat, shift = np.zeros(1), np.zeros(1)
    for s, f, _ in per:
        stat = (stat[:, None] + s[None, :]).ravel()
        shift = (shift[:, None] + f[None, :]).ravel()
    obs = stat[0] / K  # the identity permutation comes first in every token's list
    p = float(np.mean(np.abs(stat) >= abs(stat[0]) - 1e-12))
    if 1 / len(stat) > 0.05:  # too few relabellings to reject anything at 0.05: no interval
        return {
            "T": round(float(obs), 4),
            "p_perm": round(p, 5),
            "n_permutations": len(stat),
            "ci_constant_shift": None,
        }
    keep = [
        d
        for d in np.linspace(obs - 2, obs + 2, 8001)
        if np.mean(np.abs(stat - d * shift) >= abs(stat[0] - d * shift[0]) - 1e-12) > 0.05
    ]
    if not keep or min(keep) <= obs - 2 or max(keep) >= obs + 2:
        raise RuntimeError("test-inversion interval reaches the grid edge")
    return {
        "T": round(float(obs), 4),
        "p_perm": round(p, 5),
        "n_permutations": len(stat),
        "ci_constant_shift": [round(float(min(keep)), 4), round(float(max(keep)), 4)],
    }


def region_detail(mats: dict, cross: dict) -> dict:
    """Per token T and p, per-region double-centred diagonal residuals, and the leave-one-region-out range."""
    out = {"per_token": {t: interaction_test({t: M}) for t, M in mats.items()}, "per_region": {}}
    for t, M in mats.items():
        r = M - M.mean(1, keepdims=True) - M.mean(0, keepdims=True) + M.mean()
        for i, p in enumerate(cross[t]):
            out["per_region"][p] = {
                "residual": round(float(r[i, i]), 4),
                "row_home_minus_away": round(float(M[i, i] - np.delete(M[i], i).mean()), 4),
                "col_home_minus_away": round(float(M[i, i] - np.delete(M[:, i], i).mean()), 4),
            }
    loo = []
    for t, M in mats.items():
        if M.shape[0] < 3:
            continue
        for i in range(M.shape[0]):
            loo.append(interaction_test({**mats, t: np.delete(np.delete(M, i, 0), i, 1)})["T"])
    out["leave_one_region_out"] = [min(loo), max(loo)] if loo else None
    return out
