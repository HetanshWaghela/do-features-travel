"""Statistics for the signed cross-model identity test (numpy only).

Inputs are signed readouts (steer/signed_probe.py): for every intervention, a [P, S] array of
log-probability changes of the shared frame strings at the final prompt position. Nothing here fits
a rotation or a sign per pair, so an opposite effect scores negative.

The core questions, and the functions that answer them:

  Is a unit's effect matched by its intended partner more than by the other candidates?
      agreement_matrix -> correspondence_contrast, contrast_permutation_test, intended_ranks
  Is it better than random directions with the same effect size?
      reference_pvalues (null from the calibration bank of random directions)
  Does the instrument work at all? Within-model positives and checks:
      dose_linearity (full vs half dose), sign_symmetry (+alpha vs -alpha), discriminant_table
  Is agreement just generic responsiveness?
      residualize_on_baseline (per-prompt regression on the model's own baseline log-probabilities)
      GenericModes (string-space modes shared by reference directions, fit on one bank, checked on another)
  Does it hold beyond one slice of prompts?
      group_contrasts (per held-out domain or source)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def row_center(effects: np.ndarray) -> np.ndarray:
    """Subtract each prompt's mean over frame strings.

    A log-probability change is a logit change minus a per-prompt normalization shift that is the same
    for every string; centering removes that shift.
    """
    e = np.asarray(effects, dtype=np.float64)
    return e - e.mean(axis=-1, keepdims=True)


def residualize_on_baseline(
    effects: np.ndarray, baseline: np.ndarray, degree: int = 1
) -> np.ndarray:
    """Remove the part of each prompt's effect that is a polynomial in that model's baseline log-probs.

    Generic perturbations tend to flatten the next-token distribution (likely strings lose, unlikely
    strings gain). Two good language models have correlated baselines on the same prompts, so
    flattening alone would make any pair of interventions agree across models. This removes it per
    prompt, with no fitting across prompts or interventions.

    effects: [..., P, S]; baseline: [P, S]. Returns residuals with the same shape as effects.
    """
    e = np.asarray(effects, dtype=np.float64)
    b = np.asarray(baseline, dtype=np.float64)
    if e.shape[-2:] != b.shape:
        raise ValueError(f"effects {e.shape} and baseline {b.shape} disagree on [P, S]")
    bz = (b - b.mean(-1, keepdims=True)) / np.maximum(b.std(-1, keepdims=True), 1e-12)
    design = np.stack(
        [np.ones_like(bz)] + [bz**k for k in range(1, degree + 1)], axis=-1
    )  # [P, S, d]
    q, _ = np.linalg.qr(design)  # orthonormal basis per prompt, [P, S, d]
    coef = np.einsum("...ps,psd->...pd", e, q)
    return e - np.einsum("...pd,psd->...ps", coef, q)


@dataclass
class GenericModes:
    """String-space response modes shared by reference interventions.

    Fit on one bank of random directions and on training prompts; then validated on a different bank
    and held-out prompts (energy_removed) before being removed from unit effects.
    """

    basis: np.ndarray  # [S, k], orthonormal columns

    @classmethod
    def fit(
        cls, reference_effects: np.ndarray, prompts: np.ndarray | None, k: int
    ) -> "GenericModes":
        e = np.asarray(reference_effects, dtype=np.float64)  # [n_ref, P, S]
        if prompts is not None:
            e = e[:, prompts]
        rows = e.reshape(-1, e.shape[-1])
        _, _, vt = np.linalg.svd(rows, full_matrices=False)
        return cls(basis=vt[:k].T.copy())

    def remove(self, effects: np.ndarray) -> np.ndarray:
        e = np.asarray(effects, dtype=np.float64)
        return e - (e @ self.basis) @ self.basis.T

    def energy_removed(self, effects: np.ndarray) -> float:
        e = np.asarray(effects, dtype=np.float64)
        return float(((e @ self.basis) ** 2).sum() / max((e**2).sum(), 1e-300))


def agreement_matrix(
    effects_a: np.ndarray, effects_b: np.ndarray, prompts: np.ndarray | None = None, chunk: int = 64
) -> np.ndarray:
    """Pearson correlation between every A effect and every B effect over (prompt, string) cells.

    effects_a: [nA, P, S]; effects_b: [nB, P, S] on the same prompts and frame. Returns [nA, nB].
    Accumulates over prompt chunks so memory stays at O((nA + nB) * chunk * S).
    """
    ea, eb = np.asarray(effects_a), np.asarray(effects_b)
    if ea.shape[1:] != eb.shape[1:]:
        raise ValueError(f"A {ea.shape} and B {eb.shape} must share [P, S]")
    idx = np.arange(ea.shape[1]) if prompts is None else np.asarray(prompts)
    n_cells = len(idx) * ea.shape[2]

    def moments(e):
        s1 = np.zeros(e.shape[0])
        s2 = np.zeros(e.shape[0])
        for c in range(0, len(idx), chunk):
            block = e[:, idx[c : c + chunk]].astype(np.float64).reshape(e.shape[0], -1)
            s1 += block.sum(1)
            s2 += (block**2).sum(1)
        mean = s1 / n_cells
        return mean, np.sqrt(np.maximum(s2 - n_cells * mean**2, 1e-300))

    ma, na = moments(ea)
    mb, nb = moments(eb)
    cross = np.zeros((ea.shape[0], eb.shape[0]))
    for c in range(0, len(idx), chunk):
        ba = ea[:, idx[c : c + chunk]].astype(np.float64).reshape(ea.shape[0], -1)
        bb = eb[:, idx[c : c + chunk]].astype(np.float64).reshape(eb.shape[0], -1)
        cross += ba @ bb.T
    cov = cross - n_cells * np.outer(ma, mb)
    return cov / np.outer(na, nb)


def correspondence_contrast(r: np.ndarray) -> float:
    """Mean agreement of intended pairs (the diagonal) minus mean agreement of all other pairs."""
    r = np.asarray(r, dtype=np.float64)
    if r.shape[0] != r.shape[1] or r.shape[0] < 2:
        raise ValueError(
            "need a square matrix with at least 2 units; row i's intended partner is column i"
        )
    off = ~np.eye(len(r), dtype=bool)
    return float(np.diag(r).mean() - r[off].mean())


def contrast_permutation_test(r: np.ndarray, n_perm: int = 10000, seed: int = 0) -> dict:
    """Exact-style test that the intended pairing beats re-pairings of the same units.

    Null: the correspondence is arbitrary, so permuting B's labels is exchangeable. Generic agreement
    shared by all pairs cancels, because it lifts the diagonal and the off-diagonal alike.
    p = (1 + #{T_perm >= T_obs}) / (1 + n_perm).
    """
    r = np.asarray(r, dtype=np.float64)
    t_obs = correspondence_contrast(r)
    rng = np.random.default_rng(seed)
    n = len(r)
    total = r.sum()
    null = np.empty(n_perm)
    for i in range(n_perm):
        perm = rng.permutation(n)
        diag = r[np.arange(n), perm].sum()
        null[i] = diag / n - (total - diag) / (n * n - n)
    return {
        "contrast": t_obs,
        "p_value": float((1 + (null >= t_obs).sum()) / (1 + n_perm)),
        "null_mean": float(null.mean()),
        "null_sd": float(null.std()),
    }


def intended_ranks(r: np.ndarray) -> np.ndarray:
    """Rank of the intended partner within each row (1 = the intended partner agrees most)."""
    r = np.asarray(r, dtype=np.float64)
    return np.array([1 + int((np.delete(r[i], i) > r[i, i]).sum()) for i in range(len(r))])


def empirical_pvalue(stat: float, null: np.ndarray) -> float:
    """(1 + #{null >= stat}) / (1 + n). Valid when the null draws are exchangeable with the statistic."""
    null = np.asarray(null, dtype=np.float64).ravel()
    return float((1 + (null >= stat).sum()) / (1 + len(null)))


def reference_pvalues(intended: np.ndarray, reference_cross: np.ndarray) -> np.ndarray:
    """Per-unit p-values of intended-pair agreement against random-direction pairs across models.

    reference_cross: agreements between independent random directions in A and B (calibration bank),
    each calibrated to the same KL target as the units. Answers "no better than a random direction of
    the same effect size". With m references the smallest attainable p is 1/(m+1).
    """
    return np.array(
        [empirical_pvalue(x, reference_cross) for x in np.asarray(intended, float).ravel()]
    )


def dose_linearity(full: np.ndarray, half: np.ndarray, tol: float = 0.2) -> dict:
    """Is the full-dose effect about twice the half-dose effect? (Near-linear regime check.)

    full, half: [P, S] for one intervention. Reports the fraction of prompts whose relative error
    |full - 2*half| / |full| is within `tol`, the least-squares slope of full on half, and their
    correlation.
    """
    f = np.asarray(full, np.float64)
    h = np.asarray(half, np.float64)
    rel = np.linalg.norm(f - 2 * h, axis=-1) / np.maximum(np.linalg.norm(f, axis=-1), 1e-12)
    slope = float((f * h).sum() / max((h * h).sum(), 1e-300))
    corr = float(np.corrcoef(f.ravel(), h.ravel())[0, 1])
    return {
        "frac_within_tol": float((rel <= tol).mean()),
        "median_rel_error": float(np.median(rel)),
        "slope": slope,
        "corr": corr,
    }


def sign_symmetry(plus: np.ndarray, minus: np.ndarray) -> float:
    """Correlation of the +alpha effect with the negated -alpha effect (1.0 in the linear regime)."""
    return float(
        np.corrcoef(np.asarray(plus, np.float64).ravel(), -np.asarray(minus, np.float64).ravel())[
            0, 1
        ]
    )


def discriminant_table(
    r_cross: np.ndarray,
    r_within_a: np.ndarray | None = None,
    r_within_b: np.ndarray | None = None,
    names: list[str] | None = None,
) -> list[dict]:
    """Multitrait-multimethod style table (Campbell and Fiske 1959), one row per unit.

    within_a / within_b: the same unit measured a second way in one model (for example full vs half
    dose), the reliability ceiling. cross_intended: agreement with the intended partner across models.
    cross_others_median: agreement with every other candidate. A shared trait needs
    cross_intended > cross_others_median, with reliable within-model measurements.
    """
    r = np.asarray(r_cross, np.float64)
    ranks = intended_ranks(r)
    rows = []
    for i in range(len(r)):
        rows.append(
            {
                "unit": names[i] if names else i,
                "within_a": float(np.diag(r_within_a)[i]) if r_within_a is not None else None,
                "within_b": float(np.diag(r_within_b)[i]) if r_within_b is not None else None,
                "cross_intended": float(r[i, i]),
                "cross_others_median": float(np.median(np.delete(r[i], i))),
                "rank_of_intended": int(ranks[i]),
            }
        )
    return rows


def group_contrasts(
    effects_a: np.ndarray,
    effects_b: np.ndarray,
    groups: np.ndarray,
    n_perm: int = 2000,
    seed: int = 0,
) -> dict:
    """Correspondence contrast and permutation p-value within each prompt group (e.g. each domain).

    A contrast that holds in every held-out domain is not riding on one slice of the prompt bank.
    """
    groups = np.asarray(groups)
    out = {}
    for g in sorted(set(groups.tolist())):
        idx = np.where(groups == g)[0]
        r = agreement_matrix(effects_a, effects_b, idx)
        out[g] = {
            "n_prompts": int(len(idx)),
            **contrast_permutation_test(r, n_perm=n_perm, seed=seed),
        }
    return out
