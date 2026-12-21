"""Fit canonical variates to reduced logit changes, then score held-out prompts.

Full and random-direction views can give high correlations. The score does not
identify the feature. All evaluation prompts enter the computation. The input
logits already include any final soft cap used by the model."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import torch

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Delta accumulation
# ---------------------------------------------------------------------------


@dataclass
class DeltaAccumulator:
    """Collects per-prompt final-position logit deltas for one (feature, condition).

    Backed by a preallocated np.float16 array [n_prompts, vocab]. Callers route
    batches of (prompt_indices, deltas) into the right rows as forward passes
    complete; no ordering requirement on calls to `add`.
    """

    n_prompts: int
    vocab: int
    _matrix: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._matrix = np.zeros((self.n_prompts, self.vocab), dtype=np.float16)

    def add(self, prompt_indices: np.ndarray, deltas: np.ndarray) -> None:
        """Write `deltas` [len(prompt_indices), vocab] into the accumulator rows."""
        prompt_indices = np.asarray(prompt_indices)
        deltas = np.asarray(deltas, dtype=np.float16)
        if deltas.ndim == 1:
            deltas = deltas[None, :]
        self._matrix[prompt_indices] = deltas

    def matrix(self) -> np.ndarray:
        """Return the accumulated [n_prompts, vocab] fp16 matrix."""
        return self._matrix


# ---------------------------------------------------------------------------
# Prompt split
# ---------------------------------------------------------------------------


def make_split(n_prompts: int, train_frac: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic shuffled train/test index split. Same for all features."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_prompts)
    n_train = int(round(n_prompts * train_frac))
    train_idx = perm[:n_train]
    test_idx = perm[n_train:]
    return train_idx, test_idx


# ---------------------------------------------------------------------------
# Leakage-safe SVD reduction
# ---------------------------------------------------------------------------


def svd_reduce(
    deltas: np.ndarray,
    train_idx: np.ndarray,
    rank: int,
    device: str = "cpu",
) -> dict:
    """Learn the center and singular vectors on training rows, then project all rows.

    Returns {"scores": [n_prompts, rank] float32, "singular_values": [rank] float32,
             "train_col_mean_norm": float}.

    The economy SVD supplies a common ordering of components. Use a prefix
    of the returned columns to compare smaller ranks in the same basis.
    """
    deltas = np.asarray(deltas, dtype=np.float32)
    train_idx = np.asarray(train_idx)

    train_rows = deltas[train_idx]
    col_mean = train_rows.mean(axis=0)
    centered_all = deltas - col_mean
    centered_train = centered_all[train_idx]

    x_train = torch.from_numpy(centered_train).to(device=device, dtype=torch.float32)
    max_rank = min(x_train.shape[0], x_train.shape[1])
    eff_rank = min(rank, max_rank)

    _, s, vh = torch.linalg.svd(x_train, full_matrices=False)
    v = vh.T[:, :eff_rank]  # [vocab, eff_rank], train basis
    s = s[:eff_rank]

    x_all = torch.from_numpy(centered_all).to(device=device, dtype=torch.float32)
    scores = x_all @ v  # [n_prompts, eff_rank], leakage-safe: basis is train-only

    if eff_rank < rank:
        pad = rank - eff_rank
        logger.warning(
            "svd_reduce: requested rank=%d exceeds max_rank=%d (train_rows=%d, "
            "vocab=%d); padding %d columns with zeros",
            rank,
            max_rank,
            x_train.shape[0],
            x_train.shape[1],
            pad,
        )
        scores = torch.cat([scores, torch.zeros(scores.shape[0], pad, device=scores.device)], dim=1)
        s = torch.cat([s, torch.zeros(pad, device=s.device)])

    return {
        "scores": scores.cpu().numpy().astype(np.float32),
        "singular_values": s.cpu().numpy().astype(np.float32),
        "train_col_mean_norm": float(np.linalg.norm(col_mean)),
    }


# ---------------------------------------------------------------------------
# Closed-form CCA
# ---------------------------------------------------------------------------


def _inv_sqrt(mat: np.ndarray) -> np.ndarray:
    """Symmetric positive-(semi)definite matrix inverse square root via eigh."""
    eigvals, eigvecs = np.linalg.eigh(mat)
    eigvals = np.clip(eigvals, 1e-12, None)
    inv_sqrt_vals = 1.0 / np.sqrt(eigvals)
    return (eigvecs * inv_sqrt_vals) @ eigvecs.T


def fit_cca(x_train: np.ndarray, y_train: np.ndarray, ridge_frac: float = 1e-3) -> dict:
    """Solve ridge-regularized CCA by whitening and singular value decomposition.

    Sxx = X.T@X/n + lam*I, Syy = Y.T@Y/n + lam*I, Sxy = X.T@Y/n, with
    lam = ridge_frac * mean(diag) of the respective covariance. M =
    Sxx^{-1/2} @ Sxy @ Syy^{-1/2} via eigh-based inverse square roots.
    SVD(M) = U diag(rho) V.T. Wx = Sxx^{-1/2} U, Wy = Syy^{-1/2} V.

    Returns {"wx", "wy", "rho_train", "pwcca_weights"}.
    """
    x_train = np.asarray(x_train, dtype=np.float32)
    y_train = np.asarray(y_train, dtype=np.float32)
    n = x_train.shape[0]

    sxx = (x_train.T @ x_train / n).astype(np.float32)
    syy = (y_train.T @ y_train / n).astype(np.float32)
    sxy = (x_train.T @ y_train / n).astype(np.float32)

    lam_x = ridge_frac * float(np.mean(np.diag(sxx)))
    lam_y = ridge_frac * float(np.mean(np.diag(syy)))
    sxx = sxx + lam_x * np.eye(sxx.shape[0], dtype=np.float32)
    syy = syy + lam_y * np.eye(syy.shape[0], dtype=np.float32)

    sxx_inv_sqrt = _inv_sqrt(sxx)
    syy_inv_sqrt = _inv_sqrt(syy)

    m = sxx_inv_sqrt @ sxy @ syy_inv_sqrt
    u, rho, vt = np.linalg.svd(m, full_matrices=False)
    v = vt.T

    wx = (sxx_inv_sqrt @ u).astype(np.float32)
    wy = (syy_inv_sqrt @ v).astype(np.float32)

    # PWCCA weights: alpha_k = sum_j |(X_train.T @ a_k)_j|, a_k = normalized
    # k-th train canonical variate of X. Normalize alpha to sum to 1.
    x_canon = x_train @ wx  # [n, k], unnormalized canonical variates
    norms = np.linalg.norm(x_canon, axis=0)
    norms_safe = np.where(norms < 1e-12, 1.0, norms)
    a = x_canon / norms_safe  # normalized canonical variates [n, k]
    weights_raw = np.abs(x_train.T @ a).sum(axis=0)  # [k]
    total = float(weights_raw.sum())
    if total > 1e-12:
        pwcca_weights = (weights_raw / total).astype(np.float32)
    else:
        pwcca_weights = np.full(len(weights_raw), 1.0 / max(len(weights_raw), 1), dtype=np.float32)

    return {
        "wx": wx,
        "wy": wy,
        "rho_train": rho.astype(np.float32),
        "pwcca_weights": pwcca_weights,
    }


# ---------------------------------------------------------------------------
# Held-out scoring
# ---------------------------------------------------------------------------


def heldout_cca_score(
    x: np.ndarray,
    y: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    ridge_frac: float = 1e-3,
) -> dict:
    """Fit CCA on train rows, score on held-out test rows.

    Test rows are centered with TRAIN means (leakage-safe), projected through the
    train-fit canonical weights, and scored via Pearson correlation per component.
    PRIMARY statistic is rho1 (first held-out canonical correlation). SECONDARY is
    the PWCCA-weighted mean.

    Returns {"rho1": float, "pwcca": float, "rho_test": list[float],
             "degenerate": bool}.
    """
    from scipy.stats import pearsonr

    x = np.asarray(x, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    train_idx = np.asarray(train_idx)
    test_idx = np.asarray(test_idx)

    x_train_raw = x[train_idx]
    y_train_raw = y[train_idx]
    x_mean = x_train_raw.mean(axis=0)
    y_mean = y_train_raw.mean(axis=0)

    x_train = x_train_raw - x_mean
    y_train = y_train_raw - y_mean

    # Guard: near-zero total variance on either train view (e.g. an under-steered
    # feature producing ~zero deltas on every prompt) -> degenerate, score 0.
    total_var_x = float(np.var(x_train, axis=0).sum())
    total_var_y = float(np.var(y_train, axis=0).sum())
    k_fallback = min(x_train.shape[1], y_train.shape[1])
    if total_var_x < 1e-12 or total_var_y < 1e-12:
        return {
            "rho1": 0.0,
            "pwcca": 0.0,
            "rho_test": [0.0] * k_fallback,
            "degenerate": True,
        }

    cca = fit_cca(x_train, y_train, ridge_frac=ridge_frac)
    wx, wy, pwcca_weights = cca["wx"], cca["wy"], cca["pwcca_weights"]

    x_test = x[test_idx] - x_mean
    y_test = y[test_idx] - y_mean

    a_proj = x_test @ wx  # [n_test, k]
    b_proj = y_test @ wy  # [n_test, k]

    k = a_proj.shape[1]
    rho_test = np.zeros(k, dtype=np.float64)
    comp0_degenerate = False
    for i in range(k):
        a_col = a_proj[:, i]
        b_col = b_proj[:, i]
        if np.std(a_col) < 1e-12 or np.std(b_col) < 1e-12:
            rho_test[i] = 0.0
            if i == 0:
                comp0_degenerate = True
            continue
        corr, _ = pearsonr(a_col, b_col)
        rho_test[i] = 0.0 if np.isnan(corr) else float(corr)

    degenerate = comp0_degenerate
    rho1 = 0.0 if comp0_degenerate else float(rho_test[0]) if k > 0 else 0.0
    pwcca_weights_k = pwcca_weights[:k]
    pwcca = float(np.sum(pwcca_weights_k * rho_test)) if k > 0 else 0.0
    if np.isnan(pwcca):
        pwcca = 0.0

    return {
        "rho1": rho1,
        "pwcca": pwcca,
        "rho_test": rho_test.tolist(),
        "degenerate": degenerate,
    }


# ---------------------------------------------------------------------------
# Permutation inference
# ---------------------------------------------------------------------------


def permutation_pvalue(
    x: np.ndarray,
    y: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    n_permutations: int = 1000,
    seed: int = 42,
    ridge_frac: float = 1e-3,
) -> dict:
    """Per-feature significance test.

    Null: shuffle the row pairing of y (over ALL prompts, same train/test split),
    refit CCA on train, rescore on test, for n_permutations draws.

    ``ridge_frac`` must match the value used for the observed score so the null
    distribution and the observed statistic share the same regularization.

    Returns {"pvalue_rho1", "null_median_rho1", "pvalue_pwcca"}.
    p = (1 + #{null >= observed}) / (1 + N).
    """
    x = np.asarray(x, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    n_prompts = x.shape[0]

    observed = heldout_cca_score(x, y, train_idx, test_idx, ridge_frac=ridge_frac)
    obs_rho1 = observed["rho1"]
    obs_pwcca = observed["pwcca"]

    rng = np.random.default_rng(seed)
    null_rho1 = np.zeros(n_permutations, dtype=np.float64)
    null_pwcca = np.zeros(n_permutations, dtype=np.float64)

    for i in range(n_permutations):
        perm = rng.permutation(n_prompts)
        y_perm = y[perm]
        result = heldout_cca_score(x, y_perm, train_idx, test_idx, ridge_frac=ridge_frac)
        null_rho1[i] = result["rho1"]
        null_pwcca[i] = result["pwcca"]

    pvalue_rho1 = (1 + int(np.sum(null_rho1 >= obs_rho1))) / (1 + n_permutations)
    pvalue_pwcca = (1 + int(np.sum(null_pwcca >= obs_pwcca))) / (1 + n_permutations)

    return {
        "pvalue_rho1": float(pvalue_rho1),
        "null_median_rho1": float(np.median(null_rho1)),
        "pvalue_pwcca": float(pvalue_pwcca),
    }


def paired_permutation_pvalue(
    x: np.ndarray,
    y_matched: np.ndarray,
    y_control: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    n_permutations: int = 1000,
    seed: int = 42,
    ridge_frac: float = 1e-3,
) -> float:
    """Per-feature test that matched beats a control.

    observed_diff = rho1(x, y_matched) - rho1(x, y_control). Null: for each
    permutation, shuffle the row pairing of BOTH y views with the SAME row
    permutation (preserves the matched/control correlation structure while
    destroying alignment to x), recompute the diff.

    ``ridge_frac`` must match the value used for the observed scores so the null
    distribution and the observed statistic share the same regularization.

    p = (1 + #{null_diff >= observed_diff}) / (1 + N).
    """
    x = np.asarray(x, dtype=np.float32)
    y_matched = np.asarray(y_matched, dtype=np.float32)
    y_control = np.asarray(y_control, dtype=np.float32)
    n_prompts = x.shape[0]

    obs_matched = heldout_cca_score(x, y_matched, train_idx, test_idx, ridge_frac=ridge_frac)[
        "rho1"
    ]
    obs_control = heldout_cca_score(x, y_control, train_idx, test_idx, ridge_frac=ridge_frac)[
        "rho1"
    ]
    observed_diff = obs_matched - obs_control

    rng = np.random.default_rng(seed)
    null_diff = np.zeros(n_permutations, dtype=np.float64)

    for i in range(n_permutations):
        perm = rng.permutation(n_prompts)
        y_matched_perm = y_matched[perm]
        y_control_perm = y_control[perm]
        rho_m = heldout_cca_score(x, y_matched_perm, train_idx, test_idx, ridge_frac=ridge_frac)[
            "rho1"
        ]
        rho_c = heldout_cca_score(x, y_control_perm, train_idx, test_idx, ridge_frac=ridge_frac)[
            "rho1"
        ]
        null_diff[i] = rho_m - rho_c

    pvalue = (1 + int(np.sum(null_diff >= observed_diff))) / (1 + n_permutations)
    return float(pvalue)
