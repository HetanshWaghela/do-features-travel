"""Permutation null model for significance thresholding.

Generates a null distribution of best-match Spearman scores by
shuffling prompt order in Model B. The threshold τ is the 99th
percentile of this null, any real match above τ is "significant."
"""

from __future__ import annotations

import logging
import os

import numpy as np
from scipy import stats

logger = logging.getLogger(__name__)


def _rank_zscore(X: np.ndarray) -> np.ndarray:
    """Rank-transform and z-score each column. Shared by null and matching."""
    ranked = np.empty((X.shape[0], X.shape[1]), dtype=np.float64)
    for k in range(X.shape[1]):
        ranked[:, k] = stats.rankdata(X[:, k], method="average")
    mu = ranked.mean(axis=0, keepdims=True)
    sigma = ranked.std(axis=0, keepdims=True, ddof=1)
    sigma[sigma < 1e-12] = 1.0
    return (ranked - mu) / sigma


def _single_permutation(args):
    """Worker for one permutation (used by joblib)."""
    perm_seed, sig_b, a_ranked, P = args
    rng = np.random.default_rng(perm_seed)
    perm = rng.permutation(P)
    b_shuffled = sig_b[perm, :]
    b_ranked = _rank_zscore(b_shuffled)
    S_null = (a_ranked.T @ b_ranked) / (P - 1)
    return S_null.max(axis=1)


def permutation_null(
    sig_a: np.ndarray,
    sig_b: np.ndarray,
    n_perms: int = 100,
    seed: int = 42,
    n_jobs: int = -1,
) -> np.ndarray:
    """Build permutation null distribution of best-match scores.

    For each permutation:
        1. Shuffle prompt order in sig_b.
        2. Compute Spearman correlation matrix.
        3. Record best-match score for each feature in A.

    Uses joblib for parallel execution across CPU cores when available.

    Args:
        n_jobs: number of parallel workers (-1 = all cores, 1 = serial)

    Returns:
        null_scores: [n_perms * K_A], pooled null distribution
    """
    P, K_A = sig_a.shape
    if P < 2:
        return np.zeros(n_perms * K_A, dtype=np.float32)
    a_ranked = _rank_zscore(sig_a)

    # Determine actual n_jobs
    if n_jobs == -1:
        n_jobs = os.cpu_count() or 1

    # Generate deterministic per-permutation seeds
    rng = np.random.default_rng(seed)
    perm_seeds = rng.integers(0, 2**32, size=n_perms)

    if n_jobs > 1:
        try:
            from joblib import Parallel, delayed

            logger.info("Running %d permutations in parallel (%d workers)", n_perms, n_jobs)

            null_best_scores = Parallel(n_jobs=n_jobs, prefer="threads")(
                delayed(_single_permutation)((int(perm_seeds[i]), sig_b, a_ranked, P))
                for i in range(n_perms)
            )
        except ImportError:
            logger.warning("joblib not available, falling back to serial")
            n_jobs = 1

    if n_jobs <= 1:
        null_best_scores = []
        for perm_idx in range(n_perms):
            result = _single_permutation((int(perm_seeds[perm_idx]), sig_b, a_ranked, P))
            null_best_scores.append(result)
            if (perm_idx + 1) % 20 == 0:
                logger.info("  Permutation %d / %d", perm_idx + 1, n_perms)

    null_all = np.concatenate(null_best_scores)
    logger.info(
        "Null distribution: %d scores, mean=%.4f, 95th=%.4f, 99th=%.4f",
        len(null_all),
        null_all.mean(),
        np.percentile(null_all, 95),
        np.percentile(null_all, 99),
    )
    return null_all


def compute_threshold(
    null_scores: np.ndarray,
    percentile: float = 99.0,
) -> float:
    """Compute significance threshold from null distribution."""
    tau = float(np.percentile(null_scores, percentile))
    logger.info("Threshold (%.1fth percentile): τ = %.4f", percentile, tau)
    return tau


def classify_matches(
    top1_scores: np.ndarray,
    threshold: float,
) -> np.ndarray:
    """Return boolean mask: which features have significant matches."""
    significant = top1_scores > threshold
    n_sig = significant.sum()
    logger.info(
        "Significant matches: %d / %d (%.1f%%)",
        n_sig,
        len(top1_scores),
        100 * n_sig / len(top1_scores),
    )
    return significant
