"""Subsample stability analysis.

Splits the Match Set into 3 subsamples. Re-runs matching on each.
A feature's match is "stable" if its best-match identity agrees
across ≥ 2 of 3 subsamples.
"""

from __future__ import annotations

import logging

import numpy as np

from methods.match.match_corr import fast_spearman_matrix

logger = logging.getLogger(__name__)


def subsample_stability(
    sig_a: np.ndarray,
    sig_b: np.ndarray,
    n_splits: int = 3,
    seed: int = 42,
) -> tuple[np.ndarray, float]:
    """Assess match stability via subsampling.

    Args:
        sig_a: [P, K_A]
        sig_b: [P, K_B]
        n_splits: number of subsamples
        seed: random seed for the split

    Returns:
        (stable_mask [K_A], stability_rate)

        stable_mask[i] = True if feature i's top-1 match is the same
        in at least 2 of 3 subsamples.
    """
    rng = np.random.default_rng(seed)
    P = sig_a.shape[0]
    K_A = sig_a.shape[1]

    # Shuffle and split prompt indices
    indices = rng.permutation(P)
    splits = np.array_split(indices, n_splits)

    # Get top-1 match for each subsample
    top1_per_split = []
    for s, split_idx in enumerate(splits):
        sub_a = sig_a[split_idx]
        sub_b = sig_b[split_idx]
        S = fast_spearman_matrix(sub_a, sub_b)
        top1 = S.argmax(axis=1)  # [K_A]
        top1_per_split.append(top1)
        logger.info("  Split %d: %d prompts", s + 1, len(split_idx))

    # Check agreement: majority vote across splits
    top1_stack = np.stack(top1_per_split, axis=0)  # [n_splits, K_A]

    stable_mask = np.zeros(K_A, dtype=bool)
    for i in range(K_A):
        matches = top1_stack[:, i]
        # Most common match
        vals, counts = np.unique(matches, return_counts=True)
        best_count = counts.max()
        stable_mask[i] = best_count >= 2  # agree in ≥ 2 of 3

    stability_rate = stable_mask.mean()
    logger.info(
        "Stability: %d / %d features stable (%.1f%%)",
        stable_mask.sum(),
        K_A,
        100 * stability_rate,
    )
    return stable_mask, stability_rate
