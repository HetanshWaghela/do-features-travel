"""Spearman correlation matching between signature matrices.

Given normalized signatures sig_A [P, K_A] and sig_B [P, K_B],
compute the full similarity matrix S [K_A, K_B] and extract
top matches for each feature in A.

Uses the fast matrix-multiply Spearman trick:
    1. Rank-transform each column
    2. Z-score the ranks
    3. S = (1/(P-1)) * A_ranked.T @ B_ranked
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from scipy import stats

logger = logging.getLogger(__name__)


@dataclass
class MatchResult:
    """Result of feature matching."""

    similarity_matrix: np.ndarray  # [K_A, K_B] Spearman correlations
    top1_indices: np.ndarray  # [K_A] best match index in B
    top1_scores: np.ndarray  # [K_A] best match score
    top5_indices: np.ndarray  # [K_A, 5] top-5 match indices
    top5_scores: np.ndarray  # [K_A, 5] top-5 match scores


def fast_spearman_matrix(
    sig_a: np.ndarray,
    sig_b: np.ndarray,
) -> np.ndarray:
    """Compute Spearman rank correlation matrix via matrix multiply.

    Args:
        sig_a: [P, K_A], already normalized (but we re-rank here for safety)
        sig_b: [P, K_B]

    Returns:
        [K_A, K_B] Spearman correlation matrix
    """
    P = sig_a.shape[0]
    assert sig_b.shape[0] == P, "Both must have same number of prompts"
    if P < 2:
        return np.zeros((sig_a.shape[1], sig_b.shape[1]), dtype=np.float32)

    # Rank transform each column (use float64 for numerical stability)
    def rank_zscore(X):
        ranked = np.empty((X.shape[0], X.shape[1]), dtype=np.float64)
        for k in range(X.shape[1]):
            ranked[:, k] = stats.rankdata(X[:, k], method="average")
        mu = ranked.mean(axis=0, keepdims=True)
        sigma = ranked.std(axis=0, keepdims=True, ddof=1)
        sigma[sigma < 1e-12] = 1.0
        return (ranked - mu) / sigma

    a_ranked = rank_zscore(sig_a)
    b_ranked = rank_zscore(sig_b)

    # Spearman ≈ Pearson on ranks (float64 matmul then cast down)
    S = (a_ranked.T @ b_ranked) / (P - 1)
    return S.astype(np.float32)


def match_features(
    sig_a: np.ndarray,
    sig_b: np.ndarray,
    top_n: int = 5,
) -> MatchResult:
    """Match features from Model A to Model B via Spearman correlation.

    Args:
        sig_a: [P, K_A] normalized signatures
        sig_b: [P, K_B] normalized signatures
        top_n: number of top matches to return per feature

    Returns:
        MatchResult with similarity matrix and top matches
    """
    S = fast_spearman_matrix(sig_a, sig_b)
    K_A = S.shape[0]

    top1_indices = S.argmax(axis=1)  # [K_A]
    top1_scores = S[np.arange(K_A), top1_indices]  # [K_A]

    # Top-N
    topn_indices = np.argsort(-S, axis=1)[:, :top_n]  # [K_A, top_n]
    topn_scores = np.take_along_axis(S, topn_indices, axis=1)  # [K_A, top_n]

    logger.info(
        "Matching: %d A features × %d B features",
        K_A,
        S.shape[1],
    )
    logger.info(
        "  Top-1 score: mean=%.4f, median=%.4f, max=%.4f",
        top1_scores.mean(),
        np.median(top1_scores),
        top1_scores.max(),
    )

    return MatchResult(
        similarity_matrix=S,
        top1_indices=top1_indices,
        top1_scores=top1_scores,
        top5_indices=topn_indices,
        top5_scores=topn_scores,
    )
