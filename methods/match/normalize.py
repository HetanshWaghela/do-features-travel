"""
Signature normalization: z-score, quantile, and rank transforms.
These operations ensure that Spearman correlations are not biased by
magnitude differences between SAE types (JumpReLU vs TopK) or by
heavy-tailed activation distributions.
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def zscore_columns(X: np.ndarray) -> np.ndarray:
    """
    Z-score each column of X [P, K] → zero mean, unit variance.
    Handles constant columns (std=0) by leaving them as zero.
    """
    mu = X.mean(axis=0, keepdims=True)
    sigma = X.std(axis=0, keepdims=True)
    sigma[sigma < 1e-12] = 1.0  # avoid division by zero
    return (X - mu) / sigma


def quantile_normalize(X: np.ndarray) -> np.ndarray:
    """
    Quantile normalize each column of X [P, K] → values in [0, 1].
    Maps each column to its empirical CDF. This removes magnitude differences between JumpReLU and TopK SAE activations.
    """

    P, K = X.shape
    out = np.empty_like(X)
    for k in range(K):
        col = X[:, k]
        # Rank → normalize to [0, 1]
        ranked = stats.rankdata(col, method="average")
        out[:, k] = (ranked - 1) / max(P - 1, 1)
    return out


def rank_transform(X: np.ndarray) -> np.ndarray:
    """
    Rank-transform each column (for fast Spearman via matrix multiply).
    Each column is replaced by its ranks, then z scored
    """

    P, K = X.shape
    ranked = np.empty_like(X)
    for k in range(K):
        ranked[:, k] = stats.rankdata(X[:, k], method="average")
    return zscore_columns(ranked)


def normalize_signatures(sig: np.ndarray, method: str = "quantile+rank") -> np.ndarray:
    """
    Full normalization pipeline.
    """
    if method == "zscore":
        return zscore_columns(sig)
    elif method == "quantile":
        return quantile_normalize(sig)
    elif method == "rank":
        return rank_transform(sig)
    elif method == "quantile+rank":
        return rank_transform(quantile_normalize(sig))
    else:
        raise ValueError(f"Unknown normalization method: {method}")
