"""Many-to-many feature matching via set overlap and regression combos.

Implements:
  - Top-m Jaccard set overlap (detects feature splits)
  - Elastic net regression combo matching (finds linear combinations)
  - Regression null models (prompt-shuffle, random features, cross-domain)

This addresses the non-canonicality concern (Leask et al., 2025):
even if individual SAE features differ, equivalence classes may be stable.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import ElasticNet

logger = logging.getLogger(__name__)


def _frequency_bin_ids(
    firing_freq_b: np.ndarray,
    n_bins: int = 5,
) -> np.ndarray:
    if len(firing_freq_b) == 0:
        return np.array([], dtype=np.int64)
    quantiles = np.linspace(0.0, 1.0, num=n_bins + 1)
    edges = np.quantile(firing_freq_b, quantiles)
    edges = np.asarray(edges, dtype=np.float64)
    for idx in range(1, len(edges)):
        if edges[idx] <= edges[idx - 1]:
            edges[idx] = edges[idx - 1] + 1e-8
    return np.digitize(firing_freq_b, edges[1:-1], right=False).astype(np.int64)


def _sample_frequency_matched_candidates(
    rng: np.random.Generator,
    freq_bins: np.ndarray,
    target_bins: np.ndarray,
    total_features: int,
    excluded: set[int],
) -> np.ndarray:
    chosen: list[int] = []
    used = set(excluded)
    for bin_id in target_bins:
        candidates = np.where(freq_bins == bin_id)[0]
        candidates = np.array([idx for idx in candidates if idx not in used], dtype=np.int64)
        if len(candidates) == 0:
            candidates = np.array(
                [idx for idx in range(total_features) if idx not in used], dtype=np.int64
            )
        if len(candidates) == 0:
            break
        sampled = int(rng.choice(candidates))
        used.add(sampled)
        chosen.append(sampled)
    return np.asarray(chosen, dtype=np.int64)


@dataclass
class ManyToManyResult:
    """Result of many-to-many matching for one anchor feature."""

    anchor_idx: int
    matched_indices: np.ndarray  # [m] candidate indices in B
    jaccard_scores: np.ndarray  # [m] per-match Jaccard
    union_coverage: float  # fraction of anchor's top-N covered by union
    regression_weights: np.ndarray  # [m] elastic net coefficients
    regression_r2_train: float
    regression_r2_test: float
    prompt_shuffle_null: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float32))
    random_feature_null: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float32))
    cross_domain_null: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float32))
    pvalue_prompt_shuffle: float = 1.0
    pvalue_random_features: float = 1.0
    pvalue_cross_domain: float = 1.0
    split_stability: float = 0.0


@dataclass
class ManyToManyBatchResult:
    """Aggregated many-to-many results."""

    results: list[ManyToManyResult] = field(default_factory=list)
    mean_r2_test: float = 0.0
    mean_union_coverage: float = 0.0
    effective_widths: np.ndarray = field(default_factory=lambda: np.array([]))
    mean_split_stability: float = 0.0
    mean_prompt_shuffle_pvalue: float = 1.0
    mean_random_feature_pvalue: float = 1.0
    mean_cross_domain_pvalue: float = 1.0


def topn_jaccard(
    sig_a_col: np.ndarray,
    sig_b_col: np.ndarray,
    N: int = 100,
) -> float:
    """Jaccard overlap of top-N prompts where each feature fires strongest."""
    top_a = set(np.argsort(-sig_a_col)[:N])
    top_b = set(np.argsort(-sig_b_col)[:N])
    if len(top_a | top_b) == 0:
        return 0.0
    return len(top_a & top_b) / len(top_a | top_b)


def set_overlap_analysis(
    sig_a: np.ndarray,
    sig_b: np.ndarray,
    candidate_pool_indices: np.ndarray,
    N: int = 100,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Jaccard scores and union coverage for a candidate pool.

    Args:
        sig_a: [P, K_A] signatures
        sig_b: [P, K_B] signatures
        candidate_pool_indices: [K_A, M] candidate indices from matching
        N: number of top prompts for Jaccard

    Returns:
        (jaccard_scores [K_A, 5], union_coverage [K_A])
    """
    K_A = sig_a.shape[1]
    m = candidate_pool_indices.shape[1]

    jaccard_scores = np.zeros((K_A, m), dtype=np.float32)
    union_coverage = np.zeros(K_A, dtype=np.float32)

    for i in range(K_A):
        top_a = set(np.argsort(-sig_a[:, i])[:N])

        all_top_b = set()
        for k in range(m):
            j = candidate_pool_indices[i, k]
            top_b = set(np.argsort(-sig_b[:, j])[:N])
            jaccard_scores[i, k] = len(top_a & top_b) / max(len(top_a | top_b), 1)
            all_top_b |= top_b

        union_coverage[i] = len(top_a & all_top_b) / max(N, 1)

    logger.info(
        "Set overlap: mean Jaccard=%.4f, mean union_coverage=%.4f",
        jaccard_scores[:, 0].mean(),
        union_coverage.mean(),
    )
    return jaccard_scores, union_coverage


def regression_combo_match(
    sig_a: np.ndarray,
    sig_b: np.ndarray,
    anchor_idx: int,
    candidate_indices: np.ndarray,
    alpha: float = 0.1,
    l1_ratio: float = 0.5,
    test_frac: float = 0.5,
    top_n_prompts: int = 100,
    seed: int = 42,
) -> ManyToManyResult:
    """Fit elastic net: sig_a[:, anchor] ≈ Σ w_k · sig_b[:, candidate_k].

    Uses half the prompts for fitting, half for evaluation.

    Args:
        sig_a: [P, K_A]
        sig_b: [P, K_B]
        anchor_idx: index of anchor feature in A
        candidate_indices: [m] indices in B (e.g., top-5 from Spearman)
        alpha: elastic net regularization strength
        l1_ratio: L1/L2 mix (1.0 = pure Lasso)
        test_frac: fraction of prompts held out for evaluation
        seed: random seed for train/test split

    Returns:
        ManyToManyResult with regression weights and R² scores
    """
    P = sig_a.shape[0]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(P)
    n_test = max(1, int(P * test_frac))
    test_idx = perm[:n_test]
    train_idx = perm[n_test:]

    y_train = sig_a[train_idx, anchor_idx]
    y_test = sig_a[test_idx, anchor_idx]
    X_train = sig_b[np.ix_(train_idx, candidate_indices)]
    X_test = sig_b[np.ix_(test_idx, candidate_indices)]

    model = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=500, random_state=seed)
    model.fit(X_train, y_train)

    r2_train = float(np.clip(model.score(X_train, y_train), -1.0, 1.0))
    r2_test = float(np.clip(model.score(X_test, y_test), -1.0, 1.0))
    weights = model.coef_.astype(np.float32)

    # Compute Jaccard scores for each candidate
    jaccard_scores = np.array(
        [topn_jaccard(sig_a[:, anchor_idx], sig_b[:, j]) for j in candidate_indices],
        dtype=np.float32,
    )

    # Union coverage
    top_a = set(np.argsort(-sig_a[:, anchor_idx])[:top_n_prompts])
    all_top_b = set()
    for j in candidate_indices:
        all_top_b |= set(np.argsort(-sig_b[:, j])[:top_n_prompts])
    union_cov = len(top_a & all_top_b) / max(top_n_prompts, 1)

    return ManyToManyResult(
        anchor_idx=anchor_idx,
        matched_indices=candidate_indices,
        jaccard_scores=jaccard_scores,
        union_coverage=union_cov,
        regression_weights=weights,
        regression_r2_train=r2_train,
        regression_r2_test=r2_test,
    )


def split_stability_score(
    sig_a: np.ndarray,
    sig_b: np.ndarray,
    anchor_idx: int,
    candidate_indices: np.ndarray,
    n_splits: int = 4,
    alpha: float = 0.1,
    l1_ratio: float = 0.5,
    seed: int = 42,
) -> float:
    """Estimate split-to-split stability from non-zero candidate support."""
    if len(candidate_indices) == 0 or n_splits < 2:
        return 0.0

    supports: list[set[int]] = []
    for split_idx in range(n_splits):
        res = regression_combo_match(
            sig_a,
            sig_b,
            anchor_idx,
            candidate_indices,
            alpha=alpha,
            l1_ratio=l1_ratio,
            seed=seed + split_idx,
        )
        active = {
            int(candidate_indices[idx])
            for idx, weight in enumerate(res.regression_weights)
            if abs(float(weight)) > 1e-6
        }
        supports.append(active)

    scores = []
    for i in range(len(supports)):
        for j in range(i + 1, len(supports)):
            union = supports[i] | supports[j]
            if not union:
                scores.append(1.0)
                continue
            scores.append(len(supports[i] & supports[j]) / len(union))
    return float(np.mean(scores)) if scores else 0.0


def empirical_pvalue(observed: float, null_values: np.ndarray) -> float:
    if len(null_values) == 0:
        return 1.0
    return float((1 + np.sum(null_values >= observed)) / (len(null_values) + 1))


def _process_single_feature(
    feat_idx: int,
    candidates: np.ndarray,
    sig_a: np.ndarray,
    sig_b: np.ndarray,
    alpha: float,
    l1_ratio: float,
    top_n_prompts: int,
    n_null_perms: int,
    n_stability_splits: int,
    firing_freq_b: np.ndarray | None,
    prompt_metadata: list[dict] | None,
    seed: int,
    count: int,
) -> ManyToManyResult:
    """Process a single feature, designed to run in parallel."""
    res = regression_combo_match(
        sig_a,
        sig_b,
        feat_idx,
        candidates,
        alpha=alpha,
        l1_ratio=l1_ratio,
        top_n_prompts=top_n_prompts,
        seed=seed + count,
    )
    res.prompt_shuffle_null = regression_null_prompt_shuffle(
        sig_a,
        sig_b,
        feat_idx,
        candidates,
        n_perms=n_null_perms,
        seed=seed + count,
    )
    res.random_feature_null = regression_null_random_features(
        sig_a,
        sig_b,
        feat_idx,
        candidate_indices=candidates,
        n_random=len(candidates),
        firing_freq_b=firing_freq_b,
        n_perms=n_null_perms,
        seed=seed + count,
    )
    res.cross_domain_null = regression_null_cross_domain(
        sig_a,
        sig_b,
        feat_idx,
        candidates,
        prompt_metadata=prompt_metadata,
        n_perms=n_null_perms,
        seed=seed + count,
    )
    res.pvalue_prompt_shuffle = empirical_pvalue(res.regression_r2_test, res.prompt_shuffle_null)
    res.pvalue_random_features = empirical_pvalue(res.regression_r2_test, res.random_feature_null)
    res.pvalue_cross_domain = empirical_pvalue(res.regression_r2_test, res.cross_domain_null)
    res.split_stability = split_stability_score(
        sig_a,
        sig_b,
        feat_idx,
        candidates,
        n_splits=n_stability_splits,
        alpha=alpha,
        l1_ratio=l1_ratio,
        seed=seed + count,
    )
    return res


def run_many_to_many(
    sig_a: np.ndarray,
    sig_b: np.ndarray,
    candidate_pool_indices: np.ndarray,
    level1_mask: np.ndarray,
    alpha: float = 0.1,
    l1_ratio: float = 0.5,
    top_n_prompts: int = 100,
    n_null_perms: int = 25,
    n_stability_splits: int = 4,
    firing_freq_b: np.ndarray | None = None,
    prompt_metadata: list[dict] | None = None,
    seed: int = 42,
    n_jobs: int = -1,
) -> ManyToManyBatchResult:
    """Run many-to-many matching for all Level 1+ features.

    Args:
        sig_a: [P, K_A] normalized signatures
        sig_b: [P, K_B] normalized signatures
        candidate_pool_indices: [K_A, M] candidate pool from a matching backend
        level1_mask: [K_A] boolean, which features passed Level 1
        n_jobs: number of parallel workers (-1 = all CPUs)

    Returns:
        ManyToManyBatchResult with per-feature results
    """
    level1_features = np.where(level1_mask)[0]
    logger.info(
        "Many-to-many matching for %d Level 1+ features (n_jobs=%s)", len(level1_features), n_jobs
    )

    t0 = time.time()
    results = Parallel(n_jobs=n_jobs, prefer="threads", verbose=0)(
        delayed(_process_single_feature)(
            feat_idx=int(feat_idx),
            candidates=candidate_pool_indices[feat_idx],
            sig_a=sig_a,
            sig_b=sig_b,
            alpha=alpha,
            l1_ratio=l1_ratio,
            top_n_prompts=top_n_prompts,
            n_null_perms=n_null_perms,
            n_stability_splits=n_stability_splits,
            firing_freq_b=firing_freq_b,
            prompt_metadata=prompt_metadata,
            seed=seed,
            count=count,
        )
        for count, feat_idx in enumerate(level1_features)
    )
    elapsed = time.time() - t0
    logger.info(
        "  All %d features done in %.1fs (%.1f feat/s)",
        len(level1_features),
        elapsed,
        len(level1_features) / max(elapsed, 0.01),
    )

    # Aggregate
    r2_tests = np.array([r.regression_r2_test for r in results])
    coverages = np.array([r.union_coverage for r in results])
    effective_widths = np.array([np.sum(np.abs(r.regression_weights) > 1e-6) for r in results])
    split_stability = np.array([r.split_stability for r in results], dtype=np.float32)
    prompt_shuffle_pvals = np.array([r.pvalue_prompt_shuffle for r in results], dtype=np.float32)
    random_feature_pvals = np.array([r.pvalue_random_features for r in results], dtype=np.float32)
    cross_domain_pvals = np.array([r.pvalue_cross_domain for r in results], dtype=np.float32)

    batch = ManyToManyBatchResult(
        results=results,
        mean_r2_test=float(r2_tests.mean()) if len(r2_tests) > 0 else 0.0,
        mean_union_coverage=float(coverages.mean()) if len(coverages) > 0 else 0.0,
        effective_widths=effective_widths,
        mean_split_stability=float(split_stability.mean()) if len(split_stability) > 0 else 0.0,
        mean_prompt_shuffle_pvalue=float(prompt_shuffle_pvals.mean())
        if len(prompt_shuffle_pvals) > 0
        else 1.0,
        mean_random_feature_pvalue=float(random_feature_pvals.mean())
        if len(random_feature_pvals) > 0
        else 1.0,
        mean_cross_domain_pvalue=float(cross_domain_pvals.mean())
        if len(cross_domain_pvals) > 0
        else 1.0,
    )

    logger.info(
        "Many-to-many complete: mean R²_test=%.4f, mean coverage=%.4f, "
        "mean effective width=%.1f, mean stability=%.3f",
        batch.mean_r2_test,
        batch.mean_union_coverage,
        effective_widths.mean() if len(effective_widths) > 0 else 0,
        batch.mean_split_stability,
    )
    return batch


def regression_null_prompt_shuffle(
    sig_a: np.ndarray,
    sig_b: np.ndarray,
    anchor_idx: int,
    candidate_indices: np.ndarray,
    n_perms: int = 50,
    seed: int = 42,
) -> np.ndarray:
    """Null: shuffle prompts in B, refit regression. Returns R² distribution."""
    rng = np.random.default_rng(seed)
    null_r2s = []
    for perm_idx in range(n_perms):
        perm = rng.permutation(sig_b.shape[0])
        sig_b_shuffled = sig_b[perm]
        res = regression_combo_match(
            sig_a,
            sig_b_shuffled,
            anchor_idx,
            candidate_indices,
            seed=seed + perm_idx + 1000,
        )
        null_r2s.append(res.regression_r2_test)
    return np.array(null_r2s, dtype=np.float32)


def regression_null_random_features(
    sig_a: np.ndarray,
    sig_b: np.ndarray,
    anchor_idx: int,
    candidate_indices: np.ndarray | None = None,
    n_random: int = 5,
    firing_freq_b: np.ndarray | None = None,
    n_perms: int = 50,
    seed: int = 42,
) -> np.ndarray:
    """Null: replace candidates with random features (freq-matched if available)."""
    rng = np.random.default_rng(seed)
    K_B = sig_b.shape[1]
    null_r2s = []
    freq_bins = None
    target_bins = None
    if (
        firing_freq_b is not None
        and len(firing_freq_b) == K_B
        and candidate_indices is not None
        and len(candidate_indices) > 0
    ):
        freq_bins = _frequency_bin_ids(np.asarray(firing_freq_b, dtype=np.float64))
        target_bins = freq_bins[np.asarray(candidate_indices, dtype=np.int64)]
    for perm_idx in range(n_perms):
        if freq_bins is not None and target_bins is not None:
            random_candidates = _sample_frequency_matched_candidates(
                rng,
                freq_bins=freq_bins,
                target_bins=target_bins,
                total_features=K_B,
                excluded={int(idx) for idx in np.asarray(candidate_indices, dtype=np.int64)},
            )
            if len(random_candidates) != len(target_bins):
                continue
        else:
            random_candidates = rng.choice(K_B, size=n_random, replace=False)
        res = regression_combo_match(
            sig_a,
            sig_b,
            anchor_idx,
            random_candidates,
            seed=seed + perm_idx + 2000,
        )
        null_r2s.append(res.regression_r2_test)
    return np.array(null_r2s, dtype=np.float32)


def regression_null_cross_domain(
    sig_a: np.ndarray,
    sig_b: np.ndarray,
    anchor_idx: int,
    candidate_indices: np.ndarray,
    prompt_metadata: list[dict] | None = None,
    n_perms: int = 25,
    seed: int = 42,
) -> np.ndarray:
    """Cross-domain null: fit on one domain and score on a different domain."""
    if not prompt_metadata or len(prompt_metadata) != sig_a.shape[0]:
        return np.array([], dtype=np.float32)

    domain_to_indices: dict[str, list[int]] = {}
    for idx, row in enumerate(prompt_metadata):
        domain = str(row.get("domain", "unknown"))
        domain_to_indices.setdefault(domain, []).append(idx)
    valid_domains = [domain for domain, indices in domain_to_indices.items() if len(indices) >= 2]
    if len(valid_domains) < 2:
        return np.array([], dtype=np.float32)

    rng = np.random.default_rng(seed)
    null_r2s = []
    for perm_idx in range(n_perms):
        train_domain, test_domain = rng.choice(valid_domains, size=2, replace=False)
        train_idx = np.asarray(domain_to_indices[str(train_domain)], dtype=np.int64)
        test_idx = np.asarray(domain_to_indices[str(test_domain)], dtype=np.int64)
        y_train = sig_a[train_idx, anchor_idx]
        y_test = sig_a[test_idx, anchor_idx]
        X_train = sig_b[np.ix_(train_idx, candidate_indices)]
        X_test = sig_b[np.ix_(test_idx, candidate_indices)]
        model = ElasticNet(
            alpha=0.1, l1_ratio=0.5, max_iter=500, random_state=seed + perm_idx + 3000
        )
        model.fit(X_train, y_train)
        null_r2s.append(float(np.clip(model.score(X_test, y_test), -1.0, 1.0)))
    return np.array(null_r2s, dtype=np.float32)
