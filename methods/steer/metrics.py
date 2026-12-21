"""Magnitude-based metrics on the next-token distribution.

The original field names retain "das" for compatibility with recorded scores.
They describe KL rank agreement. A high correlation does not determine direction."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)


@dataclass
class SteeringEffect:
    """Effect of steering on a single prompt."""

    prompt_idx: int
    kl_divergence: float  # KL(baseline || steered) in nats
    top10_overlap: float  # fraction of top-10 tokens shared
    logit_shift: np.ndarray | None  # [vocab] logit difference (optional, large)


def kl_divergence(
    logits_baseline: torch.Tensor,
    logits_steered: torch.Tensor,
) -> float:
    """KL(baseline || steered) on next-token distribution.

    Args:
        logits_baseline: [vocab] logits from unsteered model
        logits_steered: [vocab] logits from steered model

    Returns:
        KL divergence in nats
    """
    p = F.softmax(logits_baseline.float(), dim=-1)
    q = F.softmax(logits_steered.float(), dim=-1)
    # KL(p || q) = sum(p * log(p/q))
    kl = F.kl_div(q.log(), p, reduction="sum")
    return float(kl.clamp(min=0.0))


def top_k_overlap(
    logits_baseline: torch.Tensor,
    logits_steered: torch.Tensor,
    k: int = 10,
) -> float:
    """Fraction of top-k tokens shared between baseline and steered distributions."""
    top_base = set(logits_baseline.topk(k).indices.tolist())
    top_steer = set(logits_steered.topk(k).indices.tolist())
    return len(top_base & top_steer) / k


def embedding_shift_correlation(
    shift_a: np.ndarray,
    shift_b: np.ndarray,
) -> float:
    """Cosine similarity between embedding shifts from two models.

    shift = mean_embedding(steered) - mean_embedding(baseline)

    Args:
        shift_a: [embed_dim] embedding shift in model A
        shift_b: [embed_dim] embedding shift in model B

    Returns:
        Cosine similarity in [-1, 1]
    """
    norm_a = np.linalg.norm(shift_a)
    norm_b = np.linalg.norm(shift_b)
    if norm_a < 1e-12 or norm_b < 1e-12:
        return 0.0
    return float(np.dot(shift_a, shift_b) / (norm_a * norm_b))


def directional_agreement_score(
    effects_a: list[SteeringEffect],
    effects_b: list[SteeringEffect],
    min_kl_threshold: float = 0.01,
) -> float:
    """Rank agreement of the changes in prediction strength.

    Only considers prompts where at least one model shows a meaningful
    effect (KL > min_kl_threshold) to avoid spurious correlations
    from near-zero effects.

    Args:
        effects_a: steering effects for feature f_A across prompts
        effects_b: steering effects for matched feature g_B across prompts
        min_kl_threshold: minimum KL to consider a prompt "affected"

    Returns:
        rank agreement in [-1, 1]
    """
    from scipy.stats import spearmanr

    kls_a = np.array([e.kl_divergence for e in effects_a])
    kls_b = np.array([e.kl_divergence for e in effects_b])

    # Filter out prompts where neither model shows meaningful effect
    active = (kls_a > min_kl_threshold) | (kls_b > min_kl_threshold)
    kls_a = kls_a[active]
    kls_b = kls_b[active]

    if len(kls_a) < 3 or np.std(kls_a) < 1e-12 or np.std(kls_b) < 1e-12:
        return 0.0

    corr, _ = spearmanr(kls_a, kls_b)
    return float(corr) if not np.isnan(corr) else 0.0


def das_with_top_overlap(
    effects_a: list[SteeringEffect],
    effects_b: list[SteeringEffect],
) -> dict[str, float]:
    """Compute rank agreement using multiple sub-metrics.

    Returns dict with:
        das_kl: rank correlation of KL divergences
        das_overlap: rank correlation of top-10 overlap changes
        mean_kl_a, mean_kl_b: mean KL for each model
    """
    from scipy.stats import spearmanr

    kls_a = np.array([e.kl_divergence for e in effects_a])
    kls_b = np.array([e.kl_divergence for e in effects_b])
    overlaps_a = np.array([e.top10_overlap for e in effects_a])
    overlaps_b = np.array([e.top10_overlap for e in effects_b])

    das_kl = 0.0
    das_overlap = 0.0

    if len(kls_a) >= 3 and np.std(kls_a) > 1e-12 and np.std(kls_b) > 1e-12:
        corr, _ = spearmanr(kls_a, kls_b)
        das_kl = float(corr) if not np.isnan(corr) else 0.0

    if len(overlaps_a) >= 3 and np.std(overlaps_a) > 1e-12 and np.std(overlaps_b) > 1e-12:
        corr, _ = spearmanr(overlaps_a, overlaps_b)
        das_overlap = float(corr) if not np.isnan(corr) else 0.0

    return {
        "das_kl": das_kl,
        "das_overlap": das_overlap,
        "mean_kl_a": float(kls_a.mean()),
        "mean_kl_b": float(kls_b.mean()),
    }


def sign_consistency(
    effects_a: list["SteeringEffect"],
    effects_b: list["SteeringEffect"],
    min_kl_threshold: float = 0.01,
) -> float:
    """Fraction of prompts where both models show above-median KL.

    Tests whether features activate on the same prompts regardless of magnitude.
    Returns value in [0, 1]. Random baseline = 0.25.
    """
    kls_a = np.array([e.kl_divergence for e in effects_a])
    kls_b = np.array([e.kl_divergence for e in effects_b])

    active = (kls_a > min_kl_threshold) | (kls_b > min_kl_threshold)
    if active.sum() < 5:
        return 0.0

    kls_a = kls_a[active]
    kls_b = kls_b[active]

    above_median_a = kls_a > np.median(kls_a)
    above_median_b = kls_b > np.median(kls_b)

    return float((above_median_a & above_median_b).mean())


def mean_kl_ratio(
    effects_a: list["SteeringEffect"],
    effects_b: list["SteeringEffect"],
) -> float:
    """Ratio of mean KL divergences: mean_kl_b / mean_kl_a.

    Diagnostic for alpha miscalibration across models.
    - ratio ≈ 1.0: both models respond similarly to steering
    - ratio << 1.0: Model B is under-steered (alpha too small for B)
    - ratio >> 1.0: Model B is over-steered
    """
    kls_a = np.array([e.kl_divergence for e in effects_a])
    kls_b = np.array([e.kl_divergence for e in effects_b])

    mean_a = float(kls_a.mean())
    mean_b = float(kls_b.mean())

    return mean_b / max(mean_a, 1e-8)


def bootstrap_das(
    effects_a: list[SteeringEffect],
    effects_b: list[SteeringEffect],
    n_bootstrap: int = 10000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Bootstrap interval for unfiltered rank agreement.

    Returns:
        (das_point, ci_low, ci_high), 95% CI
    """
    from scipy.stats import spearmanr

    kls_a = np.array([e.kl_divergence for e in effects_a])
    kls_b = np.array([e.kl_divergence for e in effects_b])
    N = len(kls_a)

    if N < 3:
        return 0.0, 0.0, 0.0

    rng = np.random.default_rng(seed)
    das_samples = np.zeros(n_bootstrap, dtype=np.float64)

    for i in range(n_bootstrap):
        idx = rng.choice(N, size=N, replace=True)
        a_boot = kls_a[idx]
        b_boot = kls_b[idx]
        if np.std(a_boot) < 1e-12 or np.std(b_boot) < 1e-12:
            das_samples[i] = 0.0
        else:
            corr, _ = spearmanr(a_boot, b_boot)
            das_samples[i] = corr if not np.isnan(corr) else 0.0

    point = float(np.median(das_samples))
    ci_low = float(np.percentile(das_samples, 2.5))
    ci_high = float(np.percentile(das_samples, 97.5))

    logger.info("rank agreement bootstrap: %.4f [%.4f, %.4f]", point, ci_low, ci_high)
    return point, ci_low, ci_high


def bootstrap_das_comparison(
    effects_matched: list[SteeringEffect],
    effects_control: list[SteeringEffect],
    effects_anchor: list[SteeringEffect],
    n_bootstrap: int = 10000,
    seed: int = 42,
) -> float:
    """Recorded fraction of paired draws with matched agreement <= control.

    This historical comparison draws from all prompts. The reported point
    score applies a KL threshold separately to each condition. A constant
    anchor draw still counts in the denominator. See docs/features.md.
    """
    from scipy.stats import spearmanr

    kls_anchor = np.array([e.kl_divergence for e in effects_anchor])
    kls_matched = np.array([e.kl_divergence for e in effects_matched])
    kls_control = np.array([e.kl_divergence for e in effects_control])
    N = len(kls_anchor)

    if N < 3:
        return 1.0

    rng = np.random.default_rng(seed)
    n_control_wins = 0

    for i in range(n_bootstrap):
        idx = rng.choice(N, size=N, replace=True)
        a = kls_anchor[idx]
        m = kls_matched[idx]
        c = kls_control[idx]

        if np.std(a) < 1e-12:
            continue

        das_m = 0.0
        das_c = 0.0
        if np.std(m) > 1e-12:
            corr, _ = spearmanr(a, m)
            das_m = corr if not np.isnan(corr) else 0.0
        if np.std(c) > 1e-12:
            corr, _ = spearmanr(a, c)
            das_c = corr if not np.isnan(corr) else 0.0

        if das_m <= das_c:
            n_control_wins += 1

    pvalue = n_control_wins / n_bootstrap
    return pvalue
