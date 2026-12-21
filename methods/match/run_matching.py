"""Match signatures, check subsamples, apply nulls and record the resulting screening masks."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

from methods.match.confound_control import residualize_pair
from methods.match.match_corr import match_features
from methods.match.normalize import normalize_signatures
from methods.match.nulls import classify_matches, compute_threshold, permutation_null
from methods.match.stability import subsample_stability

logger = logging.getLogger(__name__)


def run_full_matching(
    sig_a_path: str,
    sig_b_path: str,
    norm_method: str = "quantile+rank",
    n_perms: int = 100,
    null_percentile: float = 99.0,
    subsample_n: int = 3,
    top_n: int = 5,
    output_dir: str = "artifacts/matches",
    prompt_metadata: list[dict] | None = None,
    method_metadata: dict | None = None,
) -> dict:
    """Execute the full matching pipeline.

    Returns:
        summary dict with all key metrics
    """
    # Load
    sig_a_raw = np.load(sig_a_path)
    sig_b_raw = np.load(sig_b_path)
    logger.info("Loaded sig_A %s, sig_B %s", sig_a_raw.shape, sig_b_raw.shape)

    # Normalize
    sig_a = normalize_signatures(sig_a_raw, norm_method)
    sig_b = normalize_signatures(sig_b_raw, norm_method)

    # Match
    result = match_features(sig_a, sig_b, top_n=top_n)

    # Null model (on the same normalized space used for matching)
    null_scores = permutation_null(sig_a, sig_b, n_perms=n_perms)
    tau = compute_threshold(null_scores, null_percentile)

    # Threshold
    significant = classify_matches(result.top1_scores, tau)

    # Stability (same normalized space)
    stable_mask, stability_rate = subsample_stability(sig_a, sig_b, n_splits=subsample_n)

    # Level 1 = significant AND stable
    level1 = significant & stable_mask
    logger.info(
        "Level 1 (significant + stable): %d / %d (%.1f%%)",
        level1.sum(),
        len(level1),
        100 * level1.mean(),
    )

    # Save directory
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Level 2 = Level 1 AND survives confound residualization
    level2 = level1.copy()
    if prompt_metadata is not None:
        sig_a_resid, sig_b_resid = residualize_pair(
            sig_a,
            sig_b,
            prompt_metadata,
        )
        result_resid = match_features(sig_a_resid, sig_b_resid, top_n=top_n)
        null_resid = permutation_null(sig_a_resid, sig_b_resid, n_perms=n_perms)
        tau_resid = compute_threshold(null_resid, null_percentile)
        significant_resid = classify_matches(result_resid.top1_scores, tau_resid)
        same_match_resid = result_resid.top1_indices == result.top1_indices
        # Level 2 requires the same matched feature to remain significant
        level2 = level1 & significant_resid & same_match_resid
        logger.info(
            "Level 2 (same match survives confounds): %d / %d (%.1f%%)",
            level2.sum(),
            len(level2),
            100 * level2.mean(),
        )
        np.save(out / "significant_resid_mask.npy", significant_resid)
        np.save(out / "same_match_resid_mask.npy", same_match_resid)
        np.save(out / "top1_indices_resid.npy", result_resid.top1_indices)
        np.save(out / "top1_scores_resid.npy", result_resid.top1_scores)
    else:
        logger.warning("No prompt metadata provided, skipping Level 2 (confound residualization)")

    np.save(out / "similarity_matrix.npy", result.similarity_matrix)
    np.save(out / "top1_indices.npy", result.top1_indices)
    np.save(out / "top1_scores.npy", result.top1_scores)
    np.save(out / "top5_indices.npy", result.top5_indices)
    np.save(out / "top5_scores.npy", result.top5_scores)
    np.save(out / "candidate_pool_indices.npy", result.top5_indices)
    np.save(out / "candidate_pool_scores.npy", result.top5_scores)
    np.save(out / "null_distribution.npy", null_scores)
    np.save(out / "significant_mask.npy", significant)
    np.save(out / "stable_mask.npy", stable_mask)
    np.save(out / "level1_mask.npy", level1)
    np.save(out / "level2_mask.npy", level2)

    summary = {
        "norm_method": norm_method,
        "n_perms": n_perms,
        "threshold_percentile": null_percentile,
        "threshold_tau": float(tau),
        "subsample_n": int(subsample_n),
        "candidate_pool_size": int(top_n),
        "n_features_a": int(sig_a.shape[1]),
        "n_features_b": int(sig_b.shape[1]),
        "n_significant": int(significant.sum()),
        "n_stable": int(stable_mask.sum()),
        "n_level1": int(level1.sum()),
        "n_level2": int(level2.sum()),
        "stability_rate": float(stability_rate),
        "mean_top1_score": float(result.top1_scores.mean()),
        "median_top1_score": float(np.median(result.top1_scores)),
    }
    if method_metadata:
        summary.update(method_metadata)
    with open(out / "matching_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    logger.info("Matching complete → %s", out)
    return summary
