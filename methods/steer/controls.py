"""Steering control conditions for rigorous evaluation.

For each matched pair (f_A, g_B), we evaluate against:
  1. Baseline, no steering (reference distribution)
  2. Matched, steer with g_B (test condition)
  3. Random feature, random feature in B (matched firing frequency)
  4. Wrong match, 2nd-best match in B
  5. Random direction, random unit vector, same norm
  6. Wrong layer, g_B but at wrong layer

Every claim needs a control. This module generates control conditions.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import torch

logger = logging.getLogger(__name__)


@dataclass
class ControlConditions:
    """All control conditions for one matched pair."""

    feature_col_idx: int  # column index in selected features
    matched_global_idx: int  # global SAE feature index of matched feature
    random_global_idx: int  # random feature (freq-matched)
    wrong_match_global_idx: int  # 2nd-best match
    random_direction: torch.Tensor  # [d_model] random unit vector
    wrong_layer: int  # layer index ≠ correct layer


def generate_controls(
    feature_col_idx: int,
    selected_features_b: np.ndarray,
    top1_index: int,
    top5_indices: np.ndarray,
    firing_freq_b: np.ndarray,
    d_model: int,
    correct_layer: int,
    n_layers: int,
    seed: int = 42,
) -> ControlConditions:
    """Generate control conditions for one matched pair.

    Args:
        feature_col_idx: column index of anchor feature in A
        selected_features_b: [K_B] global feature indices for model B
        top1_index: column index of best match in B
        top5_indices: [5] column indices of top-5 matches in B
        firing_freq_b: [K_B] firing frequencies for selected features in B
        d_model: model B residual stream dimension
        correct_layer: correct steering layer
        n_layers: total layers in model B
        seed: random seed

    Returns:
        ControlConditions with all control condition parameters
    """
    rng = np.random.default_rng(seed + feature_col_idx)

    # Matched feature
    matched_global = int(selected_features_b[top1_index])

    # Wrong match: 2nd-best from top-5
    wrong_match_col = top5_indices[1] if len(top5_indices) > 1 else top1_index
    wrong_match_global = int(selected_features_b[wrong_match_col])

    # Random feature: frequency-matched, but sampled among the nearest-frequency pool
    # rather than a deterministic argmin. When firing frequencies vary (SAE case) the
    # pool is all genuinely frequency-matched; when they are near-uniform (e.g. dense
    # SNMF/NNLS coefficients, where nearly every factor fires on most tokens) argmin
    # would degenerate to the same lowest-index feature for every anchor, sampling the
    # pool keeps the control genuinely random in that case.
    target_freq = firing_freq_b[top1_index]
    freq_dists = np.abs(firing_freq_b - target_freq)
    # Exclude the matched feature and wrong match
    freq_dists[top1_index] = float("inf")
    if len(top5_indices) > 1:
        freq_dists[top5_indices[1]] = float("inf")
    finite = int(np.isfinite(freq_dists).sum())
    pool_size = int(min(25, max(1, finite)))
    nearest = np.argsort(freq_dists)[:pool_size]
    random_col = int(rng.choice(nearest))
    random_global = int(selected_features_b[random_col])

    # Random direction: unit vector in d_model space
    rand_vec = torch.randn(d_model, dtype=torch.float32)
    rand_vec = rand_vec / (rand_vec.norm() + 1e-12)

    # Wrong layer: pick a layer that's at least 3 away from correct
    candidate_layers = [
        layer_idx for layer_idx in range(n_layers) if abs(layer_idx - correct_layer) >= 3
    ]
    if not candidate_layers:
        candidate_layers = [
            layer_idx for layer_idx in range(n_layers) if layer_idx != correct_layer
        ]
    wrong_layer = int(rng.choice(candidate_layers)) if candidate_layers else correct_layer

    return ControlConditions(
        feature_col_idx=feature_col_idx,
        matched_global_idx=matched_global,
        random_global_idx=random_global,
        wrong_match_global_idx=wrong_match_global,
        random_direction=rand_vec,
        wrong_layer=wrong_layer,
    )


def generate_all_controls(
    selected_features_b: np.ndarray,
    top1_indices: np.ndarray,
    top5_indices: np.ndarray,
    firing_freq_b: np.ndarray,
    level_mask: np.ndarray,
    d_model: int,
    correct_layer: int,
    n_layers: int,
    seed: int = 42,
) -> dict[int, ControlConditions]:
    """Generate controls for all Level 2+ features.

    Returns:
        dict mapping feature column index → ControlConditions
    """
    features = np.where(level_mask)[0]
    controls = {}

    for col_idx in features:
        controls[int(col_idx)] = generate_controls(
            feature_col_idx=int(col_idx),
            selected_features_b=selected_features_b,
            top1_index=int(top1_indices[col_idx]),
            top5_indices=top5_indices[col_idx],
            firing_freq_b=firing_freq_b,
            d_model=d_model,
            correct_layer=correct_layer,
            n_layers=n_layers,
            seed=seed,
        )

    logger.info("Generated controls for %d features", len(controls))
    return controls
