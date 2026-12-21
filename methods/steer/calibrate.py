"""Steering calibration, find the right intervention strength per feature.

For each feature f with decoder direction d_f:
  h'_layer = h_layer + α · d_f

Sweep α = c · μ_f for c ∈ {0.5, 1, 2, 5, 10} where μ_f is the mean
nonzero activation. Select c that yields moderate KL divergence
(target: [0.5, 5.0] nats).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)


@dataclass
class CalibrationResult:
    """Result of calibrating one feature's steering strength."""

    feature_idx: int
    selected_c: float
    selected_alpha: float
    mean_nonzero_act: float
    kl_per_c: dict[float, float]  # c → mean KL across calibration prompts


def compute_mean_nonzero_activation(
    sig_max: np.ndarray,
    feature_col_idx: int,
) -> float:
    """Compute mean nonzero activation for a feature from its max signature column.

    Uses the max signature as a proxy, the mean of nonzero entries gives
    the typical activation scale.
    """
    col = sig_max[:, feature_col_idx]
    nonzero = col[col > 0]
    if len(nonzero) == 0:
        return 1.0  # fallback
    return float(nonzero.mean())


def _last_token_logits(logits: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Return logits at each sequence's last non-padding token."""
    seq_idx = attention_mask.sum(dim=1).to(dtype=torch.long) - 1
    batch_idx = torch.arange(logits.shape[0], device=logits.device)
    return logits[batch_idx, seq_idx]


def steer_forward(
    model_adapter,
    tokens,
    layer: int,
    direction: torch.Tensor,
    alpha: float,
) -> torch.Tensor:
    """Run a steered forward pass, returning next-token logits at the last real token.

    Injects: h'_layer = h_layer + alpha * direction

    Args:
        model_adapter: HFModelAdapter instance
        tokens: BatchTokens (batch size 1 expected)
        layer: layer index for injection
        direction: [d_model] steering direction (unit-scaled decoder row)
        alpha: steering strength

    Returns:
        logits: [vocab] at the last non-padding token position
    """

    def hook_fn(module, input, output):
        if isinstance(output, tuple):
            h = output[0]
        else:
            h = output
        direction_local = direction.to(device=h.device, dtype=h.dtype)
        # Add steering vector to all token positions
        h_steered = h + alpha * direction_local.unsqueeze(0).unsqueeze(0)
        if isinstance(output, tuple):
            return (h_steered,) + output[1:]
        return h_steered

    layer_module = model_adapter.get_layer_module(layer)
    handle = layer_module.register_forward_hook(hook_fn)

    try:
        with torch.inference_mode():
            out = model_adapter.model(
                tokens.input_ids,
                attention_mask=tokens.attention_mask,
                use_cache=False,
            )
        return _last_token_logits(out.logits, tokens.attention_mask)[0].detach()
    finally:
        handle.remove()


def steer_forward_batch(
    model_adapter,
    tokens,
    layer: int,
    direction: torch.Tensor,
    alpha: float | torch.Tensor,
) -> torch.Tensor:
    """Run a steered batch forward pass and return [batch, vocab] logits.

    ``direction`` may be either [d_model] for one direction shared across the
    batch, or [batch, d_model] for per-example directions.
    """

    def hook_fn(module, input, output):
        if isinstance(output, tuple):
            h = output[0]
        else:
            h = output
        direction_local = direction.to(device=h.device, dtype=h.dtype)
        alpha_local = torch.as_tensor(alpha, device=h.device, dtype=h.dtype)
        if direction_local.ndim == 1:
            steer = alpha_local * direction_local.unsqueeze(0).unsqueeze(0)
        elif direction_local.ndim == 2 and direction_local.shape[0] == h.shape[0]:
            if alpha_local.ndim == 0:
                alpha_local = alpha_local.expand(h.shape[0])
            steer = alpha_local.view(-1, 1, 1) * direction_local.unsqueeze(1)
        else:
            raise ValueError(
                f"direction must be [d_model] or [batch, d_model], got {tuple(direction_local.shape)}"
            )
        h_steered = h + steer
        if isinstance(output, tuple):
            return (h_steered,) + output[1:]
        return h_steered

    layer_module = model_adapter.get_layer_module(layer)
    handle = layer_module.register_forward_hook(hook_fn)
    try:
        with torch.inference_mode():
            out = model_adapter.model(
                tokens.input_ids,
                attention_mask=tokens.attention_mask,
                use_cache=False,
            )
        return _last_token_logits(out.logits, tokens.attention_mask).detach()
    finally:
        handle.remove()


def baseline_forward(
    model_adapter,
    tokens,
) -> torch.Tensor:
    """Run unsteered forward pass, returning next-token logits at last real token."""
    with torch.inference_mode():
        out = model_adapter.model(
            tokens.input_ids,
            attention_mask=tokens.attention_mask,
            use_cache=False,
        )
    return _last_token_logits(out.logits, tokens.attention_mask)[0].detach()


def baseline_forward_batch(
    model_adapter,
    tokens,
) -> torch.Tensor:
    """Run an unsteered batch forward pass and return [batch, vocab] logits."""
    with torch.inference_mode():
        out = model_adapter.model(
            tokens.input_ids,
            attention_mask=tokens.attention_mask,
            use_cache=False,
        )
    return _last_token_logits(out.logits, tokens.attention_mask).detach()


def calibrate_feature(
    model_adapter,
    layer: int,
    decoder_direction: torch.Tensor,
    mean_nonzero_act: float,
    calibration_prompts: list[str],
    c_values: list[float] | None = None,
    kl_target: tuple[float, float] = (0.5, 5.0),
    max_prompts: int = 50,
    cached_baselines: list[torch.Tensor] | None = None,
    tokenized_prompts: list | None = None,
    cached_baseline_batches: list[torch.Tensor] | None = None,
    tokenized_prompt_batches: list | None = None,
) -> CalibrationResult:
    """Calibrate steering strength for one feature.

    Args:
        model_adapter: loaded model adapter
        layer: layer to steer
        decoder_direction: [d_model] feature's decoder direction
        mean_nonzero_act: μ_f from calibration data
        calibration_prompts: text prompts for calibration
        c_values: multipliers to sweep
        kl_target: (low, high) target KL range in nats
        max_prompts: max prompts per feature
        cached_baselines: pre-computed baseline logits (avoids recomputing)

    Returns:
        CalibrationResult with selected strength
    """
    if c_values is None:
        c_values = [0.5, 1.0, 2.0, 5.0, 10.0]

    prompts = calibration_prompts[:max_prompts]
    if tokenized_prompt_batches is not None:
        tokenized_prompts = None
    elif tokenized_prompts is None:
        tokenized_prompts = [model_adapter.tokenize([text]) for text in prompts]
    else:
        tokenized_prompts = tokenized_prompts[: len(prompts)]
    kl_per_c: dict[float, float] = {}

    # Normalize direction to unit length
    direction = decoder_direction / (decoder_direction.norm() + 1e-12)

    # Cache baseline logits if not provided, baselines don't change across c values
    if tokenized_prompt_batches is not None:
        if cached_baseline_batches is None:
            cached_baseline_batches = [
                baseline_forward_batch(model_adapter, tokens) for tokens in tokenized_prompt_batches
            ]
    elif cached_baselines is None:
        cached_baselines = []
        for tokens in tokenized_prompts:
            cached_baselines.append(baseline_forward(model_adapter, tokens))

    for c in c_values:
        alpha = c * mean_nonzero_act
        kl_sum = 0.0

        if tokenized_prompt_batches is not None and cached_baseline_batches is not None:
            for logits_base, tokens in zip(cached_baseline_batches, tokenized_prompt_batches):
                logits_steer = steer_forward_batch(model_adapter, tokens, layer, direction, alpha)
                p = F.softmax(logits_base.float(), dim=-1)
                q = F.softmax(logits_steer.float(), dim=-1)
                kl = F.kl_div(q.log(), p, reduction="none").sum(dim=-1).clamp(min=0.0)
                kl_sum += float(kl.sum())
        else:
            for i, tokens in enumerate(tokenized_prompts):
                logits_base = cached_baselines[i]
                logits_steer = steer_forward(model_adapter, tokens, layer, direction, alpha)

                p = F.softmax(logits_base.float(), dim=-1)
                q = F.softmax(logits_steer.float(), dim=-1)
                kl = float(F.kl_div(q.log(), p, reduction="sum").clamp(min=0.0))
                kl_sum += kl

        mean_kl = kl_sum / max(len(prompts), 1)
        kl_per_c[c] = mean_kl

    # Select c that yields KL in target range, preferring moderate values
    kl_low, kl_high = kl_target
    best_c = c_values[0]
    best_dist = float("inf")

    for c in c_values:
        kl = kl_per_c[c]
        if kl_low <= kl <= kl_high:
            # Within range, prefer smaller c (less aggressive)
            dist = abs(kl - (kl_low + kl_high) / 2)
            if dist < best_dist:
                best_dist = dist
                best_c = c

    # If nothing in range, pick closest to midpoint
    if best_dist == float("inf"):
        mid = (kl_low + kl_high) / 2
        for c in c_values:
            dist = abs(kl_per_c[c] - mid)
            if dist < best_dist:
                best_dist = dist
                best_c = c

    return CalibrationResult(
        feature_idx=-1,  # set by caller
        selected_c=best_c,
        selected_alpha=best_c * mean_nonzero_act,
        mean_nonzero_act=mean_nonzero_act,
        kl_per_c=kl_per_c,
    )


def calibrate_all_features(
    model_adapter,
    sae_adapter,
    layer: int,
    selected_features: np.ndarray,
    sig_max: np.ndarray,
    calibration_prompts: list[str],
    level_mask: np.ndarray | None = None,
    c_values: list[float] | None = None,
    kl_target: tuple[float, float] = (0.5, 5.0),
    max_prompts: int = 50,
    batch_size: int = 1,
) -> dict[int, CalibrationResult]:
    """Calibrate all (or Level 2+) features.

    Args:
        model_adapter: loaded model
        sae_adapter: loaded SAE (for decoder directions)
        layer: steering layer
        selected_features: [K] global feature indices from census
        sig_max: [P, K] max signature matrix
        calibration_prompts: steer-calibrate split prompts
        level_mask: [K] if provided, only calibrate features where True
        c_values: steering multipliers to sweep
        max_prompts: max prompts per feature

    Returns:
        dict mapping feature column index → CalibrationResult
    """
    dec_dirs = sae_adapter.decoder_directions  # [d_sae, d_model]
    results = {}

    features_to_calibrate = np.arange(len(selected_features))
    if level_mask is not None:
        features_to_calibrate = np.where(level_mask)[0]

    logger.info("Calibrating %d features", len(features_to_calibrate))

    # Pre-compute baseline logits ONCE, shared across all features
    # This saves N_features × max_prompts redundant forward passes
    prompts = calibration_prompts[:max_prompts]
    batch_size = max(1, int(batch_size))
    tokenized_prompt_batches = [
        model_adapter.tokenize(prompts[i : i + batch_size])
        for i in range(0, len(prompts), batch_size)
    ]
    logger.info("Pre-computing %d baseline logits (shared across all features)...", len(prompts))
    cached_baseline_batches = [
        baseline_forward_batch(model_adapter, tokens) for tokens in tokenized_prompt_batches
    ]
    logger.info("Baselines cached.")

    for count, col_idx in enumerate(features_to_calibrate):
        global_idx = int(selected_features[col_idx])
        direction = dec_dirs[global_idx].detach().float()
        mu_f = compute_mean_nonzero_activation(sig_max, col_idx)

        result = calibrate_feature(
            model_adapter,
            layer,
            direction,
            mu_f,
            calibration_prompts,
            c_values=c_values,
            kl_target=kl_target,
            max_prompts=max_prompts,
            cached_baseline_batches=cached_baseline_batches,
            tokenized_prompt_batches=tokenized_prompt_batches,
        )
        result.feature_idx = col_idx
        results[col_idx] = result

        if (count + 1) % 20 == 0:
            logger.info(
                "  Calibrated %d / %d features (c=%.1f, α=%.4f, KL=%.3f)",
                count + 1,
                len(features_to_calibrate),
                result.selected_c,
                result.selected_alpha,
                result.kl_per_c[result.selected_c],
            )

    logger.info("Calibration complete: %d features", len(results))
    return results
