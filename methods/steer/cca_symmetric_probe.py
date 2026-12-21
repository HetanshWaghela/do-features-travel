"""Capture repeated controls on both sides for the symmetric CCA diagnostic."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch

from methods.steer.logit_cca import DeltaAccumulator, svd_reduce

logger = logging.getLogger(__name__)


def _random_unit_directions(d_model: int, k: int, seed: int) -> list[torch.Tensor]:
    """K deterministic random unit vectors in R^d_model (numpy rng -> torch, so the
    draw is reproducible and independent of global torch RNG state)."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(k):
        v = rng.standard_normal(d_model).astype(np.float32)
        v = v / (np.linalg.norm(v) + 1e-12)
        out.append(torch.from_numpy(v))
    return out


def record_symmetric_probe_views(
    *,
    model_a,
    model_b,
    layer_a: int,
    layer_b: int,
    dir_b_matched: torch.Tensor,
    alpha_a: float,
    alpha_b: float,
    n_prompts: int,
    vocab_a: int,
    vocab_b: int,
    token_batches_a: list,
    token_batches_b: list,
    baseline_batches_a: list,
    baseline_batches_b: list,
    batch_size: int,
    train_idx: np.ndarray,
    svd_rank: int,
    out_feat_dir: str | Path,
    k_random: int = 8,
    seed: int = 12345,
    cca_device: str = "cpu",
) -> dict:
    """Record randA_{i}, randB_{i}, and matched_b_half reduced views for one feature.

    Reuses ``evaluate_single_condition`` (imported lazily to avoid a circular import with
    steerbench) so steering matches the main metric exactly: the direction is
    unit-normalized internally and applied as ``h + alpha * dir_unit`` at the layer.

    Returns a small manifest dict {n_randA, n_randB, has_matched_half}.
    """
    # Lazy import: steerbench imports this module's siblings; importing at top level
    # would risk a cycle. evaluate_single_condition is the single source of truth for
    # how a direction+alpha becomes a logit delta.
    from methods.steer.steerbench import evaluate_single_condition

    out_feat_dir = Path(out_feat_dir)
    out_feat_dir.mkdir(parents=True, exist_ok=True)

    # d_model is the model hidden size (NOT the vocab dim of the logit deltas).
    d_model_a = int(model_a.d_model())
    d_model_b = int(model_b.d_model())

    dirs_a = _random_unit_directions(d_model_a, k_random, seed=seed)
    # Independent stream for B so randA_i and randB_i are not the "same" random vector.
    dirs_b = _random_unit_directions(d_model_b, k_random, seed=seed + 7919)

    def _steer_and_reduce(model, layer, direction, alpha, vocab, tok_batches, base_batches, name):
        acc = DeltaAccumulator(n_prompts=n_prompts, vocab=vocab)
        evaluate_single_condition(
            model,
            layer,
            direction,
            alpha,
            tokenized_prompt_batches=tok_batches,
            baseline_logit_batches=base_batches,
            batch_size=batch_size,
            delta_accumulator=acc,
        )
        reduced = svd_reduce(acc.matrix(), train_idx, svd_rank, device=cca_device)
        np.savez(
            out_feat_dir / f"{name}.npz",
            scores=np.asarray(reduced["scores"], dtype=np.float32),
            singular_values=np.asarray(reduced["singular_values"], dtype=np.float32),
        )
        del acc

    for i, dvec in enumerate(dirs_a):
        _steer_and_reduce(
            model_a,
            layer_a,
            dvec.to(dtype=torch.float32),
            alpha_a,
            vocab_a,
            token_batches_a,
            baseline_batches_a,
            f"randA_{i}",
        )
    for i, dvec in enumerate(dirs_b):
        _steer_and_reduce(
            model_b,
            layer_b,
            dvec.to(dtype=torch.float32),
            alpha_b,
            vocab_b,
            token_batches_b,
            baseline_batches_b,
            f"randB_{i}",
        )

    # Within-model positive control on Model B: matched factor at half strength.
    _steer_and_reduce(
        model_b,
        layer_b,
        dir_b_matched.detach().float(),
        alpha_b * 0.5,
        vocab_b,
        token_batches_b,
        baseline_batches_b,
        "matched_b_half",
    )

    logger.info(
        "symmetric probe: feat dir %s -> %d randA + %d randB + matched_b_half",
        out_feat_dir.name,
        k_random,
        k_random,
    )
    return {"n_randA": k_random, "n_randB": k_random, "has_matched_half": True}
