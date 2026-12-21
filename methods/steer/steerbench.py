"""Compare a selected pair with feature, layer and direction controls.

The KL rank correlations retain the historical field prefix das_. The optional
CCA score aligns logit views separately for each pair. Neither comparison transports
a vector from one model into the other."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from methods.adapters.base import BatchTokens
from methods.steer.calibrate import (
    baseline_forward,
    baseline_forward_batch,
    steer_forward,
    steer_forward_batch,
)
from methods.steer.controls import ControlConditions
from methods.steer.logit_cca import (
    DeltaAccumulator,
    heldout_cca_score,
    make_split,
    paired_permutation_pvalue,
    permutation_pvalue,
    svd_reduce,
)
from methods.steer.metrics import (
    SteeringEffect,
    bootstrap_das_comparison,
    directional_agreement_score,
    kl_divergence,
    top_k_overlap,
)

logger = logging.getLogger(__name__)


@dataclass
class FeatureBenchmarkResult:
    """Full steering benchmark result for one matched pair."""

    feature_col_idx: int
    das_matched: float
    das_random: float
    das_wrong_match: float
    das_random_dir: float
    das_wrong_layer: float
    pvalue_vs_random: float
    pvalue_vs_wrong_match: float
    pvalue_vs_random_dir: float
    pvalue_vs_wrong_layer: float
    mean_kl_matched: float
    mean_kl_random: float
    passed_bonferroni: bool
    # --- Held-out CCA on logit deltas ---
    # View-alignment statistic, computed alongside (never replacing)
    # the KL rank agreement fields above. All None-safe so code/tests constructing this
    # dataclass without CCA (old checkpoints, disabled config) still work.
    cca_matched: float | None = None
    cca_random: float | None = None
    cca_random_dir: float | None = None
    cca_wrong_match: float | None = None
    cca_wrong_layer: float | None = None
    cca_ceiling: float | None = None
    cca_null_median: float | None = None
    cca_pvalue: float | None = None
    cca_pvalue_vs_random: float | None = None
    cca_pvalue_vs_random_dir: float | None = None
    cca_pvalue_vs_wrong_match: float | None = None
    cca_pvalue_vs_wrong_layer: float | None = None
    cca_pwcca_matched: float | None = None
    cca_passed_bonferroni: bool | None = None


@dataclass
class BenchmarkSummary:
    """Aggregated benchmark results."""

    n_features_tested: int = 0
    n_passed_bonferroni: int = 0
    mean_das_matched: float = 0.0
    mean_das_random: float = 0.0
    mean_das_wrong: float = 0.0
    feature_results: list[FeatureBenchmarkResult] = field(default_factory=list)


@dataclass
class ComboBenchmarkResult:
    """Steering result for a many-to-many feature combo."""

    feature_col_idx: int
    das_matched: float
    das_random: float
    pvalue: float


def _repeat_tokens_for_directions(tokens: BatchTokens, n_directions: int) -> BatchTokens:
    return BatchTokens(
        input_ids=tokens.input_ids.repeat(n_directions, 1),
        attention_mask=tokens.attention_mask.repeat(n_directions, 1),
        offset_mapping=None,
    )


def _effects_for_same_layer_directions(
    model_adapter,
    layer: int,
    directions: list[torch.Tensor],
    alpha: float,
    tokenized_prompt_batches: list,
    baseline_logit_batches: list[torch.Tensor],
    delta_accumulators: dict[str, DeltaAccumulator] | None = None,
    condition_names: list[str] | None = None,
) -> list[list[SteeringEffect]]:
    """Evaluate several same-layer directions in one forward per prompt batch.

    ``condition_names`` (parallel to ``directions``) maps each direction row to
    the condition name used to look it up in ``delta_accumulators``, required
    whenever ``delta_accumulators`` is provided so batched logit deltas are
    routed to the correct (feature, condition) accumulator.
    """
    if len(directions) == 0:
        return []

    if delta_accumulators is not None and (
        condition_names is None or len(condition_names) != len(directions)
    ):
        raise ValueError(
            "condition_names must be provided and match len(directions) when "
            "delta_accumulators is not None"
        )

    direction_stack = torch.stack(
        [direction / (direction.norm() + 1e-12) for direction in directions]
    )
    effects_by_direction: list[list[SteeringEffect]] = [[] for _ in directions]
    prompt_offset = 0
    n_directions = len(directions)

    for tokens, logits_base_batch in zip(tokenized_prompt_batches, baseline_logit_batches):
        batch_n = int(tokens.input_ids.shape[0])
        expanded_tokens = _repeat_tokens_for_directions(tokens, n_directions)
        expanded_directions = direction_stack.repeat_interleave(batch_n, dim=0)
        logits_steer = steer_forward_batch(
            model_adapter,
            expanded_tokens,
            layer,
            expanded_directions,
            alpha,
        )
        prompt_indices_batch = np.arange(prompt_offset, prompt_offset + batch_n)

        for direction_idx in range(n_directions):
            start = direction_idx * batch_n
            end = start + batch_n
            logits_steer_batch = logits_steer[start:end]

            if delta_accumulators is not None:
                accumulator = delta_accumulators.get(condition_names[direction_idx])
                if accumulator is not None:
                    delta = (
                        (logits_steer_batch.float() - logits_base_batch.float())
                        .cpu()
                        .numpy()
                        .astype(np.float16)
                    )
                    accumulator.add(prompt_indices_batch, delta)

            for row_idx in range(batch_n):
                logits_base = logits_base_batch[row_idx]
                logits_row = logits_steer_batch[row_idx]
                effects_by_direction[direction_idx].append(
                    SteeringEffect(
                        prompt_idx=prompt_offset + row_idx,
                        kl_divergence=kl_divergence(logits_base, logits_row),
                        top10_overlap=top_k_overlap(logits_base, logits_row, k=10),
                        logit_shift=None,
                    )
                )
        prompt_offset += batch_n

    return effects_by_direction


def evaluate_single_condition(
    model_adapter,
    layer: int,
    direction: torch.Tensor,
    alpha: float,
    eval_prompts: list[str] | None = None,
    tokenized_prompts: list | None = None,
    baseline_logits: list[torch.Tensor] | None = None,
    tokenized_prompt_batches: list | None = None,
    baseline_logit_batches: list[torch.Tensor] | None = None,
    batch_size: int = 1,
    delta_accumulator: DeltaAccumulator | None = None,
) -> list[SteeringEffect]:
    """Run steering with a single direction on all eval prompts.

    ``delta_accumulator``, if provided, collects the per-prompt final-position
    logit delta (steered minus baseline) for held-out CCA (see logit_cca.py).

    Returns list of SteeringEffect (one per prompt).
    """
    effects = []
    direction_unit = direction / (direction.norm() + 1e-12)
    if tokenized_prompt_batches is not None:
        if baseline_logit_batches is None:
            baseline_logit_batches = [
                baseline_forward_batch(model_adapter, tokens) for tokens in tokenized_prompt_batches
            ]
        prompt_idx = 0
        for tokens, logits_base_batch in zip(tokenized_prompt_batches, baseline_logit_batches):
            logits_steer_batch = steer_forward_batch(
                model_adapter,
                tokens,
                layer,
                direction_unit,
                alpha,
            )
            batch_n = logits_steer_batch.shape[0]
            if delta_accumulator is not None:
                delta = (
                    (logits_steer_batch.float() - logits_base_batch.float())
                    .cpu()
                    .numpy()
                    .astype(np.float16)
                )
                prompt_indices_batch = np.arange(prompt_idx, prompt_idx + batch_n)
                delta_accumulator.add(prompt_indices_batch, delta)
            for row_idx in range(batch_n):
                logits_base = logits_base_batch[row_idx]
                logits_steer = logits_steer_batch[row_idx]
                kl = kl_divergence(logits_base, logits_steer)
                overlap = top_k_overlap(logits_base, logits_steer, k=10)
                effects.append(
                    SteeringEffect(
                        prompt_idx=prompt_idx,
                        kl_divergence=kl,
                        top10_overlap=overlap,
                        logit_shift=None,
                    )
                )
                prompt_idx += 1
        return effects

    if tokenized_prompts is None:
        if eval_prompts is None:
            raise ValueError("Provide eval_prompts or tokenized_prompts")
        batch_size = max(1, int(batch_size))
        if batch_size > 1:
            tokenized_prompt_batches = [
                model_adapter.tokenize(eval_prompts[i : i + batch_size])
                for i in range(0, len(eval_prompts), batch_size)
            ]
            return evaluate_single_condition(
                model_adapter,
                layer,
                direction,
                alpha,
                tokenized_prompt_batches=tokenized_prompt_batches,
                batch_size=batch_size,
                delta_accumulator=delta_accumulator,
            )
        tokenized_prompts = [model_adapter.tokenize([text]) for text in eval_prompts]
    if baseline_logits is None:
        baseline_logits = [baseline_forward(model_adapter, tokens) for tokens in tokenized_prompts]

    for i, tokens in enumerate(tokenized_prompts):
        logits_base = baseline_logits[i]
        logits_steer = steer_forward(
            model_adapter,
            tokens,
            layer,
            direction_unit,
            alpha,
        )

        if delta_accumulator is not None:
            delta = (logits_steer.float() - logits_base.float()).cpu().numpy().astype(np.float16)
            delta_accumulator.add(np.array([i]), delta[None, :])

        kl = kl_divergence(logits_base, logits_steer)
        overlap = top_k_overlap(logits_base, logits_steer, k=10)

        effects.append(
            SteeringEffect(
                prompt_idx=i,
                kl_divergence=kl,
                top10_overlap=overlap,
                logit_shift=None,
            )
        )

    return effects


def _ensure_baselines_and_vocab(
    model_adapter,
    eval_prompts: list[str],
    batch_size: int,
    tokenized_prompts: list | None,
    baseline_logits: list[torch.Tensor] | None,
    tokenized_prompt_batches: list | None,
    baseline_logit_batches: list[torch.Tensor] | None,
):
    """Ensure baseline logits exist (computing them if needed) and return the
    vocab size read off ``logits.shape[-1]`` (never ``model.config``, padded embeddings can make these differ).

    Mirrors the caching branches inside ``evaluate_single_condition`` so that,
    when baselines were not already supplied by the caller, they are computed
    exactly once here and threaded through, avoiding the redundant recompute
    that would otherwise happen inside each of the several
    ``evaluate_single_condition`` calls in ``evaluate_feature_pair``.

    Returns (tokenized_prompts, baseline_logits, tokenized_prompt_batches,
             baseline_logit_batches, vocab).
    """
    bs = max(1, int(batch_size))
    if tokenized_prompt_batches is not None or bs > 1:
        if tokenized_prompt_batches is None:
            tokenized_prompt_batches = [
                model_adapter.tokenize(eval_prompts[i : i + bs])
                for i in range(0, len(eval_prompts), bs)
            ]
        if baseline_logit_batches is None:
            baseline_logit_batches = [
                baseline_forward_batch(model_adapter, tokens) for tokens in tokenized_prompt_batches
            ]
        vocab = int(baseline_logit_batches[0].shape[-1])
        return (
            tokenized_prompts,
            baseline_logits,
            tokenized_prompt_batches,
            baseline_logit_batches,
            vocab,
        )

    if tokenized_prompts is None:
        tokenized_prompts = [model_adapter.tokenize([text]) for text in eval_prompts]
    if baseline_logits is None:
        baseline_logits = [baseline_forward(model_adapter, tokens) for tokens in tokenized_prompts]
    vocab = int(baseline_logits[0].shape[-1])
    return (
        tokenized_prompts,
        baseline_logits,
        tokenized_prompt_batches,
        baseline_logit_batches,
        vocab,
    )


def _persist_logit_cca_views(
    output_dir: str,
    feature_col_idx: int,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    views: dict[str, dict],
    config: dict,
) -> None:
    """Persist reduced CCA views for one feature.

    Layout: ``{output_dir}/logit_cca/feat_{col_idx}/{view_name}.npz`` (each with
    ``scores`` [n_prompts, rank] float32 + ``singular_values`` [rank]), plus a
    single ``{output_dir}/logit_cca/split.npz`` (shared across all features)
    with ``train_idx``, ``test_idx``, and ``config`` as a JSON string.
    """
    root = Path(output_dir) / "logit_cca"
    feat_dir = root / f"feat_{feature_col_idx}"
    feat_dir.mkdir(parents=True, exist_ok=True)

    for name, reduced in views.items():
        np.savez(
            feat_dir / f"{name}.npz",
            scores=np.asarray(reduced["scores"], dtype=np.float32),
            singular_values=np.asarray(reduced["singular_values"], dtype=np.float32),
        )

    split_path = root / "split.npz"
    if not split_path.exists():
        np.savez(
            split_path,
            train_idx=np.asarray(train_idx),
            test_idx=np.asarray(test_idx),
            config=json.dumps(config),
        )


def evaluate_feature_pair(
    model_adapter_a,
    model_adapter_b,
    sae_adapter_a,
    sae_adapter_b,
    layer_a: int,
    layer_b: int,
    selected_features_a: np.ndarray,
    selected_features_b: np.ndarray,
    feature_col_idx: int,
    controls: ControlConditions,
    alpha: float,
    eval_prompts: list[str],
    n_bootstrap: int = 10000,
    significance: float = 0.05,
    bonferroni_n: int = 4,
    tokenized_prompts_a: list | None = None,
    tokenized_prompts_b: list | None = None,
    baseline_logits_a: list[torch.Tensor] | None = None,
    baseline_logits_b: list[torch.Tensor] | None = None,
    tokenized_prompt_batches_a: list | None = None,
    tokenized_prompt_batches_b: list | None = None,
    baseline_logit_batches_a: list[torch.Tensor] | None = None,
    baseline_logit_batches_b: list[torch.Tensor] | None = None,
    batch_size: int = 1,
    alpha_b: float | None = None,
    logit_cca_enabled: bool = True,
    svd_rank: int = 50,
    train_frac: float = 0.667,
    split_seed: int = 42,
    n_permutations: int = 1000,
    ridge_frac: float = 0.001,
    save_reduced_deltas: bool = True,
    cca_output_dir: str = "artifacts/steering",
    cca_device: str = "cpu",
) -> FeatureBenchmarkResult:
    """Full benchmark for one matched pair with all controls.

    Args:
        model_adapter_a/b: loaded model adapters
        sae_adapter_a/b: loaded SAE adapters
        layer_a/b: steering layers
        selected_features_a/b: [K] global feature indices
        feature_col_idx: column index of anchor feature
        controls: ControlConditions for this feature
        alpha: calibrated steering strength for Model A. Also used for Model B
            when ``alpha_b`` is None (legacy "same-alpha" protocol).
        alpha_b: optional separate steering strength for Model B. When provided,
            enables the per-model-alpha protocol that avoids cross-model scale
            saturation. Must be calibrated on Model B's matched direction.
        eval_prompts: steer-eval split texts
        n_bootstrap: bootstrap iterations for CIs
        bonferroni_n: number of comparisons for Bonferroni correction
        logit_cca_enabled/svd_rank/train_frac/split_seed/n_permutations/
            ridge_frac/save_reduced_deltas/cca_output_dir/cca_device: held-out
            CCA on logit deltas, computed
            alongside KL rank agreement from the same forward passes. Set
            ``logit_cca_enabled=False`` to skip entirely (zero extra cost).

    Returns:
        FeatureBenchmarkResult with KL rank correlations, p-values, and (if enabled)
        held-out CCA scores/p-values.
    """
    alpha_b_eff = float(alpha) if alpha_b is None else float(alpha_b)
    dec_a = sae_adapter_a.decoder_directions
    dec_b = sae_adapter_b.decoder_directions

    # Anchor feature direction in model A
    anchor_global = int(selected_features_a[feature_col_idx])
    dir_a = dec_a[anchor_global].detach().float()

    # Matched feature direction in model B
    dir_matched = dec_b[controls.matched_global_idx].detach().float()

    # Random feature direction
    dir_random = dec_b[controls.random_global_idx].detach().float()

    # Wrong match direction
    dir_wrong = dec_b[controls.wrong_match_global_idx].detach().float()

    # Random direction (already generated)
    dir_rand_vec = controls.random_direction.to(device=dir_matched.device, dtype=torch.float32)
    # Scale random direction to same norm as matched
    dir_rand_vec = dir_rand_vec * (dir_matched.norm() / (dir_rand_vec.norm() + 1e-12))

    # --- Held-out CCA setup ---
    # Resolve/populate baselines up-front so vocab is read off a real logits
    # tensor (never model.config, padded embeddings can differ) and so the
    # several evaluate_single_condition calls below share one baseline compute
    # instead of each recomputing it. Gated behind logit_cca_enabled so the
    # legacy KL rank agreement-only path is completely unaffected when CCA is off.
    n_prompts = len(eval_prompts)
    cca_train_idx: np.ndarray | None = None
    cca_test_idx: np.ndarray | None = None
    accumulators: dict[str, DeltaAccumulator] = {}
    if logit_cca_enabled:
        (
            tokenized_prompts_a,
            baseline_logits_a,
            tokenized_prompt_batches_a,
            baseline_logit_batches_a,
            vocab_a,
        ) = _ensure_baselines_and_vocab(
            model_adapter_a,
            eval_prompts,
            batch_size,
            tokenized_prompts_a,
            baseline_logits_a,
            tokenized_prompt_batches_a,
            baseline_logit_batches_a,
        )
        (
            tokenized_prompts_b,
            baseline_logits_b,
            tokenized_prompt_batches_b,
            baseline_logit_batches_b,
            vocab_b,
        ) = _ensure_baselines_and_vocab(
            model_adapter_b,
            eval_prompts,
            batch_size,
            tokenized_prompts_b,
            baseline_logits_b,
            tokenized_prompt_batches_b,
            baseline_logit_batches_b,
        )
        cca_train_idx, cca_test_idx = make_split(n_prompts, train_frac, split_seed)
        for name in ("anchor_a", "anchor_a_half"):
            accumulators[name] = DeltaAccumulator(n_prompts=n_prompts, vocab=vocab_a)
        for name in ("matched", "random_feat", "random_dir", "wrong_match", "wrong_layer"):
            accumulators[name] = DeltaAccumulator(n_prompts=n_prompts, vocab=vocab_b)

    reduced_views: dict[str, dict] = {}

    def _reduce_and_drop(name: str) -> None:
        """SVD-reduce an accumulator's raw view and free the raw matrix."""
        reduced_views[name] = svd_reduce(
            accumulators[name].matrix(),
            cca_train_idx,
            svd_rank,
            device=cca_device,
        )
        del accumulators[name]

    # --- Evaluate all conditions on Model A (anchor) ---
    effects_anchor = evaluate_single_condition(
        model_adapter_a,
        layer_a,
        dir_a,
        alpha,
        eval_prompts=eval_prompts,
        tokenized_prompts=tokenized_prompts_a,
        baseline_logits=baseline_logits_a,
        tokenized_prompt_batches=tokenized_prompt_batches_a,
        baseline_logit_batches=baseline_logit_batches_a,
        batch_size=batch_size,
        delta_accumulator=accumulators.get("anchor_a"),
    )
    if logit_cca_enabled:
        _reduce_and_drop("anchor_a")

        # Repeat the model A anchor at half strength as a within-model control.
        evaluate_single_condition(
            model_adapter_a,
            layer_a,
            dir_a,
            alpha * 0.5,
            eval_prompts=eval_prompts,
            tokenized_prompts=tokenized_prompts_a,
            baseline_logits=baseline_logits_a,
            tokenized_prompt_batches=tokenized_prompt_batches_a,
            baseline_logit_batches=baseline_logit_batches_a,
            batch_size=batch_size,
            delta_accumulator=accumulators.get("anchor_a_half"),
        )
        _reduce_and_drop("anchor_a_half")

    # --- Evaluate same-layer Model B controls together ---
    # Use alpha_b_eff for ALL Model B steering directions: matched / random /
    # wrong_match / random_direction. Same-alpha-on-B preserves the within-model
    # fairness while allowing alpha_a != alpha_b for cross-model scale matching.
    same_layer_condition_names = ["matched", "random_feat", "wrong_match", "random_dir"]
    same_layer_accumulators = (
        {name: accumulators[name] for name in same_layer_condition_names}
        if logit_cca_enabled
        else None
    )
    if tokenized_prompt_batches_b is not None and baseline_logit_batches_b is not None:
        effects_matched, effects_random, effects_wrong, effects_rand_dir = (
            _effects_for_same_layer_directions(
                model_adapter_b,
                layer_b,
                [dir_matched, dir_random, dir_wrong, dir_rand_vec],
                alpha_b_eff,
                tokenized_prompt_batches_b,
                baseline_logit_batches_b,
                delta_accumulators=same_layer_accumulators,
                condition_names=same_layer_condition_names,
            )
        )
    else:
        effects_matched = evaluate_single_condition(
            model_adapter_b,
            layer_b,
            dir_matched,
            alpha_b_eff,
            eval_prompts=eval_prompts,
            tokenized_prompts=tokenized_prompts_b,
            baseline_logits=baseline_logits_b,
            tokenized_prompt_batches=tokenized_prompt_batches_b,
            baseline_logit_batches=baseline_logit_batches_b,
            batch_size=batch_size,
            delta_accumulator=accumulators.get("matched"),
        )
        effects_random = evaluate_single_condition(
            model_adapter_b,
            layer_b,
            dir_random,
            alpha_b_eff,
            eval_prompts=eval_prompts,
            tokenized_prompts=tokenized_prompts_b,
            baseline_logits=baseline_logits_b,
            tokenized_prompt_batches=tokenized_prompt_batches_b,
            baseline_logit_batches=baseline_logit_batches_b,
            batch_size=batch_size,
            delta_accumulator=accumulators.get("random_feat"),
        )
        effects_wrong = evaluate_single_condition(
            model_adapter_b,
            layer_b,
            dir_wrong,
            alpha_b_eff,
            eval_prompts=eval_prompts,
            tokenized_prompts=tokenized_prompts_b,
            baseline_logits=baseline_logits_b,
            tokenized_prompt_batches=tokenized_prompt_batches_b,
            baseline_logit_batches=baseline_logit_batches_b,
            batch_size=batch_size,
            delta_accumulator=accumulators.get("wrong_match"),
        )
        effects_rand_dir = evaluate_single_condition(
            model_adapter_b,
            layer_b,
            dir_rand_vec,
            alpha_b_eff,
            eval_prompts=eval_prompts,
            tokenized_prompts=tokenized_prompts_b,
            baseline_logits=baseline_logits_b,
            tokenized_prompt_batches=tokenized_prompt_batches_b,
            baseline_logit_batches=baseline_logit_batches_b,
            batch_size=batch_size,
            delta_accumulator=accumulators.get("random_dir"),
        )
    if logit_cca_enabled:
        # These four raw fp16 views were forced to stay alive together through the
        # interleaved batch pass above (~800 MB peak at Llama vocabulary size).
        for name in same_layer_condition_names:
            _reduce_and_drop(name)

    # Wrong layer: same direction but different layer on Model B
    effects_wrong_layer = evaluate_single_condition(
        model_adapter_b,
        controls.wrong_layer,
        dir_matched,
        alpha_b_eff,
        eval_prompts=eval_prompts,
        tokenized_prompts=tokenized_prompts_b,
        baseline_logits=baseline_logits_b,
        tokenized_prompt_batches=tokenized_prompt_batches_b,
        baseline_logit_batches=baseline_logit_batches_b,
        batch_size=batch_size,
        delta_accumulator=accumulators.get("wrong_layer"),
    )
    if logit_cca_enabled:
        _reduce_and_drop("wrong_layer")

    # --- Compute rank agreement for each condition ---
    das_matched = directional_agreement_score(effects_anchor, effects_matched)
    das_random = directional_agreement_score(effects_anchor, effects_random)
    das_wrong = directional_agreement_score(effects_anchor, effects_wrong)
    das_rand_dir = directional_agreement_score(effects_anchor, effects_rand_dir)
    das_wrong_layer = directional_agreement_score(effects_anchor, effects_wrong_layer)

    # --- Bootstrap p-values ---
    p_vs_random = bootstrap_das_comparison(
        effects_matched,
        effects_random,
        effects_anchor,
        n_bootstrap,
    )
    p_vs_wrong = bootstrap_das_comparison(
        effects_matched,
        effects_wrong,
        effects_anchor,
        n_bootstrap,
    )
    p_vs_rand_dir = bootstrap_das_comparison(
        effects_matched,
        effects_rand_dir,
        effects_anchor,
        n_bootstrap,
    )
    p_vs_wrong_layer = bootstrap_das_comparison(
        effects_matched,
        effects_wrong_layer,
        effects_anchor,
        n_bootstrap,
    )

    # Bonferroni correction: must beat ALL controls
    bonferroni_threshold = significance / bonferroni_n
    passed = all(
        p < bonferroni_threshold
        for p in [
            p_vs_random,
            p_vs_wrong,
            p_vs_rand_dir,
            p_vs_wrong_layer,
        ]
    )

    mean_kl_matched = float(np.mean([e.kl_divergence for e in effects_matched]))
    mean_kl_random = float(np.mean([e.kl_divergence for e in effects_random]))

    # --- Held-out CCA scores + inference ---
    cca_matched_r = cca_random_r = cca_random_dir_r = None
    cca_wrong_match_r = cca_wrong_layer_r = cca_ceiling_r = None
    cca_perm_matched = None
    cca_p_vs_random = cca_p_vs_random_dir = None
    cca_p_vs_wrong_match = cca_p_vs_wrong_layer = None
    cca_passed = None

    if logit_cca_enabled:
        anchor_scores = reduced_views["anchor_a"]["scores"]
        anchor_half_scores = reduced_views["anchor_a_half"]["scores"]
        matched_scores = reduced_views["matched"]["scores"]
        random_scores = reduced_views["random_feat"]["scores"]
        rand_dir_scores = reduced_views["random_dir"]["scores"]
        wrong_scores = reduced_views["wrong_match"]["scores"]
        wrong_layer_scores = reduced_views["wrong_layer"]["scores"]

        cca_matched_r = heldout_cca_score(
            anchor_scores,
            matched_scores,
            cca_train_idx,
            cca_test_idx,
            ridge_frac=ridge_frac,
        )
        cca_random_r = heldout_cca_score(
            anchor_scores,
            random_scores,
            cca_train_idx,
            cca_test_idx,
            ridge_frac=ridge_frac,
        )
        cca_random_dir_r = heldout_cca_score(
            anchor_scores,
            rand_dir_scores,
            cca_train_idx,
            cca_test_idx,
            ridge_frac=ridge_frac,
        )
        cca_wrong_match_r = heldout_cca_score(
            anchor_scores,
            wrong_scores,
            cca_train_idx,
            cca_test_idx,
            ridge_frac=ridge_frac,
        )
        cca_wrong_layer_r = heldout_cca_score(
            anchor_scores,
            wrong_layer_scores,
            cca_train_idx,
            cca_test_idx,
            ridge_frac=ridge_frac,
        )
        cca_ceiling_r = heldout_cca_score(
            anchor_scores,
            anchor_half_scores,
            cca_train_idx,
            cca_test_idx,
            ridge_frac=ridge_frac,
        )

        cca_perm_matched = permutation_pvalue(
            anchor_scores,
            matched_scores,
            cca_train_idx,
            cca_test_idx,
            n_permutations=n_permutations,
            seed=split_seed,
            ridge_frac=ridge_frac,
        )
        cca_p_vs_random = paired_permutation_pvalue(
            anchor_scores,
            matched_scores,
            random_scores,
            cca_train_idx,
            cca_test_idx,
            n_permutations=n_permutations,
            seed=split_seed,
            ridge_frac=ridge_frac,
        )
        cca_p_vs_random_dir = paired_permutation_pvalue(
            anchor_scores,
            matched_scores,
            rand_dir_scores,
            cca_train_idx,
            cca_test_idx,
            n_permutations=n_permutations,
            seed=split_seed,
            ridge_frac=ridge_frac,
        )
        cca_p_vs_wrong_match = paired_permutation_pvalue(
            anchor_scores,
            matched_scores,
            wrong_scores,
            cca_train_idx,
            cca_test_idx,
            n_permutations=n_permutations,
            seed=split_seed,
            ridge_frac=ridge_frac,
        )
        cca_p_vs_wrong_layer = paired_permutation_pvalue(
            anchor_scores,
            matched_scores,
            wrong_layer_scores,
            cca_train_idx,
            cca_test_idx,
            n_permutations=n_permutations,
            seed=split_seed,
            ridge_frac=ridge_frac,
        )

        cca_bonferroni_threshold = significance / bonferroni_n
        cca_passed = all(
            p < cca_bonferroni_threshold
            for p in [
                cca_p_vs_random,
                cca_p_vs_random_dir,
                cca_p_vs_wrong_match,
                cca_p_vs_wrong_layer,
            ]
        )

        if save_reduced_deltas:
            _persist_logit_cca_views(
                cca_output_dir,
                feature_col_idx,
                cca_train_idx,
                cca_test_idx,
                {
                    "anchor_a": reduced_views["anchor_a"],
                    "anchor_a_half": reduced_views["anchor_a_half"],
                    "matched": reduced_views["matched"],
                    "random_feat": reduced_views["random_feat"],
                    "random_dir": reduced_views["random_dir"],
                    "wrong_match": reduced_views["wrong_match"],
                    "wrong_layer": reduced_views["wrong_layer"],
                },
                {
                    "svd_rank": svd_rank,
                    "train_frac": train_frac,
                    "split_seed": split_seed,
                    "n_permutations": n_permutations,
                    "ridge_frac": ridge_frac,
                },
            )

    return FeatureBenchmarkResult(
        feature_col_idx=feature_col_idx,
        das_matched=das_matched,
        das_random=das_random,
        das_wrong_match=das_wrong,
        das_random_dir=das_rand_dir,
        das_wrong_layer=das_wrong_layer,
        pvalue_vs_random=p_vs_random,
        pvalue_vs_wrong_match=p_vs_wrong,
        pvalue_vs_random_dir=p_vs_rand_dir,
        pvalue_vs_wrong_layer=p_vs_wrong_layer,
        mean_kl_matched=mean_kl_matched,
        mean_kl_random=mean_kl_random,
        passed_bonferroni=passed,
        cca_matched=cca_matched_r["rho1"] if cca_matched_r else None,
        cca_random=cca_random_r["rho1"] if cca_random_r else None,
        cca_random_dir=cca_random_dir_r["rho1"] if cca_random_dir_r else None,
        cca_wrong_match=cca_wrong_match_r["rho1"] if cca_wrong_match_r else None,
        cca_wrong_layer=cca_wrong_layer_r["rho1"] if cca_wrong_layer_r else None,
        cca_ceiling=cca_ceiling_r["rho1"] if cca_ceiling_r else None,
        cca_null_median=cca_perm_matched["null_median_rho1"] if cca_perm_matched else None,
        cca_pvalue=cca_perm_matched["pvalue_rho1"] if cca_perm_matched else None,
        cca_pvalue_vs_random=cca_p_vs_random,
        cca_pvalue_vs_random_dir=cca_p_vs_random_dir,
        cca_pvalue_vs_wrong_match=cca_p_vs_wrong_match,
        cca_pvalue_vs_wrong_layer=cca_p_vs_wrong_layer,
        cca_pwcca_matched=cca_matched_r["pwcca"] if cca_matched_r else None,
        cca_passed_bonferroni=cca_passed,
    )


def evaluate_feature_pair_with_multipliers(
    model_adapter_a,
    model_adapter_b,
    sae_adapter_a,
    sae_adapter_b,
    layer_a: int,
    layer_b: int,
    selected_features_a: np.ndarray,
    selected_features_b: np.ndarray,
    feature_col_idx: int,
    controls: "ControlConditions",
    alpha: float,
    eval_prompts: list[str],
    eval_multipliers: list[float] | None = None,
    n_bootstrap: int = 1000,
    significance: float = 0.05,
    bonferroni_n: int = 4,
    tokenized_prompt_batches_a: list | None = None,
    tokenized_prompt_batches_b: list | None = None,
    baseline_logit_batches_a: list[torch.Tensor] | None = None,
    baseline_logit_batches_b: list[torch.Tensor] | None = None,
    batch_size: int = 1,
    alpha_b: float | None = None,
    logit_cca_enabled: bool = True,
    svd_rank: int = 50,
    train_frac: float = 0.667,
    split_seed: int = 42,
    n_permutations: int = 1000,
    ridge_frac: float = 0.001,
    save_reduced_deltas: bool = True,
    cca_output_dir: str = "artifacts/steering",
    cca_device: str = "cpu",
) -> dict:
    """Evaluate a feature pair at multiple steering magnitudes.

    For each multiplier m in eval_multipliers:
      - Calls evaluate_feature_pair with (alpha * m) on Model A and
        (alpha_b * m) on Model B (or (alpha * m) on both if alpha_b is None).
      - Records the rank agreement score

    Held-out CCA is computed ONLY for the
    m=1.0 pass, a multiplier sweep must not multiply the extra capture cost
    (anchor@0.5x ceiling pass + SVD/CCA/permutation compute per feature).
    Non-primary multipliers always run with CCA disabled regardless of
    ``logit_cca_enabled``.

    Returns dict with:
      - "primary": FeatureBenchmarkResult at multiplier=1.0
      - "best_multiplier": the multiplier that gave highest rank agreement
      - "best_multiplier_das": the rank agreement at best multiplier
      - "all_results": dict[float, FeatureBenchmarkResult] for each multiplier
      - "mean_kl_ratio": mean_kl_matched / mean_kl_random on Model B (>1 = transfer signal)
    """
    if eval_multipliers is None:
        eval_multipliers = [0.5, 1.0, 2.0]

    results = {}
    for m in eval_multipliers:
        result = evaluate_feature_pair(
            model_adapter_a,
            model_adapter_b,
            sae_adapter_a,
            sae_adapter_b,
            layer_a,
            layer_b,
            selected_features_a,
            selected_features_b,
            feature_col_idx,
            controls,
            alpha * m,
            eval_prompts,
            n_bootstrap=n_bootstrap,
            significance=significance,
            bonferroni_n=bonferroni_n,
            tokenized_prompt_batches_a=tokenized_prompt_batches_a,
            tokenized_prompt_batches_b=tokenized_prompt_batches_b,
            baseline_logit_batches_a=baseline_logit_batches_a,
            baseline_logit_batches_b=baseline_logit_batches_b,
            batch_size=batch_size,
            alpha_b=(alpha_b * m) if alpha_b is not None else None,
            logit_cca_enabled=(logit_cca_enabled and m == 1.0),
            svd_rank=svd_rank,
            train_frac=train_frac,
            split_seed=split_seed,
            n_permutations=n_permutations,
            ridge_frac=ridge_frac,
            save_reduced_deltas=save_reduced_deltas,
            cca_output_dir=cca_output_dir,
            cca_device=cca_device,
        )
        results[m] = result

    primary = results.get(1.0, results[eval_multipliers[0]])
    best_m = max(results, key=lambda m: results[m].das_matched)

    # mean_kl_matched = Model B steered with matched feature
    # Use as diagnostic: if this is < 0.1, Model B is under-steered
    mean_kl_b_matched = primary.mean_kl_matched
    mean_kl_b_random = primary.mean_kl_random
    # Ratio: matched/random, if features transfer, matched should produce MORE KL than random
    mean_kl_ratio = mean_kl_b_matched / max(mean_kl_b_random, 1e-8)

    return {
        "primary": primary,
        "best_multiplier": best_m,
        "best_multiplier_das": results[best_m].das_matched,
        "all_results": results,
        "mean_kl_ratio": mean_kl_ratio,
    }


def _build_combo_direction(
    decoder_directions: torch.Tensor,
    global_indices: np.ndarray,
    weights: np.ndarray,
) -> torch.Tensor:
    direction = torch.zeros(
        decoder_directions.shape[1],
        dtype=torch.float32,
        device=decoder_directions.device,
    )
    for global_idx, weight in zip(global_indices, weights):
        direction = direction + float(weight) * decoder_directions[int(global_idx)].detach().float()
    return direction / (direction.norm() + 1e-12)


def evaluate_feature_combo(
    model_adapter_a,
    model_adapter_b,
    sae_adapter_a,
    sae_adapter_b,
    layer_a: int,
    layer_b: int,
    selected_features_a: np.ndarray,
    selected_features_b: np.ndarray,
    feature_col_idx: int,
    combo_candidate_cols: np.ndarray,
    combo_weights: np.ndarray,
    random_candidate_cols: np.ndarray,
    random_weights: np.ndarray,
    alpha: float,
    eval_prompts: list[str],
    n_bootstrap: int = 1000,
    tokenized_prompts_a: list | None = None,
    tokenized_prompts_b: list | None = None,
    baseline_logits_a: list[torch.Tensor] | None = None,
    baseline_logits_b: list[torch.Tensor] | None = None,
    tokenized_prompt_batches_a: list | None = None,
    tokenized_prompt_batches_b: list | None = None,
    baseline_logit_batches_a: list[torch.Tensor] | None = None,
    baseline_logit_batches_b: list[torch.Tensor] | None = None,
    batch_size: int = 1,
    alpha_b: float | None = None,
) -> ComboBenchmarkResult:
    """Evaluate a weighted target-side feature combo against a random combo.

    ``alpha`` steers Model A (anchor). ``alpha_b`` steers Model B (combo +
    random) if provided, otherwise falls back to ``alpha`` (legacy same-alpha
    protocol). See ``evaluate_feature_pair`` for rationale.
    """
    alpha_b_eff = float(alpha) if alpha_b is None else float(alpha_b)
    dec_a = sae_adapter_a.decoder_directions
    dec_b = sae_adapter_b.decoder_directions

    anchor_global = int(selected_features_a[feature_col_idx])
    dir_a = dec_a[anchor_global].detach().float()
    combo_global = selected_features_b[np.asarray(combo_candidate_cols, dtype=np.int64)]
    random_global = selected_features_b[np.asarray(random_candidate_cols, dtype=np.int64)]
    dir_combo = _build_combo_direction(
        dec_b, combo_global, np.asarray(combo_weights, dtype=np.float32)
    )
    dir_random = _build_combo_direction(
        dec_b, random_global, np.asarray(random_weights, dtype=np.float32)
    )

    effects_anchor = evaluate_single_condition(
        model_adapter_a,
        layer_a,
        dir_a,
        alpha,
        eval_prompts=eval_prompts,
        tokenized_prompts=tokenized_prompts_a,
        baseline_logits=baseline_logits_a,
        tokenized_prompt_batches=tokenized_prompt_batches_a,
        baseline_logit_batches=baseline_logit_batches_a,
        batch_size=batch_size,
    )
    if tokenized_prompt_batches_b is not None and baseline_logit_batches_b is not None:
        effects_combo, effects_random = _effects_for_same_layer_directions(
            model_adapter_b,
            layer_b,
            [dir_combo, dir_random],
            alpha_b_eff,
            tokenized_prompt_batches_b,
            baseline_logit_batches_b,
        )
    else:
        effects_combo = evaluate_single_condition(
            model_adapter_b,
            layer_b,
            dir_combo,
            alpha_b_eff,
            eval_prompts=eval_prompts,
            tokenized_prompts=tokenized_prompts_b,
            baseline_logits=baseline_logits_b,
            tokenized_prompt_batches=tokenized_prompt_batches_b,
            baseline_logit_batches=baseline_logit_batches_b,
            batch_size=batch_size,
        )
        effects_random = evaluate_single_condition(
            model_adapter_b,
            layer_b,
            dir_random,
            alpha_b_eff,
            eval_prompts=eval_prompts,
            tokenized_prompts=tokenized_prompts_b,
            baseline_logits=baseline_logits_b,
            tokenized_prompt_batches=tokenized_prompt_batches_b,
            baseline_logit_batches=baseline_logit_batches_b,
            batch_size=batch_size,
        )

    das_combo = directional_agreement_score(effects_anchor, effects_combo)
    das_random = directional_agreement_score(effects_anchor, effects_random)
    pvalue = bootstrap_das_comparison(effects_combo, effects_random, effects_anchor, n_bootstrap)

    return ComboBenchmarkResult(
        feature_col_idx=feature_col_idx,
        das_matched=das_combo,
        das_random=das_random,
        pvalue=pvalue,
    )


def run_benchmark(
    feature_results: list[FeatureBenchmarkResult],
    output_dir: str = "artifacts/steering",
) -> BenchmarkSummary:
    """Aggregate and save benchmark results.

    Args:
        feature_results: list of per-feature results
        output_dir: where to save

    Returns:
        BenchmarkSummary
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    n = len(feature_results)
    n_passed = sum(1 for r in feature_results if r.passed_bonferroni)

    das_matched_arr = np.array([r.das_matched for r in feature_results])
    das_random_arr = np.array([r.das_random for r in feature_results])
    das_wrong_arr = np.array([r.das_wrong_match for r in feature_results])
    das_rand_dir_arr = np.array([r.das_random_dir for r in feature_results])
    das_wrong_layer_arr = np.array([r.das_wrong_layer for r in feature_results])
    p_vs_random_arr = np.array([r.pvalue_vs_random for r in feature_results])
    p_vs_wrong_arr = np.array([r.pvalue_vs_wrong_match for r in feature_results])
    p_vs_rand_dir_arr = np.array([r.pvalue_vs_random_dir for r in feature_results])
    p_vs_wrong_layer_arr = np.array([r.pvalue_vs_wrong_layer for r in feature_results])
    feature_indices = np.array([r.feature_col_idx for r in feature_results], dtype=np.int64)
    passed_bonferroni = np.array([r.passed_bonferroni for r in feature_results], dtype=bool)

    # Held-out CCA arrays. Fields are
    # None-safe (old checkpoints, or logit_cca disabled), missing values become
    # NaN in the float arrays and False in the bool array, so old-format results
    # still save cleanly and downstream analysis can filter on isnan.
    def _cca_float_arr(attr: str) -> np.ndarray:
        return np.array(
            [
                getattr(r, attr, None) if getattr(r, attr, None) is not None else np.nan
                for r in feature_results
            ],
            dtype=np.float32,
        )

    cca_matched_arr = _cca_float_arr("cca_matched")
    cca_random_arr = _cca_float_arr("cca_random")
    cca_random_dir_arr = _cca_float_arr("cca_random_dir")
    cca_wrong_match_arr = _cca_float_arr("cca_wrong_match")
    cca_wrong_layer_arr = _cca_float_arr("cca_wrong_layer")
    cca_ceiling_arr = _cca_float_arr("cca_ceiling")
    cca_pvalues_arr = _cca_float_arr("cca_pvalue")
    cca_pvalues_vs_random_arr = _cca_float_arr("cca_pvalue_vs_random")
    cca_pvalues_vs_random_dir_arr = _cca_float_arr("cca_pvalue_vs_random_dir")
    cca_pvalues_vs_wrong_match_arr = _cca_float_arr("cca_pvalue_vs_wrong_match")
    cca_pvalues_vs_wrong_layer_arr = _cca_float_arr("cca_pvalue_vs_wrong_layer")
    cca_passed_bonferroni_arr = np.array(
        [bool(getattr(r, "cca_passed_bonferroni", None)) for r in feature_results],
        dtype=bool,
    )
    n_passed_bonferroni_cca = int(cca_passed_bonferroni_arr.sum())

    def _nanmean_or_zero(arr: np.ndarray) -> float:
        finite = arr[~np.isnan(arr)]
        return float(finite.mean()) if finite.size > 0 else 0.0

    summary = BenchmarkSummary(
        n_features_tested=n,
        n_passed_bonferroni=n_passed,
        mean_das_matched=float(das_matched_arr.mean()) if n > 0 else 0.0,
        mean_das_random=float(das_random_arr.mean()) if n > 0 else 0.0,
        mean_das_wrong=float(das_wrong_arr.mean()) if n > 0 else 0.0,
        feature_results=feature_results,
    )
    mean_cca_matched = _nanmean_or_zero(cca_matched_arr)
    mean_cca_random = _nanmean_or_zero(cca_random_arr)
    mean_cca_ceiling = _nanmean_or_zero(cca_ceiling_arr)

    # Save arrays for taxonomy
    np.save(out / "feature_col_indices.npy", feature_indices)
    np.save(out / "das_matched.npy", das_matched_arr)
    np.save(out / "das_random.npy", das_random_arr)
    np.save(out / "das_wrong_match.npy", das_wrong_arr)
    np.save(out / "das_random_dir.npy", das_rand_dir_arr)
    np.save(out / "das_wrong_layer.npy", das_wrong_layer_arr)
    np.save(out / "pvalues_vs_random.npy", p_vs_random_arr)
    np.save(out / "pvalues_vs_wrong_match.npy", p_vs_wrong_arr)
    np.save(out / "pvalues_vs_random_dir.npy", p_vs_rand_dir_arr)
    np.save(out / "pvalues_vs_wrong_layer.npy", p_vs_wrong_layer_arr)
    np.save(out / "das_pvalues.npy", p_vs_random_arr)
    np.save(out / "passed_bonferroni.npy", passed_bonferroni)

    # Held-out CCA arrays, saved alongside the das_* ones (no existing output renamed/moved).
    np.save(out / "cca_matched.npy", cca_matched_arr)
    np.save(out / "cca_random.npy", cca_random_arr)
    np.save(out / "cca_random_dir.npy", cca_random_dir_arr)
    np.save(out / "cca_wrong_match.npy", cca_wrong_match_arr)
    np.save(out / "cca_wrong_layer.npy", cca_wrong_layer_arr)
    np.save(out / "cca_ceiling.npy", cca_ceiling_arr)
    np.save(out / "cca_pvalues.npy", cca_pvalues_arr)
    np.save(out / "cca_pvalues_vs_random.npy", cca_pvalues_vs_random_arr)
    np.save(out / "cca_pvalues_vs_random_dir.npy", cca_pvalues_vs_random_dir_arr)
    np.save(out / "cca_pvalues_vs_wrong_match.npy", cca_pvalues_vs_wrong_match_arr)
    np.save(out / "cca_pvalues_vs_wrong_layer.npy", cca_pvalues_vs_wrong_layer_arr)
    np.save(out / "cca_passed_bonferroni.npy", cca_passed_bonferroni_arr)

    # Save full results
    results_json = []
    for r in feature_results:
        results_json.append(
            {
                "feature_col_idx": r.feature_col_idx,
                "das_matched": r.das_matched,
                "das_random": r.das_random,
                "das_wrong_match": r.das_wrong_match,
                "das_random_dir": r.das_random_dir,
                "das_wrong_layer": r.das_wrong_layer,
                "pvalue_vs_random": r.pvalue_vs_random,
                "pvalue_vs_wrong_match": r.pvalue_vs_wrong_match,
                "pvalue_vs_random_dir": r.pvalue_vs_random_dir,
                "pvalue_vs_wrong_layer": r.pvalue_vs_wrong_layer,
                "passed_bonferroni": r.passed_bonferroni,
                "mean_kl_matched": r.mean_kl_matched,
                "mean_kl_random": r.mean_kl_random,
                "cca_matched": getattr(r, "cca_matched", None),
                "cca_random": getattr(r, "cca_random", None),
                "cca_random_dir": getattr(r, "cca_random_dir", None),
                "cca_wrong_match": getattr(r, "cca_wrong_match", None),
                "cca_wrong_layer": getattr(r, "cca_wrong_layer", None),
                "cca_ceiling": getattr(r, "cca_ceiling", None),
                "cca_null_median": getattr(r, "cca_null_median", None),
                "cca_pvalue": getattr(r, "cca_pvalue", None),
                "cca_pvalue_vs_random": getattr(r, "cca_pvalue_vs_random", None),
                "cca_pvalue_vs_random_dir": getattr(r, "cca_pvalue_vs_random_dir", None),
                "cca_pvalue_vs_wrong_match": getattr(r, "cca_pvalue_vs_wrong_match", None),
                "cca_pvalue_vs_wrong_layer": getattr(r, "cca_pvalue_vs_wrong_layer", None),
                "cca_pwcca_matched": getattr(r, "cca_pwcca_matched", None),
                "cca_passed_bonferroni": getattr(r, "cca_passed_bonferroni", None),
            }
        )

    with open(out / "benchmark_results.json", "w") as f:
        json.dump(
            {
                "n_features_tested": n,
                "n_passed_bonferroni": n_passed,
                "pass_rate": n_passed / max(n, 1),
                "mean_das_matched": summary.mean_das_matched,
                "mean_das_random": summary.mean_das_random,
                "mean_das_wrong": summary.mean_das_wrong,
                "mean_cca_matched": mean_cca_matched,
                "mean_cca_random": mean_cca_random,
                "mean_cca_ceiling": mean_cca_ceiling,
                "n_passed_bonferroni_cca": n_passed_bonferroni_cca,
                "features": results_json,
            },
            f,
            indent=2,
        )

    logger.info(
        "Benchmark: %d tested, %d passed Bonferroni (%.1f%%)",
        n,
        n_passed,
        100 * n_passed / max(n, 1),
    )
    logger.info(
        "  rank agreement: matched=%.4f, random=%.4f, wrong=%.4f",
        summary.mean_das_matched,
        summary.mean_das_random,
        summary.mean_das_wrong,
    )
    logger.info(
        "  CCA: matched=%.4f, random=%.4f, ceiling=%.4f, passed_bonferroni=%d/%d",
        mean_cca_matched,
        mean_cca_random,
        mean_cca_ceiling,
        n_passed_bonferroni_cca,
        n,
    )
    return summary


def run_combo_benchmark(
    feature_results: list[ComboBenchmarkResult],
    output_dir: str = "artifacts/steering",
) -> dict:
    """Aggregate and save many-to-many combo steering results."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    feature_indices = np.array(
        [result.feature_col_idx for result in feature_results], dtype=np.int64
    )
    das_matched = np.array([result.das_matched for result in feature_results], dtype=np.float32)
    das_random = np.array([result.das_random for result in feature_results], dtype=np.float32)
    pvalues = np.array([result.pvalue for result in feature_results], dtype=np.float32)

    np.save(out / "combo_feature_col_indices.npy", feature_indices)
    np.save(out / "combo_das_matched.npy", das_matched)
    np.save(out / "combo_das_random.npy", das_random)
    np.save(out / "combo_das_pvalues.npy", pvalues)

    summary = {
        "n_features_tested": int(len(feature_results)),
        "mean_combo_das": float(das_matched.mean()) if len(das_matched) else 0.0,
        "mean_random_das": float(das_random.mean()) if len(das_random) else 0.0,
        "mean_pvalue": float(pvalues.mean()) if len(pvalues) else 1.0,
    }
    with open(out / "combo_benchmark_results.json", "w") as f:
        json.dump(summary, f, indent=2)
    return summary
