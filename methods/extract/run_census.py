"""Accumulate latent activation statistics and select features by firing frequency."""

from __future__ import annotations

import logging

import numpy as np
import torch

logger = logging.getLogger(__name__)


class CensusAccumulator:
    """
    Accumulates statistics for a given model + SAE + layer across batches.
    Track total activation, positive token count per feature and the
    number of non-padding tokens processed.
    """

    def __init__(self, n_latents: int) -> None:
        self.n_latents = n_latents
        self.sum_acts = np.zeros(n_latents, dtype=np.float64)
        self.nonzero_count = np.zeros(n_latents, dtype=np.int64)
        self.total_tokens = 0

    def update_dense(self, acts: np.ndarray) -> None:
        """Update with dense activations [N, d_sae].
        Used for SAE-Lens (JumpReLU) which returns dense tensors.
        """
        # acts: [N_tokens, n_latents]
        self.sum_acts += acts.sum(axis=0)
        self.nonzero_count += (acts > 0).sum(axis=0)
        self.total_tokens += acts.shape[0]

    def update_dense_tensor(self, acts: torch.Tensor) -> None:
        """GPU-friendly dense update that only transfers reduced statistics."""
        if acts.ndim != 2:
            acts = acts.reshape(-1, acts.shape[-1])
        acts = acts.detach()
        self.sum_acts += (
            acts.sum(dim=0, dtype=torch.float32).cpu().numpy().astype(np.float64, copy=False)
        )
        self.nonzero_count += (acts > 0).sum(dim=0).cpu().numpy().astype(np.int64)
        self.total_tokens += acts.shape[0]

    def update_sparse(self, top_indices: np.ndarray, top_acts: np.ndarray) -> None:
        """
        Update with sparse activations from TopK SAEs[N, k].(Sparsify)
        """

        n_tokens = top_indices.shape[0]
        self.total_tokens += n_tokens
        flat_idx = top_indices.reshape(-1)
        flat_acts = top_acts.reshape(-1)

        np.add.at(self.sum_acts, flat_idx, flat_acts.astype(np.float64))
        np.add.at(self.nonzero_count, flat_idx, 1)

    @property
    def mean_acts(self) -> np.ndarray:
        """
        Mean activation per latent, averaged over all tokens
        """

        if self.total_tokens == 0:
            return np.zeros(self.n_latents)

        return self.sum_acts / self.total_tokens

    @property
    def firing_freq(self) -> np.ndarray:
        """
        Fraction of tokens where each latent fires (is nonzero).
        """
        if self.total_tokens == 0:
            return np.zeros(self.n_latents)

        return self.nonzero_count / self.total_tokens

    def selection_score(self) -> np.ndarray:
        """
        Score(f) = mean_acts[f] * sqrt(firing_freq[f] + epsilon).
        """
        return self.mean_acts * np.sqrt(self.firing_freq + 1e-8)


def stratified_select(
    firing_freq: np.ndarray,
    scores: np.ndarray,
    total_k: int = 4000,
    bins: list[tuple[float, float]] | None = None,
) -> np.ndarray:
    """
    Stratified feature selection based on firing frequency and scores.
    """
    if bins is None:
        bins = [
            (0.01, 0.05),
            (0.05, 0.15),
            (0.15, 0.40),
            (0.40, 1.00),
        ]
    per_bin = total_k // len(bins)
    selected: list[int] = []

    for lo, hi in bins:
        mask = (firing_freq >= lo) & (firing_freq < hi)
        candidates = np.where(mask)[0]

        if len(candidates) == 0:
            logger.warning("No features in freq bin [%.2f, %.2f)", lo, hi)
            continue

        bin_scores = scores[candidates]
        order = bin_scores.argsort()[::-1][:per_bin]
        selected.extend(candidates[order].tolist())
        logger.info(
            "  Bin [%.2f, %.2f): %d candidates, selected %d", lo, hi, len(candidates), len(order)
        )

    selected_set = set(selected)
    if len(selected_set) < total_k:
        global_order = np.argsort(-scores)
        for idx in global_order:
            idx = int(idx)
            if idx not in selected_set:
                selected_set.add(idx)
                if len(selected_set) >= total_k:
                    break

    selected = np.array(sorted(selected_set)[:total_k], dtype=np.int64)
    logger.info("Total features selected: %d (target: %d)", len(selected), total_k)
    return selected


def run_census(
    model_adapter,
    sae_adapter,
    prompts: list[str],
    layer: int,
    batch_size: int = 16,
    total_k: int = 4000,
    frequency_bins: list[tuple[float, float]] | None = None,
) -> tuple[CensusAccumulator, np.ndarray]:
    """
    Run the feature census on Match Set prompts.

    Returns:
        (accumulator, selected_feature_indices)
    """
    n_latents = int(sae_adapter.latent_dim)
    acc = CensusAccumulator(n_latents)

    def chunked(lst, n):
        return [lst[i : i + n] for i in range(0, len(lst), n)]

    logger.info(
        "Census: %d prompts, layer %d, %d total latents",
        len(prompts),
        layer,
        n_latents,
    )
    for batch_idx, batch in enumerate(chunked(prompts, batch_size)):
        tokens = model_adapter.tokenize(batch)
        result = model_adapter.forward(
            tokens,
            capture_layer=layer,
            capture_logits=False,
            output_device=None,
            capture_mlp_post=getattr(sae_adapter, "requires_mlp_post", False),
        )
        hidden = result.hidden_states
        mask = tokens.attention_mask.bool()

        for seq_idx in range(hidden.shape[0]):
            seq_mask = mask[seq_idx]
            seq_hidden = hidden[seq_idx][seq_mask]

            if seq_hidden.shape[0] == 0:
                continue

            sae_out = sae_adapter.encode(seq_hidden)
            if hasattr(sae_out, "top_indices"):
                acc.update_sparse(
                    sae_out.top_indices.detach().cpu().numpy(),
                    sae_out.top_acts.detach().float().cpu().numpy(),
                )
            else:
                if isinstance(sae_out, torch.Tensor):
                    acc.update_dense_tensor(sae_out)
                else:
                    acc.update_dense(np.asarray(sae_out))
        if (batch_idx + 1) % 10 == 0:
            logger.info(
                "  Processed %d / %d batches (%d tokens so far)",
                batch_idx + 1,
                len(prompts) // batch_size + 1,
                acc.total_tokens,
            )

    selected = stratified_select(
        acc.firing_freq,
        acc.selection_score(),
        total_k=total_k,
        bins=frequency_bins,
    )

    return acc, selected


## CLI
