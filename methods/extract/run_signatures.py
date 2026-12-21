"""Collect prompt signatures using four aggregation rules."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch

logger = logging.getLogger(__name__)


def extract_selected_activations_dense(
    sae_output: torch.Tensor,
    selected: np.ndarray,
) -> np.ndarray:
    """Extract activations for selected features from dense SAE output.

    Args:
        sae_output: [T_valid, d_sae] dense activations
        selected: [K] indices of selected features

    Returns:
        [T_valid, K] activations for selected features only
    """
    sel = torch.as_tensor(selected, dtype=torch.long, device=sae_output.device)
    return sae_output.detach().float().index_select(dim=1, index=sel).cpu().numpy()


def extract_selected_activations_sparse(
    top_indices: np.ndarray,
    top_acts: np.ndarray,
    selected: np.ndarray,
) -> np.ndarray:
    """Extract activations for selected features from sparse SAE output.

    Args:
        top_indices: [T_valid, k] active feature indices per token
        top_acts:    [T_valid, k] activation values
        selected:    [K] indices of selected features

    Returns:
        [T_valid, K] activations for selected features only (dense)
    """
    n_tokens = top_indices.shape[0]
    K = len(selected)

    # Vectorized: build global→local lookup array (avoids Python dict loop)
    max_idx = max(int(selected.max()), int(top_indices.max())) + 1
    global_to_local = np.full(max_idx, -1, dtype=np.int64)
    global_to_local[selected] = np.arange(K)

    # Map all top_indices to local positions (-1 if not selected)
    flat_indices = top_indices.ravel()
    flat_local = global_to_local[flat_indices]  # [T*k]

    # Build row indices for scatter
    row_idx = np.repeat(np.arange(n_tokens), top_indices.shape[1])

    # Filter to only selected features
    mask = flat_local >= 0
    result = np.zeros((n_tokens, K), dtype=np.float32)
    result[row_idx[mask], flat_local[mask]] = top_acts.ravel()[mask].astype(np.float32)

    return result


def compute_owmean(
    acts: np.ndarray,
    char_spans: np.ndarray,
) -> np.ndarray:
    """
    Offset- Weighted Mean: s_owmean(f,p) = Σ(ℓ_t · a_f,t) / Σ(ℓ_t).
    """

    weights = char_spans.astype(np.float64)

    total_weight = weights.sum()
    if total_weight < 1e-12:
        return np.zeros(acts.shape[1], dtype=np.float32)
    return (weights[:, None] * acts).sum(axis=0) / total_weight


def compute_max(acts: np.ndarray) -> np.ndarray:
    """
    Max activation per feature: s_max(f,p) = max_t,a_f,t
    """
    if acts.shape[0] == 0:
        return np.zeros(acts.shape[1], dtype=np.float32)
    return acts.max(axis=0)


def compute_q90(acts: np.ndarray) -> np.ndarray:
    """
    90th percentile activation per feature
    """
    if acts.shape[0] == 0:
        return np.zeros(acts.shape[1], dtype=np.float32)
    return np.percentile(acts, 90, axis=0).astype(np.float32)


def get_char_spans(
    tokenizer,
    text: str,
    token_ids: np.ndarray,
    attention_mask: np.ndarray,
) -> np.ndarray:
    """
    Get character span lengths for each non-padding token.
    Uses tokenizer's offset_mapping if available (fast tokenizer),
    otherwise falls back to uniform weights.
    """

    try:
        enc = tokenizer(
            text,
            return_offsets_mapping=True,
            return_tensors="np",
            padding=False,
            truncation=True,
            max_length=len(token_ids),
        )
        offsets = enc["offset_mapping"][0]  # [T, 2]
        mask = attention_mask.astype(bool)
        spans = offsets[mask, 1] - offsets[mask, 0]  # char_end - char_start
        # BOS/EOS have span 0 - so they contribute nothing
        return spans.astype(np.float64)
    except Exception:
        n_valid = int(attention_mask.sum())
        logger.debug("offset_mapping unavailable → uniform weights")
        return np.ones(n_valid, dtype=np.float64)


def spans_from_offset_mapping(
    offset_mapping: list[tuple[int, int]] | None,
    attention_mask: np.ndarray,
) -> np.ndarray | None:
    """Convert batch token offsets into per-token character span lengths."""
    if offset_mapping is None:
        return None

    mask = attention_mask.astype(bool)
    valid_offsets = np.asarray(offset_mapping, dtype=np.int64)[mask]
    spans = valid_offsets[:, 1] - valid_offsets[:, 0]
    return spans.astype(np.float64)


class SignatureBuilder:
    """
    Build signature matrices incrementally, prompt by prompt.
    """

    def __init__(self, n_prompts: int, n_features: int):
        self.n_prompts = n_prompts
        K = n_features
        self.sig_owmean = np.zeros((n_prompts, K), dtype=np.float32)
        self.sig_max = np.zeros((n_prompts, K), dtype=np.float32)
        self.sig_q90 = np.zeros((n_prompts, K), dtype=np.float32)
        # Binary is computed post hoc after we know per-feature thresholds
        self.prompt_idx = 0

    def add_prompt(self, acts: np.ndarray, char_spans: np.ndarray) -> None:
        """
        Add one prompt's aggregated signatures.
        """
        i = self.prompt_idx
        self.sig_owmean[i] = compute_owmean(acts, char_spans)
        self.sig_max[i] = compute_max(acts)
        self.sig_q90[i] = compute_q90(acts)
        self.prompt_idx += 1

    def compute_binary(self, percentile: float = 95.0) -> np.ndarray:
        """
        Compute binary firing matrix.
        """
        thresholds = np.percentile(self.sig_max, percentile, axis=0)  # [K]
        binary = (self.sig_max > thresholds[None, :]).astype(np.float32)
        return binary


def run_signatures(
    model_adapter,
    sae_adapter,
    texts: list[str],
    layer: int,
    selected_features: np.ndarray,
    batch_size: int = 16,
) -> SignatureBuilder:
    """
    Run Pass B: extract all signature matrices.
    """
    K = len(selected_features)
    builder = SignatureBuilder(len(texts), K)

    def chunked(lst, n):
        return [lst[i : i + n] for i in range(0, len(lst), n)]

    logger.info(
        "Signatures: %d prompts × %d features, layer %d",
        len(texts),
        K,
        layer,
    )

    prompt_counter = 0
    for batch_idx, batch_texts in enumerate(chunked(texts, batch_size)):
        tokens = model_adapter.tokenize(batch_texts, return_offsets=True)
        result = model_adapter.forward(
            tokens,
            capture_layer=layer,
            capture_logits=False,
            output_device=None,
            capture_mlp_post=getattr(sae_adapter, "requires_mlp_post", False),
        )

        hidden = result.hidden_states  # [B, T, d_model or d_mlp]
        mask = tokens.attention_mask.bool()

        for seq_idx in range(hidden.shape[0]):
            seq_mask = mask[seq_idx]
            seq_hidden = hidden[seq_idx][seq_mask]

            if seq_hidden.shape[0] == 0:
                builder.add_prompt(
                    np.zeros((0, K), dtype=np.float32),
                    np.zeros(0, dtype=np.float64),
                )
                prompt_counter += 1
                continue

            sae_out = sae_adapter.encode(seq_hidden)
            if hasattr(sae_out, "top_indices"):
                acts = extract_selected_activations_sparse(
                    sae_out.top_indices.detach().cpu().numpy(),
                    sae_out.top_acts.detach().float().cpu().numpy(),
                    selected_features,
                )
            else:
                if isinstance(sae_out, torch.Tensor):
                    acts = sae_out[:, selected_features].detach().float().cpu().numpy()
                else:
                    acts = np.asarray(sae_out)[:, selected_features]

            text = batch_texts[seq_idx]
            attn_mask = seq_mask.cpu().numpy()
            char_spans = spans_from_offset_mapping(
                tokens.offset_mapping[seq_idx] if tokens.offset_mapping is not None else None,
                attn_mask,
            )
            if char_spans is None:
                token_ids = tokens.input_ids[seq_idx].cpu().numpy()
                char_spans = get_char_spans(model_adapter.tokenizer, text, token_ids, attn_mask)

            min_len = min(acts.shape[0], len(char_spans))
            acts = acts[:min_len]
            char_spans = char_spans[:min_len]

            builder.add_prompt(acts, char_spans)
            prompt_counter += 1

        if (batch_idx + 1) % 10 == 0:
            logger.info(
                "  Batch %d done (%d / %d prompts)",
                batch_idx + 1,
                prompt_counter,
                len(texts),
            )

    return builder


def save_signatures(
    builder: SignatureBuilder,
    selected_features: np.ndarray,
    output_dir: Path,
    tag: str,
) -> None:
    """
    Save signature matrices to disk.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / f"sig_owmean_{tag}.npy", builder.sig_owmean)
    np.save(out_dir / f"sig_max_{tag}.npy", builder.sig_max)
    np.save(out_dir / f"sig_q90_{tag}.npy", builder.sig_q90)
    np.save(out_dir / f"sig_binary_{tag}.npy", builder.compute_binary())
    logger.info("Signatures saved to %s", out_dir)
