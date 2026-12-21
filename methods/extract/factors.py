"""Collect MLP-post activations and project fitted semi-NMF factors into the residual stream."""

from __future__ import annotations

import logging

import torch

logger = logging.getLogger(__name__)


@torch.inference_mode()
def collect_mlp_post(
    model,
    texts: list[str],
    layer: int,
    batch_size: int,
    max_length: int,
    max_tokens: int | None,
) -> torch.Tensor:
    """Collect non-pad, non-BOS MLP-post activations → [n_tokens, d_mlp] (CPU float32)."""
    bos_id = model.tokenizer.bos_token_id
    chunks: list[torch.Tensor] = []
    total = 0
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        tokens = model.tokenize(batch, max_length=max_length)
        result = model.forward(
            tokens,
            capture_layer=layer,
            capture_logits=False,
            output_device=None,
            capture_mlp_post=True,
        )
        hidden = result.hidden_states  # [B, T, d_mlp]
        mask = tokens.attention_mask.bool()
        if bos_id is not None:
            mask &= tokens.input_ids != bos_id
        sel = hidden[mask].to("cpu", dtype=torch.float32)  # [n_valid, d_mlp]
        chunks.append(sel)
        total += sel.shape[0]
        if (i // batch_size + 1) % 20 == 0:
            logger.info("  collected %d tokens (%d/%d prompts)", total, i + len(batch), len(texts))
        if max_tokens is not None and total >= max_tokens:
            break
    acts = torch.cat(chunks, dim=0)
    if max_tokens is not None and acts.shape[0] > max_tokens:
        acts = acts[:max_tokens]
    logger.info("Collected activation matrix: %s", tuple(acts.shape))
    return acts


@torch.no_grad()
def compute_residual_dirs(
    down,  # MLP down-projection module (held on CPU)
    post_norm,  # Gemma post_feedforward_layernorm module, or None
    F: torch.Tensor,  # [d_mlp, K]
    is_gemma: bool,
) -> torch.Tensor:
    """Project factors into residual space → [K, d_model].

    We run each factor through the MLP down-projection module itself (subtracting the
    bias contribution), which gives ``W_out @ f`` regardless of whether the module is a
    Linear (Gemma/Llama) or a Conv1D (GPT-2). For Gemma-2 the MLP output additionally
    passes through ``post_feedforward_layernorm`` before the residual, so we apply it.

    ``down``/``post_norm`` are passed in (rather than the model) so the full model can be
    freed before the fit to leave GPU memory for the activation matrix.
    """
    w_dtype = down.weight.dtype
    w_device = down.weight.device
    FT = F.t().to(device=w_device, dtype=w_dtype)  # [K, d_mlp]
    dirs_raw = down(FT).float()  # [K, d_model]
    bias = getattr(down, "bias", None)
    if bias is not None:
        dirs_raw = dirs_raw - bias.detach().float().unsqueeze(0)
    if is_gemma:
        if post_norm is None:
            logger.warning("Gemma post_feedforward_layernorm not found; using raw projection")
        else:
            dirs_raw = post_norm(dirs_raw.to(w_device, dtype=w_dtype)).float()
    return dirs_raw.cpu()
