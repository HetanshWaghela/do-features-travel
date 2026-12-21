"""Sparse top-k dictionary with a separate explicit dense conversion."""

import torch

from .base import SAEAdapter


class SparsifyAdapter(SAEAdapter):
    def __init__(self, sae):
        self.sae = sae
        self._device = self.sae.W_dec.device

    def encode(self, hidden_states):
        # Sparsify expects (N, D) not (B, T, D), flatten first
        orig_shape = hidden_states.shape
        flat = hidden_states.reshape(-1, orig_shape[-1]).to(self._device)
        result = self.sae.encode(flat)
        # result is EncoderOutput with top_indices [N, k] and top_acts [N, k]
        # Return sparse output directly, avoid densifying to [N, 131072]
        # Downstream code checks hasattr(sae_out, 'top_indices') for sparse path
        return result

    def encode_dense(self, hidden_states):
        """Encode and densify, only use when dense output is explicitly needed."""
        orig_shape = hidden_states.shape
        flat = hidden_states.reshape(-1, orig_shape[-1]).to(self._device)
        result = self.sae.encode(flat)
        dense = torch.zeros(
            flat.shape[0],
            self.latent_dim,
            device=result.top_acts.device,
            dtype=result.top_acts.dtype,
        )
        dense.scatter_(1, result.top_indices, result.top_acts)
        return dense.reshape(*orig_shape[:-1], self.latent_dim)

    def decode(self, latents):
        # Sparsify decode expects (top_acts, top_indices), not dense
        # Convert dense back to sparse for decoding
        orig_shape = latents.shape
        flat = latents.reshape(-1, latents.shape[-1]).to(self._device)
        topk = min(self.sae.cfg.k, flat.shape[-1])
        top_acts, top_indices = flat.topk(topk, dim=-1)
        decoded = self.sae.decode(top_acts, top_indices)
        return decoded.reshape(*orig_shape[:-1], self.sae.d_in)

    @property
    def latent_dim(self):
        return self.sae.num_latents

    @property
    def d_model(self):
        return self.sae.d_in

    @property
    def sparsity_mode(self):
        return "topk"

    @property
    def decoder_directions(self):
        return self.sae.W_dec  # [num_latents, d_in], rows are features

    @property
    def device(self):
        return self._device
