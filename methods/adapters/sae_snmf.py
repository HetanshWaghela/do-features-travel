"""Nonnegative least squares for a fitted semi-NMF dictionary.

Encoding consumes post-activation MLP states. Decoding projects coefficients
onto directions in the residual stream, so a direct reconstruction score on
the original MLP activations is undefined.
"""

from __future__ import annotations

import logging

import numpy as np
import torch

from .base import DictionaryDescriptor, SAEAdapter

logger = logging.getLogger(__name__)


def precompute_nnls(F: torch.Tensor):
    """Precompute F-only quantities reused across all NNLS solves.

    Returns (F_f32, FtF, inv_FtF, step) where step = 1/λ_max(FtF). These depend only on
    the fixed factor matrix, so they are computed once per model (not per prompt).
    """
    device = F.device
    F = F.float()
    K = F.shape[1]
    FtF = F.T @ F + 1e-6 * torch.eye(K, device=device)
    L = torch.linalg.eigvalsh(FtF)[-1].clamp_min(1e-12)
    step = float(1.0 / L)
    inv_FtF = torch.linalg.inv(FtF)
    return F, FtF, inv_FtF, step


@torch.no_grad()
def batched_nnls(
    X: torch.Tensor,
    F: torch.Tensor,
    n_iter: int = 150,
    chunk_size: int = 4096,
    tol: float = 1e-6,
    precomputed: tuple | None = None,
) -> torch.Tensor:
    """Solve ``min_{g>=0} ||a - F g||^2`` for every row a of X, batched (FISTA).

    Args:
        X: [T, d_mlp] activations (one row per token).
        F: [d_mlp, K] fixed factor matrix.
        n_iter: FISTA iterations.
        chunk_size: rows solved at once (bounds memory).
        precomputed: optional (F_f32, FtF, inv_FtF, step) from ``precompute_nnls`` to
            avoid recomputing the eigendecomposition/inverse on every call.

    Returns:
        G: [T, K] non-negative coefficients (float32).
    """
    if precomputed is None:
        F, FtF, inv_FtF, step = precompute_nnls(F)
    else:
        F, FtF, inv_FtF, step = precomputed
    device = F.device
    K = F.shape[1]

    out = torch.empty(X.shape[0], K, dtype=torch.float32, device=device)

    for start in range(0, X.shape[0], chunk_size):
        end = min(X.shape[0], start + chunk_size)
        Xc = X[start:end].to(device=device, dtype=torch.float32)
        XtF = Xc @ F  # [b, K] = (F^T a)^T per token
        # Warm start from the clamped unconstrained least-squares solution.
        G = torch.clamp_min(XtF @ inv_FtF, 0.0)
        Y = G.clone()
        t = 1.0
        for _ in range(n_iter):
            grad = Y @ FtF - XtF  # [b, K]
            G_new = torch.clamp_min(Y - step * grad, 0.0)
            t_new = 0.5 * (1.0 + (1.0 + 4.0 * t * t) ** 0.5)
            Y = G_new + ((t - 1.0) / t_new) * (G_new - G)
            if torch.max(torch.abs(G_new - G)) < tol:
                G = G_new
                break
            G = G_new
            t = t_new
        out[start:end] = G

    return out


class SNMFAdapter(SAEAdapter):
    """Adapter over fitted SNMF factors (F) and their residual-space directions."""

    requires_mlp_post = True

    def __init__(
        self,
        F_path: str,
        dirs_path: str,
        device: str | torch.device = "cpu",
        nnls_iters: int = 150,
    ):
        self._device = torch.device(device)
        self._nnls_iters = nnls_iters

        F = np.load(F_path, allow_pickle=False)  # [d_mlp, K]
        dirs = np.load(dirs_path, allow_pickle=False)  # [K, d_model]
        self._F = torch.from_numpy(F).to(self._device, dtype=torch.float32)
        self._dirs = torch.from_numpy(dirs).to(self._device, dtype=torch.float32)

        self._d_mlp, self._K = self._F.shape
        if self._dirs.shape[0] != self._K:
            raise ValueError(
                f"Factor/direction mismatch: F has {self._K} factors but dirs has "
                f"{self._dirs.shape[0]} rows"
            )
        self._d_model = self._dirs.shape[1]
        # Precompute F-only NNLS quantities once (reused across every encode call).
        self._nnls_pre = precompute_nnls(self._F)
        logger.info(
            "SNMFAdapter: K=%d factors, d_mlp=%d, d_model=%d on %s",
            self._K,
            self._d_mlp,
            self._d_model,
            self._device,
        )

    def encode(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """MLP-post activations [T, d_mlp] -> non-negative coefficients [T, K]."""
        if hidden_states.shape[-1] != self._d_mlp:
            raise ValueError(
                f"SNMFAdapter.encode expects MLP-post activations of width {self._d_mlp} "
                f"(capture with capture_mlp_post=True); got {hidden_states.shape[-1]}"
            )
        return batched_nnls(
            hidden_states,
            self._F,
            n_iter=self._nnls_iters,
            precomputed=self._nnls_pre,
        )

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """Reconstruct the residual-stream contribution: G @ dirs -> [*, d_model]."""
        return latents.to(self._device, dtype=torch.float32) @ self._dirs

    @property
    def latent_dim(self) -> int:
        return int(self._K)

    @property
    def d_model(self) -> int:
        return int(self._d_model)

    @property
    def sparsity_mode(self) -> str:
        return "snmf"

    @property
    def decoder_directions(self) -> torch.Tensor:
        return self._dirs

    @property
    def device(self) -> torch.device:
        return self._device

    def supports_reconstruction(self) -> bool:
        return False

    def descriptor(self) -> DictionaryDescriptor:
        return DictionaryDescriptor(
            kind="snmf",
            library=self.__class__.__name__,
            latent_dim=int(self._K),
            d_model=int(self._d_model),
            sparsity_mode="snmf",
            metadata={"d_mlp": int(self._d_mlp)},
        )
