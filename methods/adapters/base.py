"""Interfaces for a transformer capture and a fitted feature dictionary."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import torch


@dataclass
class BatchTokens:
    input_ids: torch.Tensor  # [B, T]
    attention_mask: torch.Tensor  # [B, T]
    offset_mapping: list | None  # list of [(start, end), ...] per sequence


@dataclass
class ForwardResult:
    hidden_states: torch.Tensor  # [B, T, d_model] or [B, T, d_mlp] for MLP capture
    logits: torch.Tensor | None  # [B, T, vocab], optional


@dataclass
class DictionaryDescriptor:
    """Benchmark-agnostic description of a loaded dictionary."""

    kind: str
    library: str
    latent_dim: int
    d_model: int
    sparsity_mode: str
    metadata: dict[str, Any]


class ModelAdapter(ABC):
    @abstractmethod
    def tokenize(
        self, texts: list[str], return_offsets: bool = False, max_length: int = 128
    ) -> BatchTokens: ...

    @abstractmethod
    def forward(
        self,
        tokens: BatchTokens,
        capture_layer: int,
        capture_logits: bool = True,
        output_device: str | torch.device | None = "cpu",
        capture_mlp_post: bool = False,
    ) -> ForwardResult: ...

    @abstractmethod
    def num_layers(self) -> int: ...

    @abstractmethod
    def d_model(self) -> int: ...

    @abstractmethod
    def model_name(self) -> str: ...


class SAEAdapter(ABC):
    @abstractmethod
    def encode(self, hidden_states: torch.Tensor) -> Any:
        """Encode hidden states → SAE latent space.

        Implementations may return either a dense tensor [*, d_sae] or a sparse
        encoder output exposing `top_indices`/`top_acts` for TopK SAEs.
        """
        ...

    @abstractmethod
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """Decode latents → model space. Returns [*, d_model]."""
        ...

    @property
    @abstractmethod
    def latent_dim(self) -> int:
        """Number of SAE latents (d_sae)."""
        ...

    @property
    @abstractmethod
    def d_model(self) -> int:
        """Residual stream dimension this SAE expects."""
        ...

    @property
    @abstractmethod
    def sparsity_mode(self) -> str:
        """Encoding mode such as jumprelu, topk or snmf."""
        ...

    @property
    @abstractmethod
    def decoder_directions(self) -> torch.Tensor:
        """W_dec [d_sae, d_model], each ROW is a feature direction."""
        ...

    @property
    @abstractmethod
    def device(self) -> torch.device:
        """Device this SAE lives on."""
        ...

    def reconstruct(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Best-effort hidden-state reconstruction for budget selection."""
        if not self.supports_reconstruction():
            raise ValueError("Encoding and decoding use different vector spaces")
        encoded = self.encode(hidden_states)
        if hasattr(encoded, "top_indices") and hasattr(encoded, "top_acts"):
            dense = torch.zeros(
                encoded.top_indices.shape[0],
                self.latent_dim,
                dtype=encoded.top_acts.dtype,
                device=encoded.top_acts.device,
            )
            dense.scatter_(1, encoded.top_indices, encoded.top_acts)
            return self.decode(dense)
        if isinstance(encoded, torch.Tensor):
            return self.decode(encoded)
        return self.decode(torch.as_tensor(encoded, device=self.device))

    def supports_reconstruction(self) -> bool:
        return True

    def descriptor(self) -> DictionaryDescriptor:
        return DictionaryDescriptor(
            kind="sae",
            library=self.__class__.__name__,
            latent_dim=int(self.latent_dim),
            d_model=int(self.d_model),
            sparsity_mode=self.sparsity_mode,
            metadata={},
        )
