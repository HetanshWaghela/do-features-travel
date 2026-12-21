"""Reproducible banks of comparison directions with independent model seeds."""

from __future__ import annotations

import hashlib
import math
import zlib
from dataclasses import dataclass

import numpy as np

ROLES = ("fit", "calibrate", "audit")


def bank_seed(root_seed: int, role: str, model_tag: str) -> np.random.SeedSequence:
    """Seed stream for one (role, model) bank. Stable across Python processes (crc32, not hash())."""
    if role not in ROLES:
        raise ValueError(f"role must be one of {ROLES}, got {role!r}")
    return np.random.SeedSequence(
        [int(root_seed), zlib.crc32(role.encode()), zlib.crc32(model_tag.encode())]
    )


def random_unit_directions(n: int, d_model: int, seed: np.random.SeedSequence) -> np.ndarray:
    """[n, d_model] float32 directions, uniform on the sphere (normalized Gaussian draws)."""
    g = np.random.default_rng(seed).standard_normal((n, d_model))
    return (g / np.linalg.norm(g, axis=1, keepdims=True)).astype(np.float32)


@dataclass(frozen=True)
class BankSpec:
    model_tag: str
    d_model: int
    sizes: tuple[tuple[str, int], ...] = (("fit", 8), ("calibrate", 19), ("audit", 20))
    root_seed: int = 20261110


def make_banks(spec: BankSpec) -> dict[str, np.ndarray]:
    """One independent bank per role, e.g. {'fit': [8, d], 'calibrate': [19, d], 'audit': [20, d]}."""
    return {
        role: random_unit_directions(
            n, spec.d_model, bank_seed(spec.root_seed, role, spec.model_tag)
        )
        for role, n in spec.sizes
    }


def bank_manifest(spec: BankSpec, banks: dict[str, np.ndarray]) -> dict:
    """Provenance record: sizes and content hashes, so a later run can prove it used the same draws."""
    return {
        "model_tag": spec.model_tag,
        "d_model": spec.d_model,
        "root_seed": spec.root_seed,
        "banks": {
            role: {"n": int(arr.shape[0]), "sha256": hashlib.sha256(arr.tobytes()).hexdigest()}
            for role, arr in banks.items()
        },
    }


def references_needed(alpha: float = 0.05, n_tests: int = 1) -> int:
    """Smallest number of independent references whose rank p-value floor 1/(n+1) reaches alpha/n_tests.

    This is a resolution bound, not a power guarantee: 19 for p = 0.05, 99 for p = 0.01, and 319 for
    16 Bonferroni-corrected tests at familywise 0.05.
    """
    if not 0 < alpha < 1 or n_tests < 1:
        raise ValueError("need 0 < alpha < 1 and n_tests >= 1")
    return math.ceil(n_tests / alpha - 1e-9) - 1


def zero_failure_upper_bound(n_audit: int, confidence: float = 0.95) -> float:
    """One-sided upper confidence bound on a false-positive rate after 0 failures in n_audit cases.

    20 clean cases still allow 13.9%; 59 are needed to bound the rate below 5% at 95% confidence.
    """
    if n_audit < 1:
        raise ValueError("n_audit must be >= 1")
    return 1.0 - (1.0 - confidence) ** (1.0 / n_audit)
