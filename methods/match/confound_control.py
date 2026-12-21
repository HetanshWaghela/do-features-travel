"""
Confound residualization for signature matrices.
Regresses out prompt-level metadata (length, domain, language) from each
feature's signature column, so that matching is driven by content rather
than superficial correlations.

This implements Level 1 → Level 2 filtering in the Universality Spectrum.
"""

from __future__ import annotations

import logging

import numpy as np
from sklearn.linear_model import LinearRegression

logger = logging.getLogger(__name__)


def build_confound_matrix(prompt_metadata: list[dict]) -> np.ndarray:
    """
    Build a confound matrix from prompt metadata.
    """
    n = len(prompt_metadata)

    # Continuous features
    lengths = np.array(
        [m.get("word_count", m.get("n_tokens", 50)) for m in prompt_metadata], dtype=np.float64
    )
    char_counts = np.array(
        [m.get("char_count", m.get("avg_char_span", 200)) for m in prompt_metadata],
        dtype=np.float64,
    )

    # One-hot: domain
    domains = sorted(set(m.get("domain", "unknown") for m in prompt_metadata))
    domain_map = {d: i for i, d in enumerate(domains)}
    domain_oh = np.zeros((n, len(domains)), dtype=np.float64)
    for i, m in enumerate(prompt_metadata):
        domain_oh[i, domain_map[m.get("domain", "unknown")]] = 1.0

    # One-hot: language
    languages = sorted(set(m.get("lang", m.get("language", "en")) for m in prompt_metadata))
    lang_map = {lang: i for i, lang in enumerate(languages)}
    lang_oh = np.zeros((n, len(languages)), dtype=np.float64)
    for i, m in enumerate(prompt_metadata):
        lang_oh[i, lang_map[m.get("lang", m.get("language", "en"))]] = 1.0

    confounds = np.column_stack(
        [
            lengths.reshape(-1, 1),
            char_counts.reshape(-1, 1),
            domain_oh,
            lang_oh,
        ]
    )

    logger.info("Confound matrix: %d prompts × %d confounds", n, confounds.shape[1])
    return confounds


def residualize(
    sig: np.ndarray,
    confounds: np.ndarray,
) -> np.ndarray:
    """Regress out confounds from each signature column.

    For each feature f:
        sig_resid[:, f] = sig[:, f] - LinearRegression().fit(confounds, sig[:, f]).predict(confounds)

    Returns:
        [P, K] residualized signatures
    """
    P, K = sig.shape
    resid = np.empty_like(sig)
    reg = LinearRegression()

    for f in range(K):
        reg.fit(confounds, sig[:, f])
        resid[:, f] = sig[:, f] - reg.predict(confounds)

    return resid


def residualize_pair(
    sig_a: np.ndarray,
    sig_b: np.ndarray,
    prompt_metadata: list[dict],
) -> tuple[np.ndarray, np.ndarray]:
    """Residualize both model's signatures against the same confounds.

    Returns:
        (sig_a_resid, sig_b_resid)
    """
    confounds = build_confound_matrix(prompt_metadata)
    return residualize(sig_a, confounds), residualize(sig_b, confounds)
