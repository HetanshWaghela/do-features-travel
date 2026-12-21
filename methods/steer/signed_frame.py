"""A fixed, shared output frame for signed cross-model readouts.

The old metric reduced each model's logit changes with its own PCA basis and then fit a CCA, which
chooses a rotation and a sign per pair: it cannot tell a same-direction effect from an opposite one.
Here both models are read out on the same strings instead. A frame entry is a string that is exactly
one token in both tokenizers and decodes back unchanged, so "the log-probability of ' the' after this
prompt" means the same thing in Gemma and in Llama, and an effect keeps its sign.

The frame subset used in an experiment is chosen from baseline (unsteered) log-probabilities on
calibration prompts only, before any intervention is run, so the choice cannot favour any unit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FrameEntry:
    text: str
    id_a: int
    id_b: int


def _decode(tok, ids: list[int]) -> str:
    try:
        return tok.decode(ids, clean_up_tokenization_spaces=False)
    except TypeError:  # simple tokenizers without the keyword
        return tok.decode(ids)


def shared_single_token_strings(tok_a, tok_b) -> list[FrameEntry]:
    """Strings that are a single non-special token in both tokenizers and survive a round trip.

    Iterates over tokenizer B's vocabulary. Pure whitespace (for example a newline) is kept; strings
    with control characters or undecodable bytes are dropped.
    """
    special_a = set(getattr(tok_a, "all_special_ids", []) or [])
    special_b = set(getattr(tok_b, "all_special_ids", []) or [])
    out: list[FrameEntry] = []
    for tid in range(len(tok_b)):
        if tid in special_b:
            continue
        s = _decode(tok_b, [tid])
        if not s or "�" in s:
            continue
        if not s.isprintable() and s.strip() != "":
            continue
        if list(tok_b.encode(s, add_special_tokens=False)) != [tid]:
            continue
        ia = list(tok_a.encode(s, add_special_tokens=False))
        if len(ia) != 1 or ia[0] in special_a or _decode(tok_a, ia) != s:
            continue
        out.append(FrameEntry(s, int(ia[0]), int(tid)))
    return out


def select_frame(
    baseline_logp_a: np.ndarray,
    baseline_logp_b: np.ndarray,
    n_top: int = 768,
    n_random: int = 256,
    seed: int = 0,
) -> np.ndarray:
    """Pick frame columns using baseline log-probabilities only (no intervention data).

    Args:
        baseline_logp_a, baseline_logp_b: [n_calibration_prompts, n_entries] log-probabilities of
            every shared string at the final position of calibration prompts, in each model.
        n_top: entries with the largest mean probability, averaged over both models (where steering
            effects are visible).
        n_random: further entries drawn uniformly from the rest, for coverage of the tail.

    Returns sorted column indices into the entry list.
    """
    a, b = np.asarray(baseline_logp_a, float), np.asarray(baseline_logp_b, float)
    if a.shape != b.shape:
        raise ValueError(f"baseline shapes differ: {a.shape} vs {b.shape}")
    mass = 0.5 * (np.exp(a).mean(0) + np.exp(b).mean(0))
    order = np.argsort(-mass, kind="stable")
    top = order[: min(n_top, len(order))]
    rest = order[len(top) :]
    rng = np.random.default_rng(seed)
    extra = (
        rng.choice(rest, size=min(n_random, len(rest)), replace=False)
        if len(rest)
        else np.array([], int)
    )
    return np.sort(np.concatenate([top, extra]).astype(np.int64))


def frame_ids(
    entries: list[FrameEntry], columns: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Token-id arrays (model A, model B) for the chosen frame columns, in column order."""
    chosen = entries if columns is None else [entries[i] for i in columns]
    return (
        np.array([e.id_a for e in chosen], dtype=np.int64),
        np.array([e.id_b for e in chosen], dtype=np.int64),
    )
