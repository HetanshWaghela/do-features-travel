"""Signed add and pull interventions with cached upper-block evaluation.

The same output strings retain their sign. Each intervention has its own
calibration. The cache check compares the accelerated path with a full forward pass."""

from __future__ import annotations

import dataclasses
import logging
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)


@dataclass
class TokenPositions:
    """Explicit positions to intervene on, per prompt: {prompt row: token indices}.

    The prompt row is the prompt's index in the list the batches were built from (batches must carry
    it as `tokens.rows`); token indices count from the prompt's first real token (0 is BOS when the
    tokenizer adds one), so they do not depend on padding side or batch composition. Prompts without
    an entry get no intervention. Batches without `rows` (e.g. calibration batches) are refused, so a
    per-prompt placement can never be applied to the wrong prompts.
    """

    by_row: dict
    label: str = "tokens"

    def mask(self, attention_mask: torch.Tensor, rows) -> torch.Tensor:
        real = attention_mask.bool()
        out = torch.zeros_like(real)
        first = real.long().argmax(dim=1)  # first real token: 0 with right padding
        for i, r in enumerate(rows):
            pos = self.by_row.get(int(r))
            if not pos:
                continue
            idx = torch.as_tensor(list(pos), dtype=torch.long) + first[i]
            if int(idx.max()) >= real.shape[1] or not bool(real[i, idx].all()):
                raise ValueError(
                    f"{self.label}: positions {list(pos)} of prompt row {r} fall outside its real tokens"
                )
            out[i, idx] = True
        return out


@dataclass
class Intervention:
    name: str
    kind: str  # "add" or "pull"
    vector: torch.Tensor  # unit direction (add) or target point (pull), [d_model]
    alpha: float = 0.0
    positions: str | int | TokenPositions = (
        "all"  # "all", "last", w > 0: the last w real tokens, -w: all
    )
    # but the last w, or explicit per-prompt TokenPositions

    def __post_init__(self) -> None:
        if self.kind not in ("add", "pull"):
            raise ValueError(f"kind must be 'add' or 'pull', got {self.kind!r}")
        ok = (
            isinstance(self.positions, TokenPositions)
            or self.positions in ("all", "last")
            or (isinstance(self.positions, int) and self.positions != 0)
        )
        if not ok:
            raise ValueError(
                f"positions must be 'all', 'last', a nonzero int or TokenPositions, got {self.positions!r}"
            )
        self.vector = torch.as_tensor(self.vector, dtype=torch.float32).flatten()
        if self.kind == "add":
            norm = float(self.vector.norm())
            if not norm > 0:
                raise ValueError(f"{self.name}: zero direction")
            self.vector = self.vector / norm

    def with_alpha(self, alpha: float, suffix: str = "") -> "Intervention":
        return dataclasses.replace(self, alpha=float(alpha), name=self.name + suffix)


def position_mask(attention_mask: torch.Tensor, positions, rows=None) -> torch.Tensor:
    """[B, T] bool mask of the positions to intervene on. Works for left or right padding. Explicit
    TokenPositions need the batch's prompt rows."""
    real = attention_mask.bool()
    if isinstance(positions, TokenPositions):
        if rows is None:
            raise ValueError(
                f"{positions.label}: explicit token positions need batches that carry prompt rows"
            )
        return positions.mask(attention_mask, rows)
    if positions == "all":
        return real
    from_end = real.flip(1).long().cumsum(1).flip(1) * real.long()  # 1 at the last real token
    if isinstance(positions, int) and positions < 0:
        return real & (from_end > -positions)
    window = 1 if positions == "last" else int(positions)
    return real & (from_end >= 1) & (from_end <= window)


def touches(iv: Intervention, rows) -> bool:
    """False only for explicit TokenPositions with no entry for any of `rows`: such an intervention
    leaves the batch unchanged, so its effect there is exactly zero and its forward can be skipped.
    Batches without rows count as touched, so position_mask still refuses them."""
    if not isinstance(iv.positions, TokenPositions) or rows is None:
        return True
    return any(iv.positions.by_row.get(int(r)) for r in rows)


def last_token_index(attention_mask: torch.Tensor) -> torch.Tensor:
    """Index of the last real token in each row (left or right padding)."""
    idx = torch.arange(attention_mask.shape[1], device=attention_mask.device)
    return (attention_mask.long() * idx).amax(dim=1)


@dataclass
class _RowPlan:
    """Per-row intervention tensors for one stacked forward pass."""

    vectors: torch.Tensor  # [R, d]
    alphas: torch.Tensor  # [R]
    pull: torch.Tensor  # [R] 1.0 for pull, 0.0 for add
    mask: torch.Tensor  # [R, T] bool


def _row_plan(
    interventions: list[Intervention], attention_mask: torch.Tensor, rows=None
) -> _RowPlan:
    b = attention_mask.shape[0]
    return _RowPlan(
        vectors=torch.stack([iv.vector for iv in interventions]).repeat_interleave(b, dim=0),
        alphas=torch.tensor(
            [iv.alpha for iv in interventions], dtype=torch.float32
        ).repeat_interleave(b),
        pull=torch.tensor(
            [iv.kind == "pull" for iv in interventions], dtype=torch.float32
        ).repeat_interleave(b),
        mask=torch.cat(
            [position_mask(attention_mask, iv.positions, rows) for iv in interventions], dim=0
        ),
    )


def _apply_plan(h: torch.Tensor, plan: _RowPlan) -> torch.Tensor:
    v = plan.vectors.to(h.device, torch.float32)[:, None, :]
    a = plan.alphas.to(h.device)[:, None, None]
    f = plan.pull.to(h.device)[:, None, None]
    m = plan.mask.to(h.device)[:, :, None].float()
    hf = h.float()
    return (hf + a * m * (v - f * hf)).to(h.dtype)


def _decoder(model):
    return model.get_decoder() if hasattr(model, "get_decoder") else model.model


def _head_logits(model, h: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """LM-head logits at each row's last real token from final-norm hidden states [B, T, d]."""
    li = last_token_index(attention_mask.to(h.device))
    logits = model.get_output_embeddings()(h[torch.arange(h.shape[0], device=h.device), li]).float()
    cap = getattr(model.config, "final_logit_softcapping", None)
    if cap:
        logits = torch.tanh(logits / cap) * cap
    return logits


def _last_token_logits(
    model, input_ids: torch.Tensor, attention_mask: torch.Tensor
) -> torch.Tensor:
    """Logits at each row's last real token, computed from that token's hidden state only.

    Matches the full forward for decoder-only HF models: the decoder output already includes the final
    norm, and Gemma 2's final logit soft-capping is applied when the config has it.
    """
    out = _decoder(model)(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    h = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
    return _head_logits(model, h, attention_mask)


@torch.no_grad()
def final_logprobs(
    model_adapter, tokens, layer: int | None = None, interventions: list[Intervention] | None = None
) -> torch.Tensor:
    """Log-probabilities at the last real token, float32.

    Without interventions: [B, V]. With k interventions the batch is repeated k times and row
    j*B + i is prompt i under intervention j, returned as [k*B, V].
    """
    input_ids, attention_mask = tokens.input_ids, tokens.attention_mask
    handle = None
    if interventions:
        k = len(interventions)
        plan = _row_plan(interventions, attention_mask.cpu(), getattr(tokens, "rows", None))
        input_ids = input_ids.repeat(k, 1)
        attention_mask = attention_mask.repeat(k, 1)

        def hook(_module, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            h2 = _apply_plan(h, plan)
            return (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2

        handle = model_adapter.get_layer_module(layer).register_forward_hook(hook)
    try:
        logits = _last_token_logits(model_adapter.model, input_ids, attention_mask)
    finally:
        if handle is not None:
            handle.remove()
    return F.log_softmax(logits, dim=-1)


@dataclass
class UpperCache:
    """What `upper_logprobs` needs to rerun only the blocks after `layer` on one prompt batch."""

    layer: int
    hidden: torch.Tensor  # output of block `layer`, [B, T, d]
    attention_mask: torch.Tensor  # [B, T] tokenizer mask
    calls: list  # per later block: (hidden passed positionally, other positional args, kwargs)
    rows: tuple | None = None  # the batch's prompt rows, for explicit TokenPositions


def _expand(x, b: int, k: int):
    """Repeat batch-major tensors (dim >= 2, leading size b) k times, recursing into containers.

    1-D tensors such as cache_position are never batch-major, so they are left alone; tensors with a
    broadcast leading size of 1 are repeated only when b is 1, which is harmless.
    """
    if k == 1:
        return x
    if isinstance(x, torch.Tensor):
        return x.repeat(k, *([1] * (x.dim() - 1))) if x.dim() >= 2 and x.shape[0] == b else x
    if isinstance(x, tuple):
        return tuple(_expand(v, b, k) for v in x)
    if isinstance(x, list):
        return [_expand(v, b, k) for v in x]
    if isinstance(x, dict):
        return {key: _expand(v, b, k) for key, v in x.items()}
    return x


@torch.no_grad()
def capture_upper_cache(model_adapter, layer: int, tokens) -> tuple[torch.Tensor, UpperCache]:
    """Baseline log-probabilities [B, V] plus the cache for rerunning blocks after `layer`."""
    model = model_adapter.model
    blocks = _decoder(model).layers
    if model_adapter.get_layer_module(layer) is not blocks[layer]:
        raise ValueError("get_layer_module(layer) is not the decoder's block `layer`; cannot cache")
    store: dict = {}
    calls: dict = {}

    def out_hook(_module, _inp, out):
        store["h"] = (out[0] if isinstance(out, tuple) else out).detach().clone()

    def make_pre(i: int):
        def pre(_module, args, kwargs):
            if args:
                calls[i] = (True, tuple(args[1:]), dict(kwargs))
            else:
                kw = dict(kwargs)
                kw.pop("hidden_states")
                calls[i] = (False, (), kw)

        return pre

    handles = [blocks[layer].register_forward_hook(out_hook)]
    handles += [
        blocks[i].register_forward_pre_hook(make_pre(i), with_kwargs=True)
        for i in range(layer + 1, len(blocks))
    ]
    try:
        logits = _last_token_logits(model, tokens.input_ids, tokens.attention_mask)
    finally:
        for h in handles:
            h.remove()
    cache = UpperCache(
        layer,
        store["h"],
        tokens.attention_mask,
        [calls[i] for i in range(layer + 1, len(blocks))],
        getattr(tokens, "rows", None),
    )
    return F.log_softmax(logits, dim=-1), cache


@torch.no_grad()
def upper_logprobs(
    model_adapter, cache: UpperCache, interventions: list[Intervention]
) -> torch.Tensor:
    """Same output as final_logprobs(model_adapter, tokens, cache.layer, interventions), [k*B, V],
    computed by rerunning only the blocks after the steered one."""
    model = model_adapter.model
    decoder = _decoder(model)
    k, b = len(interventions), int(cache.hidden.shape[0])
    plan = _row_plan(interventions, cache.attention_mask.cpu(), cache.rows)
    h = _apply_plan(cache.hidden.repeat(k, 1, 1), plan)
    for block, (positional, extra, kwargs) in zip(decoder.layers[cache.layer + 1 :], cache.calls):
        extra, kwargs = _expand(extra, b, k), _expand(kwargs, b, k)
        out = block(h, *extra, **kwargs) if positional else block(*extra, hidden_states=h, **kwargs)
        h = out[0] if isinstance(out, tuple) else out
    h = decoder.norm(h)
    return F.log_softmax(_head_logits(model, h, cache.attention_mask.repeat(k, 1)), dim=-1)


@torch.no_grad()
def check_upper_cache(model_adapter, layer: int, tokens, interventions: list[Intervention]) -> dict:
    """Largest absolute log-probability gap between the cached and the full hooked forward.

    Run once on the real model before a collection: the cache relies on later blocks being pure
    functions of (hidden state, captured arguments), which a new transformers release could break.
    """
    lp0_full = final_logprobs(model_adapter, tokens)
    lp1_full = final_logprobs(model_adapter, tokens, layer, interventions)
    lp0, cache = capture_upper_cache(model_adapter, layer, tokens)
    lp1 = upper_logprobs(model_adapter, cache, interventions)
    return {
        "baseline_max_abs": float((lp0 - lp0_full).abs().max()),
        "steered_max_abs": float((lp1 - lp1_full).abs().max()),
        "steered_kl_max": float(_kl(lp1_full, lp1).max()),
    }


def _kl(lp0: torch.Tensor, lp1: torch.Tensor) -> torch.Tensor:
    """KL(p0 || p1) per row over the full vocabulary."""
    return (lp0.exp() * (lp0 - lp1)).sum(-1).clamp_min(0)


@dataclass
class SignedReadout:
    names: list[str]
    alphas: np.ndarray  # [n_iv]
    effects: (
        np.ndarray
    )  # [n_iv, P, S] float16, steered minus baseline log-probability of frame strings
    kl: np.ndarray  # [n_iv, P] float32, KL(baseline || steered) over the full vocabulary
    baseline: np.ndarray  # [P, S] float32, baseline log-probabilities of frame strings
    baseline_entropy: np.ndarray  # [P] float32

    def save(self, path) -> None:
        np.savez_compressed(
            path,
            names=np.array(self.names),
            alphas=self.alphas,
            effects=self.effects,
            kl=self.kl,
            baseline=self.baseline,
            baseline_entropy=self.baseline_entropy,
        )

    @classmethod
    def load(cls, path) -> "SignedReadout":
        z = np.load(path, allow_pickle=False)
        return cls(
            [str(n) for n in z["names"]],
            z["alphas"],
            z["effects"],
            z["kl"],
            z["baseline"],
            z["baseline_entropy"],
        )


def collect_signed_readouts(
    model_adapter,
    layer: int,
    interventions: list[Intervention],
    prompt_batches: list,
    frame_token_ids,
    interventions_per_forward: int = 4,
    use_cache: bool = True,
) -> SignedReadout:
    """Run every intervention on every prompt batch and read out the frame strings.

    One baseline forward per batch; interventions are stacked `interventions_per_forward` at a time.
    With `use_cache` the blocks up to `layer` run once per batch (see capture_upper_cache).
    Interventions with explicit positions run only on batches holding one of their prompts (see
    touches); elsewhere their effects and KL stay exactly zero.
    """
    ids = torch.as_tensor(np.asarray(frame_token_ids), dtype=torch.long)
    n_prompts = sum(int(t.input_ids.shape[0]) for t in prompt_batches)
    n_iv, n_s = len(interventions), len(ids)
    effects = np.zeros((n_iv, n_prompts, n_s), dtype=np.float16)
    kl = np.zeros((n_iv, n_prompts), dtype=np.float32)
    base = np.zeros((n_prompts, n_s), dtype=np.float32)
    ent = np.zeros(n_prompts, dtype=np.float32)
    row = 0
    for tokens in prompt_batches:
        b = int(tokens.input_ids.shape[0])
        if use_cache:
            lp0, cache = capture_upper_cache(model_adapter, layer, tokens)
        else:
            lp0, cache = final_logprobs(model_adapter, tokens), None
        idd = ids.to(lp0.device)
        f0 = lp0[:, idd]
        base[row : row + b] = f0.cpu().numpy()
        ent[row : row + b] = (-(lp0.exp() * lp0).sum(-1)).cpu().numpy()
        rows = getattr(tokens, "rows", None)
        active = [i for i, iv in enumerate(interventions) if touches(iv, rows)]
        for g0 in range(0, len(active), interventions_per_forward):
            gi = active[g0 : g0 + interventions_per_forward]
            group = [interventions[i] for i in gi]
            lp1 = (
                upper_logprobs(model_adapter, cache, group)
                if cache is not None
                else final_logprobs(model_adapter, tokens, layer, group)
            ).view(len(group), b, -1)
            effects[gi, row : row + b] = (
                (lp1[:, :, idd] - f0[None]).cpu().numpy().astype(np.float16)
            )
            kl[gi, row : row + b] = _kl(lp0[None], lp1).cpu().numpy()
        row += b
    return SignedReadout(
        [iv.name for iv in interventions],
        np.array([iv.alpha for iv in interventions], np.float32),
        effects,
        kl,
        base,
        ent,
    )


@torch.no_grad()
def median_hidden_norm(model_adapter, layer: int, prompt_batches: list) -> float:
    """Median residual-stream norm at the output of `layer` over real tokens: the scale for 'add' doses."""
    captured: list[torch.Tensor] = []

    def hook(_module, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        captured.append(h.float().norm(dim=-1).cpu())

    handle = model_adapter.get_layer_module(layer).register_forward_hook(hook)
    norms = []
    try:
        for tokens in prompt_batches:
            captured.clear()
            _decoder(model_adapter.model)(
                input_ids=tokens.input_ids, attention_mask=tokens.attention_mask, use_cache=False
            )
            norms.append(captured[0][tokens.attention_mask.cpu().bool()])
    finally:
        handle.remove()
    return float(torch.cat(norms).median())


@torch.no_grad()
def calibrate_alphas(
    model_adapter,
    layer: int,
    interventions: list[Intervention],
    calib_batches: list,
    target_kl: float = 0.1,
    hidden_norm: float | None = None,
    n_steps: int = 10,
    rel_tol: float = 0.1,
    interventions_per_forward: int = 8,
    use_cache: bool = True,
    method: str = "bisect",
    initial: tuple[float, float] = (0.35, 0.3),
) -> list[tuple[float, float]]:
    """Doses giving a median per-prompt KL of about `target_kl` on calibration prompts, all at once.

    Runs in parallel over interventions. 'add' doses live in [1e-3, 4] times `hidden_norm` (the
    median residual norm at the layer); 'pull' doses in (0, 1]. Returns (alpha, achieved median KL)
    per intervention. When even the largest dose falls short of the target, that dose is returned
    and a warning is logged.

    method "bisect": evaluate the largest dose, then bisect (geometric for 'add', linear for
    'pull'); about n_steps + 1 evaluations per intervention.
    method "secant": start at `initial` (fraction of hidden_norm for 'add', alpha for 'pull') and
    step in log dose against log KL, which is close to a straight line of slope 2 near zero
    (KL is quadratic in a small perturbation); the slope is re-estimated from the last two points
    and clamped to [0.5, 4]. Usually 3 or 4 evaluations. Doses stay inside the bounds above.
    """
    if method not in ("bisect", "secant"):
        raise ValueError(f"method must be 'bisect' or 'secant', got {method!r}")
    if any(iv.kind == "add" for iv in interventions) and hidden_norm is None:
        raise ValueError("'add' calibration needs hidden_norm (see median_hidden_norm)")
    if use_cache:  # the caches hold one block output per batch: small next to the model
        baselines, caches = map(
            list, zip(*(capture_upper_cache(model_adapter, layer, t) for t in calib_batches))
        )
    else:
        baselines, caches = (
            [final_logprobs(model_adapter, t) for t in calib_batches],
            [None] * len(calib_batches),
        )
    n = len(interventions)
    geometric = np.array([iv.kind == "add" for iv in interventions])
    lo = np.where(geometric, 1e-3 * (hidden_norm or 1.0), 0.0)
    hi = np.where(geometric, 4.0 * (hidden_norm or 1.0), 1.0)

    def median_kls(idx: np.ndarray, alphas: np.ndarray) -> np.ndarray:
        """Median calibration KL for interventions `idx` at doses `alphas` (parallel arrays)."""
        trial = [interventions[i].with_alpha(a) for i, a in zip(idx, alphas)]
        per_iv: list[list[torch.Tensor]] = [[] for _ in trial]
        for t, lp0, cache in zip(calib_batches, baselines, caches):
            b = int(t.input_ids.shape[0])
            for g0 in range(0, len(trial), interventions_per_forward):
                group = trial[g0 : g0 + interventions_per_forward]
                lp1 = (
                    upper_logprobs(model_adapter, cache, group)
                    if cache is not None
                    else final_logprobs(model_adapter, t, layer, group)
                ).view(len(group), b, -1)
                kl = _kl(lp0[None], lp1).cpu()
                for j in range(len(group)):
                    per_iv[g0 + j].append(kl[j])
        return np.array([float(torch.cat(v).median()) for v in per_iv])

    if method == "secant":
        return _secant_doses(
            interventions,
            median_kls,
            geometric,
            lo,
            hi,
            target_kl,
            rel_tol,
            n_steps,
            np.where(geometric, initial[0] * (hidden_norm or 1.0), initial[1]),
        )
    k_hi = median_kls(np.arange(n), hi)
    alpha, k = hi.copy(), k_hi.copy()
    active = k_hi >= target_kl
    for i in np.where(~active)[0]:
        logger.warning(
            "%s: KL %.4f at the largest dose %.4g is below the target %.4g",
            interventions[i].name,
            k_hi[i],
            hi[i],
            target_kl,
        )
    for _ in range(n_steps):
        if not active.any():
            break
        mid = np.where(geometric, np.sqrt(np.maximum(lo, 1e-12) * hi), 0.5 * (lo + hi))
        idx = np.where(active)[0]
        alpha[idx] = mid[idx]
        k[idx] = median_kls(idx, mid[idx])
        done = active & (np.abs(k - target_kl) <= rel_tol * target_kl)
        below = active & ~done & (k < target_kl)
        above = active & ~done & (k >= target_kl)
        lo = np.where(below, alpha, lo)
        hi = np.where(above, alpha, hi)
        active &= ~done
    return [(float(a), float(kk)) for a, kk in zip(alpha, k)]


def _secant_doses(interventions, median_kls, geometric, lo, hi, target_kl, rel_tol, n_steps, start):
    """Log-log secant search for calibrate_alphas(method="secant")."""
    n = len(interventions)
    alpha = np.clip(start, np.maximum(lo, 1e-6), hi).astype(np.float64)
    k = median_kls(np.arange(n), alpha)
    prev_a, prev_k = np.full(n, np.nan), np.full(n, np.nan)
    active = np.abs(k - target_kl) > rel_tol * target_kl
    for _ in range(n_steps):
        if not active.any():
            break
        idx = np.where(active)[0]
        slope = np.full(len(idx), 2.0)
        ok = (
            np.isfinite(prev_a[idx])
            & (prev_k[idx] > 0)
            & (k[idx] > 0)
            & (prev_a[idx] != alpha[idx])
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            est = np.log(k[idx] / prev_k[idx]) / np.log(alpha[idx] / prev_a[idx])
        slope = np.where(ok & np.isfinite(est), np.clip(est, 0.5, 4.0), slope)
        with np.errstate(divide="ignore"):
            step = np.where(
                k[idx] > 0, (target_kl / np.maximum(k[idx], 1e-30)) ** (1.0 / slope), 8.0
            )
        new = np.clip(alpha[idx] * np.clip(step, 1 / 16, 16), np.maximum(lo[idx], 1e-6), hi[idx])
        stuck = new == alpha[idx]  # pinned at a bound that cannot reach the target
        prev_a[idx], prev_k[idx] = alpha[idx], k[idx]
        alpha[idx] = new
        k[idx] = median_kls(idx, new)
        active[idx[stuck]] = False
        active &= np.abs(k - target_kl) > rel_tol * target_kl
    for i in np.where(np.abs(k - target_kl) > rel_tol * target_kl)[0]:
        logger.warning(
            "%s: secant calibration ended at KL %.4g (target %.4g, alpha %.4g)",
            interventions[i].name,
            k[i],
            target_kl,
            alpha[i],
        )
    return [(float(a), float(kk)) for a, kk in zip(alpha, k)]
