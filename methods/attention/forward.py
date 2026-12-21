"""Unfused GPT-NeoX inference on the pinned small checkpoint. Two queries per prefix."""

import json
import math

import numpy as np
from safetensors.numpy import load_file

from .storage import require, verify_model


def gelu(x):
    scaled = (x / math.sqrt(2)).ravel()
    y = np.fromiter(map(math.erf, scaled), dtype=x.dtype, count=x.size).reshape(x.shape)
    return x * 0.5 * (1 + y)


def center(x):
    xc = x - x.mean(-1, keepdims=True)
    return xc, np.sqrt((xc * xc).mean(-1, keepdims=True) + 1.0e-5)


def layernorm(x, params):
    xc, s = center(x)
    return xc / s * params[0] + params[1]


def affine(x, params):
    return x @ params[0].T + params[1]


def softmax(s):
    e = np.exp(s - s.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


class Block:
    def __init__(self, number, weights, dtype):
        def par(name, shape):
            pre = "gpt_neox.layers.%d.%s." % (number, name)
            return weights(pre + "weight", shape), weights(pre + "bias", shape[:1])

        self.attln = par("input_layernorm", (128,))
        self.mlpln = par("post_attention_layernorm", (128,))
        self.qkv = par("attention.query_key_value", (384, 128))
        self.out = par("attention.dense", (128, 128))
        self.w1 = par("mlp.dense_h_to_4h", (512, 128))
        self.w2 = par("mlp.dense_4h_to_h", (128, 512))
        # A quarter of each head width is rotated. NeoX pairs two halves.
        f = 1.0 / (10000.0 ** (np.arange(4, dtype=dtype) / 4))
        phase = np.arange(30, dtype=dtype)[:, None] * f
        self.cos = np.cos(phase)
        self.sin = np.sin(phase)

    def parts(self, h):
        return np.moveaxis(
            affine(layernorm(h, self.attln), self.qkv).reshape(*h.shape[:-1], 4, 3, 32), -2, 0
        )

    def rope(self, z, positions):
        # leading axes = sample, head, token for full pass, or sample, head for last position
        a, b = z[..., :4], z[..., 4:8]
        c = self.cos[positions]
        s = self.sin[positions]
        return np.concatenate((a * c - b * s, b * c + a * s, z[..., 8:]), axis=-1)

    def mlp(self, h):
        return affine(gelu(affine(layernorm(h, self.mlpln), self.w1)), self.w2)

    def full(self, h, replacement=None):
        n, L = h.shape[:2]
        q, k, v = (a.transpose(0, 2, 1, 3) for a in self.parts(h))
        q = self.rope(q, slice(L))
        k = self.rope(k, slice(L))
        score = (q @ k.swapaxes(-2, -1)) * (32**-0.5)
        score[:, :, np.triu_indices(L, 1)[0], np.triu_indices(L, 1)[1]] = -np.inf
        p = softmax(score)
        heads = p @ v
        if replacement is not None:
            require(replacement.shape == (n, 4, L), "replacement shape")
            heads[:, :, -1, :] = (replacement[:, :, None, :] @ v).squeeze(-2)
        out = affine(heads.transpose(0, 2, 1, 3).reshape(n, L, 128), self.out)
        mlp = self.mlp(h)
        z = mlp + out + h
        tr = dict(
            k=k,
            v=v,
            p=p[:, :, -1, :].copy(),
            heads=heads[:, :, -1, :].copy(),
            base=h[:, -1].copy(),
            mlp=mlp[:, -1].copy(),
            z=z[:, -1].copy(),
            past=z[:, :-1].copy(),
        )
        return z, tr

    def last(self, z, trace):
        """Recompute only the final queries, keys and values. Shared earlier states verified."""
        q, k, v = self.parts(z)
        t = trace["k"].shape[2] - 1
        q = self.rope(q, t)
        k = self.rope(k, t)
        sk = np.einsum("bhd,htd->bht", q, trace["k"][0, :, :-1])
        sl = (q * k).sum(-1, keepdims=True)
        p = softmax(np.concatenate((sk, sl), axis=-1) * (32**-0.5))
        read = np.einsum("bht,htd->bhd", p[:, :, :-1], trace["v"][0, :, :-1]) + p[:, :, -1:] * v
        return self.mlp(z) + affine(read.reshape(len(z), 128), self.out) + z

    def from_rows(self, trace, rows):
        """Take an actual 2 x 4 x length row instruction with the native values."""
        y = (rows[:, :, None, :] @ trace["v"]).squeeze(-2)
        return trace["mlp"] + affine(y.reshape(2, 128), self.out) + trace["base"]

    def difference(self, trace, head, i, j):
        return self.out[0][:, 32 * head : 32 * (head + 1)] @ (
            trace["v"][0, head, i] - trace["v"][0, head, j]
        )


class Net:
    def __init__(self, dt, model_dir):
        model_dir = verify_model(model_dir)
        require(dt in (np.float32, np.float64), "precision")
        self.dt = dt
        c = json.loads((model_dir / "config.json").read_text())
        expected = dict(
            hidden_size=128,
            intermediate_size=512,
            num_attention_heads=4,
            num_hidden_layers=6,
            rotary_pct=0.25,
            rotary_emb_base=10000,
            layer_norm_eps=1.0e-5,
            attention_bias=True,
            hidden_act="gelu",
            use_parallel_residual=True,
            rope_scaling=None,
            tie_word_embeddings=False,
            vocab_size=50304,
            eos_token_id=0,
            model_type="gpt_neox",
        )
        require(all(c[k] == v for k, v in expected.items()), "configuration")
        data = load_file(str(model_dir / "model.safetensors"))

        def read(name, shape):
            a = data.pop(name)
            require(a.dtype == np.float16 and a.shape == shape and np.isfinite(a).all(), name)
            return a.astype(dt)

        self.embed = read("gpt_neox.embed_in.weight", (50304, 128))
        self.unembed = read("embed_out.weight", (50304, 128))
        self.blocks = [Block(j, read, dt) for j in range(6)]
        self.gain = read("gpt_neox.final_layer_norm.weight", (128,))
        self.bias = read("gpt_neox.final_layer_norm.bias", (128,))
        require(not data, "unconsumed tensors")

    def full(self, ids, edit=None, at=3):
        ids = np.asarray(ids)
        require(
            ids.ndim == 2 and len(ids) == 2 and np.array_equal(ids[0, :-1], ids[1, :-1]), "prefix"
        )
        h = self.embed[ids]
        traces = []
        for j, block in enumerate(self.blocks):
            h, tr = block.full(h, edit if j == at else None)
            for x in (tr["k"][:, :, :-1], tr["v"][:, :, :-1], tr["past"]):
                require(np.array_equal(x[0], x[1]), "causal prefix leakage")
            traces.append(tr)
        require(h.dtype == self.dt and np.isfinite(h).all(), "states")
        return h[:, -1], traces

    def suffix(self, z, traces, cut=3):
        for j in range(cut + 1, 6):
            z = self.blocks[j].last(z, traces[j])
        require(z.dtype == self.dt and np.isfinite(z).all(), "late state")
        return z

    def readout(self, z, bd, denom):
        require(0 < len(z) <= 16 and z.shape[-1] == 128 and len(bd) == 2, "chunk size")
        x, s = center(z)
        last = x / s * self.gain + self.bias
        all_logits = last @ self.unembed.T
        fixed = (x / self.dt(denom) * self.gain + self.bias) @ self.unembed[list(bd)].T
        require(
            all_logits.dtype == fixed.dtype == self.dt
            and np.isfinite(all_logits).all()
            and np.isfinite(fixed).all(),
            "logits",
        )
        live = all_logits[:, list(bd)]
        top = all_logits.argmax(1)
        best = all_logits[np.arange(len(z)), top].copy()
        ranks = 1 + np.stack([(all_logits > v[:, None]).sum(-1) for v in live.T], axis=-1)
        # Normalize in double even in the numerical repeat. Raw scores use the requested path.
        logz = best.astype(np.float64) + np.log(
            np.exp((all_logits - best[:, None]).astype(np.float64)).sum(-1)
        )
        logs = live.astype(np.float64) - logz[:, None]
        all_logits[np.arange(len(z)), top] = -np.inf
        second = all_logits.argmax(1)
        gap = best - all_logits[np.arange(len(z)), second]
        g = np.stack([live[:, 0] - live[:, 1], fixed[:, 0] - fixed[:, 1]], axis=-1)
        require(np.isfinite(g).all() and np.isfinite(logs).all(), "probabilities or gaps")
        return dict(
            live=live,
            fix=fixed,
            g=g,
            lps=logs,
            prob=np.exp(logs),
            rank=ranks,
            logZ=logz,
            scale=s[:, 0],
            top=top,
            second=second,
            topgap=gap,
        )


def combined(model, pairs, trace, bd, denom, cut=3):
    """Map each label to two receivers. Full vocabulary is streamed in small chunks."""
    labels = list(pairs)
    ans = {}
    for j in range(0, len(labels), 8):
        ids = labels[j : j + 8]
        zz = np.stack([pairs[k] for k in ids]).reshape(-1, 128)
        z = model.suffix(zz, trace, cut)
        sc = model.readout(z, bd, denom)
        for r, k in enumerate(ids):
            ans[k] = {field: data[2 * r : 2 * r + 2].tolist() for field, data in sc.items()}
    return ans
