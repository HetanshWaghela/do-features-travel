"""Independent decimal forward calculation of the last attention row of each layer."""

import decimal
import json
import math
import struct
from decimal import Decimal as D
from functools import lru_cache

from .storage import require, verify_model

ZERO, ONE, TWO, HALF = D(0), D(1), D(2), D("0.5")
PI = D("3.141592653589793238462643383279502884197169399375105820974944592307816406286208998628")
with decimal.localcontext() as ctx:
    ctx.prec = 60
    ROOT_2PI = (TWO * PI).sqrt()
    ROOT_32 = D(32).sqrt()


@lru_cache(maxsize=65536)
def exact(x):
    return D.from_float(x)


class Params:
    def __init__(self, model_dir):
        self.data = (verify_model(model_dir) / "model.safetensors").read_bytes()
        n = struct.unpack_from("<Q", self.data)[0]
        self.offset = n + 8
        self.where = json.loads(self.data[8 : self.offset])

    def read(self, key, part=None):
        meta = self.where[key]
        lo, hi = meta["data_offsets"]
        size = math.prod(meta["shape"])
        require(
            hi - lo == size * 2
            and meta["dtype"] == "F16"
            and 0 <= lo <= hi <= len(self.data) - self.offset,
            key,
        )
        stride = meta["shape"][-1]
        if part is not None:
            require(0 <= part < meta["shape"][0] and len(meta["shape"]) == 2, "index")
            lo += part * stride * 2
            size = stride
        fs = struct.unpack_from("<%de" % size, self.data, self.offset + lo)
        if len(meta["shape"]) == 1 or part is not None:
            return tuple(map(exact, fs))
        return [tuple(map(exact, fs[i : i + stride])) for i in range(0, size, stride)]

    def pair(self, key):
        return self.read(key + ".weight"), self.read(key + ".bias")


def dot(x, y):
    return sum((a * b for a, b in zip(x, y, strict=True)), ZERO)


def linear(x, params):
    w, b = params
    return [v + dot(row, x) for row, v in zip(w, b, strict=True)]


def norm(x, params):
    gain, bias = params
    m = sum(x, ZERO) / len(x)
    var = sum(((a - m) * (a - m) for a in x), ZERO) / len(x)
    s = (var + D("0.00001")).sqrt()
    return [(a - m) * g / s + b for a, g, b in zip(x, gain, bias, strict=True)]


@lru_cache(maxsize=None)
def trig(pos, k):
    # cos and sin of exact t/10^k. Explicit Taylor summation after period reduction.
    a = D(pos) / (D(10) ** k)
    z = a - (a / (TWO * PI)).to_integral_value() * (TWO * PI)
    j = 0
    u = v = ONE
    s = c = ZERO
    while True:
        c += u
        s += v * z
        j += 2
        u *= -z * z / (j * (j - 1))
        v *= -z * z / (j * (j + 1))
        if max(abs(u), abs(v)) < D("1e-67"):
            break
        require(j < 300, "trig")
    return c, s


def rotate(x, pos):
    z = x[:]
    for i in range(4):
        cos, sin = trig(pos, i)
        z[i] = x[i] * cos - x[i + 4] * sin
        z[i + 4] = x[i] * sin + x[i + 4] * cos
    return z


def gelu(x):
    # Integrate the Gaussian density using an all-positive series in x^2.
    if abs(x) > 18:
        return max(x, ZERO)
    t = w = ONE
    x2 = x * x
    j = 1
    while True:
        j += 2
        t *= x2 / j
        w += t
        if t < D("1e-65") * w:
            break
        require(j < 1800, "normal cdf")
    return x * (HALF + x * (-HALF * x2).exp() * w / ROOT_2PI)


def attend(h, qkv):
    n = len(h)
    allq = [linear(x, qkv) for x in h]
    accum = [[] for _ in range(n)]
    final = []
    for j in range(4):
        start = 96 * j
        qs = [rotate(v[start : start + 32], i) for i, v in enumerate(allq)]
        ks = [rotate(v[start + 32 : start + 64], i) for i, v in enumerate(allq)]
        vs = [v[start + 64 : start + 96] for v in allq]
        for i in range(n):
            a = [dot(qs[i], k) / ROOT_32 for k in ks[: i + 1]]
            peak = max(a)
            ex = [(x - peak).exp() if x - peak > D(-220) else ZERO for x in a]
            den = sum(ex, ZERO)
            p = [x / den for x in ex]
            for f in range(32):
                accum[i].append(sum((p[k] * vs[k][f] for k in range(i + 1)), ZERO))
            if i == n - 1:
                final.append((a, p))
    return accum, final


def block(x, prefix, tensors):
    def get(name):
        return tensors.pair(prefix + name)

    n = get("input_layernorm")
    reads, last = attend([norm(t, n) for t in x], get("attention.query_key_value"))
    out = get("attention.dense")
    mlpn = get("post_attention_layernorm")
    up = get("mlp.dense_h_to_4h")
    down = get("mlp.dense_4h_to_h")
    new = []
    for t, r in zip(x, reads, strict=True):
        att = linear(r, out)
        ff = linear([gelu(v) for v in linear(norm(t, mlpn), up)], down)
        new.append([a + b + c for a, b, c in zip(t, ff, att, strict=True)])
    return new, last


def rows(model_dir, ids):
    """Return six layers of candidate-position attention across all four heads."""
    if len(ids) not in (6, 14, 30):
        raise ValueError("Unexpected sequence length")
    with decimal.localcontext() as ctx:
        ctx.prec = 60
        trig.cache_clear()
        tensors = Params(model_dir)
        h = [tensors.read("gpt_neox.embed_in.weight", i) for i in ids]
        result = []
        for j in range(6):
            h, last = block(h, f"gpt_neox.layers.{j}.", tensors)
            result.append(last)
        return result
