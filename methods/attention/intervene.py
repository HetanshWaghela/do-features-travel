"""All physical interventions are made by recomputing the complete attention output from rows."""

import numpy as np

from .forward import affine, center, combined
from .rules import (
    HEADS,
    R,
)
from .storage import require


def peak(a):
    return float(np.max(np.abs(a)))


def encode(values):
    return {k: v.tolist() for k, v in values.items()}


def points(records, tag):
    return np.asarray(records[tag]["g"], dtype=float)


def half(records, tag):
    return (points(records, tag + "+") - points(records, tag + "-")) / 2


def response(records, tag):
    return np.column_stack([half(records, tag + str(j))[:, 1] for j in (0, 1)])


def collect_errors(fp64, fp32, pairs):
    ed = {}
    for name in fp64:
        dif = np.abs(points(fp64, name) - points(fp32, name))
        ed[name] = dif.tolist()

    def worst(values):
        val, k, i, j = max(
            (float(t), key, i, j)
            for key, m in values.items()
            for i, row in enumerate(m)
            for j, t in enumerate(row)
        )
        return dict(value=val, name=k, recipient=i, scale=["live", "fixed"][j])

    hs = {
        a + " vs " + b: (
            np.abs((points(fp64, a) - points(fp64, b)) - (points(fp32, a) - points(fp32, b))) * 0.5
        ).tolist()
        for a, b in pairs
    }
    return dict(gaps=worst(ed), effects=worst(hs), max=max(worst(ed)["value"], worst(hs)["value"]))


class Case:
    def __init__(self, model, spec):
        self.net = model
        self.dt = model.dt
        self.spec = spec
        self.p = spec["index"]
        self.bd = (spec["b"], spec["d"])
        self.i, self.j = spec["bpos"], spec["dpos"]
        self.early = spec["order"]
        self.src = (self.early, 1 - self.early)
        self.verify = self.dt == np.float64
        self.errors = {}
        z, self.trace = model.full(spec["input"])
        self.tr = self.trace[3]
        self.orig = self.tr["p"]
        self.block = model.blocks[3]
        self.denom = float(center(z)[1].mean())
        self.data = {"stock": encode(model.readout(z, self.bd, self.denom))}
        self.count = {}
        self.m = self.orig[:, HEADS, :-1].sum(-1)
        # Avoid numerical division by zero. All real arms needing that mass abstain.
        self.okmass = bool(self.m.min() > 1.0e-12)
        self.past = self.orig[:, HEADS, :-1] / np.where(self.m > 0, self.m, 1)[:, :, None]
        self.past[self.m == 0] = 1.0 / self.past.shape[-1]
        self.slot = self.past[:, :, self.i] - self.past[:, :, self.j]
        self.d = np.abs(self.slot)
        self.x = self.m.min(0) * self.d.min(0)
        self.valdiff = np.array([self.block.difference(self.tr, h, self.i, self.j) for h in HEADS])
        self.W = self.x[:, None] * self.valdiff * 0.5
        self.zero = np.zeros(2)
        self.neutrals = np.array([self.both(src, self.zero) for src in self.src])
        self.readrows = model.unembed[list(self.bd)] * model.gain
        self.check("noop", peak(self.apply(self.orig) - self.tr["z"]))
        for tr in self.trace:
            self.check("row", peak(tr["p"].sum(-1) - 1))
            self.check("negative", max(0.0, -float(tr["p"].min())))
        self.check("suffix", peak(model.suffix(self.tr["z"], self.trace) - z))
        self.mirrors()

    def check(self, name, val):
        require(np.isfinite(val), "nonfinite " + name)
        self.errors[name] = max(self.errors.get(name, 0.0), float(val))
        if self.verify:
            bound = (
                1.0e-9
                if name == "row"
                else 0.0
                if name in ("negative", "unchanged", "earlier", "double")
                else (1.0e-8 if name in ("vector", "plane", "fourway") else 1.0e-6)
            )
            require(val <= bound, (self.p, name, val, bound))

    def apply(self, rows, cut=3):
        t = self.trace[cut]
        self.check("row", peak(rows.sum(-1) - 1))
        self.check("negative", max(0.0, -float(rows.min())))
        self.check("unchanged", peak(rows[:, :, -1] - t["p"][:, :, -1]))
        return self.net.blocks[cut].from_rows(t, rows)

    def mirrors(self):
        # Per-receiver stock and donor rows, both heads. Compare the distribution and value paths.
        for h in HEADS:
            for donor in (0, 1):
                rows = self.source(h, None, donor)
                v = self.tr["v"][:, h].copy()
                v[:, [self.i, self.j]] = v[:, [self.j, self.i]]
                out = self.tr["heads"].copy()
                out[:, h] = (rows[:, h, None, :] @ v).squeeze(-2)
                expected = (
                    self.tr["mlp"] + affine(out.reshape(2, 128), self.block.out) + self.tr["base"]
                )
                mirror = rows.copy()
                self.swap(mirror, h)
                self.check("mirror", peak(self.apply(mirror) - expected))
                self.swap(mirror, h)
                v[:, [self.i, self.j]] = v[:, [self.j, self.i]]
                self.check("double", max(peak(mirror - rows), peak(v - self.tr["v"][:, h])))

    def swap(self, rows, h):
        rows[:, h, [self.i, self.j]] = rows[:, h, [self.j, self.i]]

    def source(self, h, src=None, donor=0):
        rows = self.orig.copy()
        z = HEADS.index(h)
        for q in (0, 1):
            idx = src if src is not None else (q ^ donor)
            if idx != q:
                rows[q, h, :-1] = self.m[q, z] * self.past[idx, z]
        return rows

    def both(self, src, u, return_rows=False):
        require(peak(u) <= 1.0 + 1.0e-12, "coefficient outside box")
        rows = self.orig.copy()
        for z, h in enumerate(HEADS):
            rows[:, h, :-1] = self.m[:, z, None] * self.past[src, z]
            base = rows[:, h, self.i] + rows[:, h, self.j]
            move = self.dt(u[z]) * self.x[z]
            b = (base + move) * 0.5
            d = (base - move) * 0.5
            self.check("legal", float(max(0.0, np.max(abs(move) - self.m[:, z] * self.d[src, z]))))
            require(
                min(b.min(), d.min()) >= (-1.0e-15 if self.verify else -1.0e-6), "negative target"
            )
            rows[:, h, self.i] = np.maximum(b, 0)
            rows[:, h, self.j] = np.maximum(d, 0)
        if return_rows:
            return rows
        return self.apply(rows)

    def pair(self, stage, u):
        changes = {}
        for sign, t in [("+", 1), ("-", -1)]:
            v = t * np.asarray(u, dtype=self.dt)
            y = self.both(self.src[stage], v)
            delta = v @ self.W
            err = np.linalg.norm(y - self.neutrals[stage] - delta, axis=1).max() / max(
                1, np.linalg.norm(delta)
            )
            self.check("vector", err)
            changes[sign] = y
        return changes

    def put(self, pool, label, stage, u, plane=None):
        if plane is None:
            states = self.pair(stage, u)
        else:
            change = np.asarray(u, dtype=self.dt) @ plane
            states = {"+": self.neutrals[stage] + change, "-": self.neutrals[stage] - change}
        for sig, zz in states.items():
            require(label + sig not in pool, "duplicate slot")
            pool[label + sig] = zz

    def evaluate(self, category, states, cut=3):
        require(not set(states).intersection(self.data), "duplicate state")
        self.count[category] = 2 * len(states)
        self.data.update(combined(self.net, states, self.trace, self.bd, self.denom, cut))

    def singles(self, stage):
        # Exactly six new single-head states per pattern. The stock matches are reused.
        src = self.src[stage]
        e = ("E", "L")[stage]
        tmp = {}
        both = []
        for h in HEADS:
            rows = self.source(h, src)
            steered = self.apply(rows)
            self.check("noop", peak(steered[src] - self.tr["z"][src]))
            both.append(steered[1 - src])
            self.swap(rows, h)
            tmp[e + ".mirror" + str(h)] = self.apply(rows)
        # Both entries in this pair are the opposite recipient, one per head.
        # The cache before the query and both physical token IDs coincide.
        tmp[e + ".donors"] = np.vstack(both)
        self.evaluate("single_" + e, tmp)

    def ab(self, s, h):
        """Return two scores at each of the two unreflected/reflected single-head writes."""
        tag = ("E", "L")[s]
        q = self.src[s]
        a = points(self.data, "stock").copy()
        a[1 - q] = points(self.data, tag + ".donors")[HEADS.index(h)]
        b = points(self.data, tag + ".mirror" + str(h))
        return a, b

    def native_matrix(self):
        A = []
        for z, h in enumerate(HEADS):
            a, b = self.ab(0, h)
            denom = self.m[:, z].astype(float) * float(self.d[self.early, z])
            scale = np.divide(self.x[z], denom, out=np.zeros(2), where=denom > 0)
            A.append(0.5 * (a[:, 1] - b[:, 1]) * np.sign(self.slot[self.early, z]) * scale)
        return np.column_stack(A)

    def one(self, frozen=None):
        tmp = {}
        valid = {}
        for z, h in enumerate(HEADS):
            # A, mirrored A, C, mirrored C use fixed physical version indices on both questions.
            vs = np.repeat(self.past[:, z], 2, axis=0)
            vs[1::2, [self.i, self.j]] = vs[1::2, [self.j, self.i]]
            avg = vs.mean(0)
            m = self.m[:, z]
            good = bool(m.min() > 1.0e-12)
            valid[str(h)] = good
            ratios = np.divide(m.min(), m, out=np.zeros_like(m), where=m > 0)
            for label, v in zip(["0", "1", "2", "3", "c"], [*vs, avg], strict=True):
                rows = self.orig.copy()
                rows[:, h, :-1] = m[:, None] * (avg + ratios[:, None] * (v - avg))
                require(rows.min() >= (-1e-15 if self.verify else -1e-6), "single-head mix")
                rows = np.maximum(rows, 0)
                tmp["one" + str(h) + label] = self.apply(rows)
            base = tmp["one" + str(h) + "c"]
            for j in range(4):
                diff = tmp["one" + str(h) + str(j)] - base
                self.check(
                    "fourway", np.linalg.norm(diff[0] - diff[1]) / max(1.0, np.linalg.norm(diff[0]))
                )
        self.evaluate("one", tmp)
        # H1: in the higher-contrast pattern apply only the smaller of the two signed doses.
        high = int(self.d[1, 0] > self.d[0, 0]) if frozen is None else frozen["high"]
        low = 1 - high
        self.high = high
        tmp = {}
        for lab, fac in [("+", 1), ("-", -1)]:
            rows = self.source(1, high)
            base = rows[:, 1, self.i] + rows[:, 1, self.j]
            move = fac * self.m[:, 0] * self.d[low, 0]
            rows[:, 1, self.i] = np.maximum(0, 0.5 * (base + move))
            rows[:, 1, self.j] = np.maximum(0, 0.5 * (base - move))
            tmp["match" + lab] = self.apply(rows)
        highdiff = tmp["match+"] - tmp["match-"]
        expected = self.valdiff[0] * self.m[:, 0, None] * self.d[low, 0]
        self.check(
            "vector",
            float(
                (
                    np.linalg.norm(highdiff - expected, axis=1)
                    / np.maximum(1, np.linalg.norm(expected, axis=1))
                ).max()
            ),
        )
        self.evaluate("match", tmp)
        return valid

    def nulls(self):
        # A duplicate question, identical actual increments, checked on identical cached histories.
        pair = self.pair(1, R)
        tmp = {"dup" + lab: np.repeat(arr[0:1], 2, axis=0) for lab, arr in pair.items()}
        self.evaluate("duplicate", tmp)
        # Last parallel block. Keep each recipient's own background and self. Match perturbation.
        h = 1
        last = self.trace[5]
        m = last["p"][:, h, :-1].sum(-1)
        normed = last["p"][:, h, :-1] / np.where(m[:, None] > 0, m[:, None], 1.0)
        d = abs(normed[:, self.i] - normed[:, self.j])
        x = m.min() * d.min()
        tmp = {}
        for lab, t in [("+", 1), ("-", -1)]:
            rows = last["p"].copy()
            s = rows[:, h, self.i] + rows[:, h, self.j]
            rows[:, h, self.i] = np.maximum(0, (s + t * x) * 0.5)
            rows[:, h, self.j] = np.maximum(0, (s - t * x) * 0.5)
            tmp["last" + lab] = self.apply(rows, 5)
        expected = x * self.net.blocks[5].difference(last, h, self.i, self.j)
        actual = tmp["last+"] - tmp["last-"]
        self.check(
            "vector",
            float(
                np.linalg.norm(actual - expected, axis=1).max() / max(1.0, np.linalg.norm(expected))
            ),
        )
        self.evaluate("last", tmp, 5)
        for tag in ("last", "dup"):
            g = half(self.data, tag)
            self.check(tag + "_fixed", abs(g[0, 1] - g[1, 1]))
        return float(np.linalg.norm(expected))

    def compare_full(self, u, label):
        # Independent fresh attention recomputation including all earlier positions.
        rows = self.both(self.src[1], u, True)
        z, t2 = self.net.full(self.spec["input"], rows)
        for t, t0 in zip(t2, self.trace, strict=True):
            self.check("earlier", peak(t["past"] - t0["past"]))
        self.check(
            "vector",
            float(
                np.linalg.norm(t2[3]["z"] - self.neutrals[1] - u @ self.W, axis=1).max()
                / max(1.0, np.linalg.norm(u @ self.W))
            ),
        )
        r2 = self.net.readout(z, self.bd, self.denom)
        for key in ("live", "fix", "g"):
            self.check("uncached", peak(r2[key] - self.data[label][key]))
        self.check("uncached", peak(z - self.net.suffix(t2[3]["z"], self.trace)))
