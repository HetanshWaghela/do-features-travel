"""How much probability had to move before the signed two-head intervention?"""

from math import fsum, sqrt
from statistics import fmean, median

from .tables import by_case, rows, unique

HEADS = (1, 3)


def tv(p, q):
    return fsum(abs(x - y) for x, y in zip(p, q, strict=True)) / 2


def shared_minimum(p, q, a, b, lower):
    """Minimum raw movement for a shared conditional distribution with floors.

    p,q are normalized. a,b are the two unchanged masses on the past.
    Return the sum of the movements, with no constraint tying the answer slots.
    """
    if fsum(lower) > 1 + 1e-12 or any(x < 0 for x in lower):
        raise ValueError("Invalid probability floors")
    if a < b:
        p, q, a, b = q, p, b, a
    deficit = fsum(max(0, z - x) for z, x in zip(lower, p, strict=True))
    above = fsum(max(0, z - max(x, y)) for z, x, y in zip(lower, p, q, strict=True))
    below = max(0, fsum(max(z, min(x, y)) for z, x, y in zip(lower, p, q, strict=True)) - 1)
    return b * tv(p, q) + (a - b) * deficit + b * (above + below)


def dimension(design, head, entries):
    """One head on two queries. A and C name the questions, B and D the slots."""
    length = 6 + 2 * int(design["gap"])
    first, second = 2, 4 + int(design["gap"])
    i, j = (first, second) if design["order"] == design["binding"] else (second, first)
    pair = []
    for query in "AC":
        row = entries[query, head]
        values = [float(row[f"p{k}"]) for k in range(length)]
        if (
            any(row[f"p{k}"] for k in range(length, 30))
            or min(values) < 0
            or abs(fsum(values) - 1) > 1e-12
        ):
            raise ValueError("Invalid attention row")
        pair.append(values[:-1])  # keep the self weight fixed throughout
    masses = [fsum(row) for row in pair]
    past = [[x / z for x in v] for v, z in zip(pair, masses, strict=True)]
    gap = [p[i] - p[j] for p in past]
    e = min(masses) * min(map(abs, gap)) / 2
    if e <= 0:
        raise ValueError("No positive step")
    coefficient = abs(float(design[f"u{head}"]))
    slack = [min(v[i], v[j]) for v in pair]
    lower = [0.0] * (length - 1)
    lower[i] = lower[j] = e / min(masses)
    costs = {}
    for name, k in (("E", int(design["order"])), ("L", 1 - int(design["order"]))):
        edited = past[k].copy()
        edited[i] = edited[j] = (edited[i] + edited[j]) / 2
        costs["actual_" + name] = fmean(
            m * tv(raw, edited) for raw, m in zip(past, masses, strict=True)
        )
    # L is the conditional pattern from the later key. Apply the binding sign
    # to both recipients, as in the check against the original answer.
    later = past[1 - int(design["order"])]
    direction = 1 - 2 * int(design["binding"])
    move = direction * float(design[f"u{head}"]) * e
    allocation = {}
    for q, raw, m in zip("AC", pair, masses, strict=True):
        center = m * (later[i] + later[j]) / 2
        if center - abs(move) < -1e-15:
            raise ValueError("The selected endpoint requires a negative weight")
        allocation[q] = {
            "clean": [raw[i], raw[j]],
            "center": [center, center],
            "edited": [max(0.0, center + move), max(0.0, center - move)],
        }
    return dict(
        allocation=allocation,
        gap=gap,
        target_concentrated=all(
            x * y > 0 for x, y in zip(gap, (1, -1) if not int(design["binding"]) else (-1, 1))
        ),
        raw_cap=min(slack) / e,
        min_cost_reference=fmean(max(0, e - s) for s in slack),
        min_cost_chosen=fmean(max(0, e * coefficient - s) for s in slack),
        common=shared_minimum(*past, *masses, lower) / 2,
        **costs,
    )


def allocations():
    """Raw B and D position weights before, at and after the L center."""
    weights = by_case("weights")
    results = {}
    for design in rows("attention/cases"):
        index = int(design["case"])
        by_head = unique(weights[index], lambda r: (r["query"], int(r["head"])))
        traces = {str(h): dimension(design, h, by_head)["allocation"] for h in HEADS}
        results[index] = {q: {k: values[q] for k, values in traces.items()} for q in "AC"}
    return results


def measure(design, geometry, weights):
    source = unique(weights, lambda r: (r["query"], int(r["head"])))
    dims = [dimension(design, h, source) for h in HEADS]
    a, b = (d["raw_cap"] for d in dims)
    u, v = (float(design[f"u{h}"]) for h in HEADS)
    for col, x in zip(("slot_a", "slot_c"), dims[0]["gap"], strict=True):
        if abs(float(design[col]) - x) > 1e-12:
            raise ValueError(f"Inconsistent slot measure {col}")

    def length(x, y):
        g, cross, h = (float(geometry[col]) for col in ("gram11", "gram13", "gram33"))
        return sqrt(x * x * g + 2 * x * y * cross + y * y * h)

    cap = max(length(min(a, 1), k * min(b, 1)) for k in (1, -1))
    result = dict(
        raw_cap1=a,
        raw_cap3=b,
        retain_reference=min(1, a, b),
        retain_chosen=min([1.0] + [c / abs(z) for c, z in [(a, u), (b, v)] if z]),
        radius_fraction=cap / length(u, v),
        aligned=all(d["target_concentrated"] for d in dims),
    )
    for key in ("min_cost_reference", "min_cost_chosen", "common", "actual_E", "actual_L"):
        result[key] = fmean(d[key] for d in dims)
    for key, value in result.items():
        if key in geometry and abs(value - float(geometry[key])) > 1e-11:
            raise ValueError(f"Case {design['case']} disagrees with stored geometry in {key}")
    return result


def cases():
    weights = by_case("weights")
    geometry = unique(rows("attention/geometry"), lambda r: int(r["case"]))
    return [
        measure(r, geometry[int(r["case"])], weights[int(r["case"])])
        for r in rows("attention/cases")
    ]


def summary(items):
    def stats(k):
        v = [x[k] for x in items]
        return dict(mean=fmean(v), median=median(v), maximum=max(v))

    fields = (
        "min_cost_chosen",
        "min_cost_reference",
        "common",
        "actual_E",
        "actual_L",
        "retain_chosen",
        "radius_fraction",
    )
    return dict(
        aligned=sum(r["aligned"] for r in items),
        at_least_one_percent=sum(r["retain_chosen"] >= 0.01 for r in items),
        **{k: stats(k) for k in fields},
    )
