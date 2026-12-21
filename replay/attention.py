"""The paired two-head test. No model loading, fitting, RNG or accelerator calls."""

from collections import defaultdict
from itertools import combinations, permutations
from math import sqrt
from statistics import fmean, stdev

from .tables import by_case, collect, rows, unique

ROTATIONS = tuple(f"rot{i}" for i in range(7))
POLICIES = ("proposed", "fixed", "direct", "native", *ROTATIONS)
EPSILON = 0.0020294549255956973  # largest observed precision discrepancy
CUTOFF = 0.10
COLS = ("a_live", "c_live", "a_fixed", "c_fixed")
SAME = (1, 1, 1, 1)
OPPOSITE = (1, -1, 1, -1)


def prompts(design, group):
    """Reconstruct the two synthetic inputs as integer token IDs."""
    a, b, c, d = (int(group[key]) for key in "abcd")
    if int(design["binding"]):
        b, d = d, b
    first, second = [a, b], [c, d]
    if int(design["order"]):
        first, second = second, first
    gap = int(design["gap"])
    filler = [int(group[f"filler_{i}"]) for i in range(24)]
    past = [0] + first + filler[:gap] + second + filler[12 : 12 + gap]
    return past + [a], past + [c]


def specification(design, group):
    """Convert one case and its word group to the original numerical input schema."""
    fields = {k: int(design[k]) for k in ("group", "binding", "order", "gap")}
    if fields["group"] != int(group["group"]):
        raise ValueError("Case and token group do not agree")
    first = 1 - 2 * fields["binding"]
    inputs = prompts(design, group)
    terms = {k: int(group[k]) for k in "abcd"}
    return dict(
        index=int(design["case"]),
        **fields,
        **terms,
        input=[list(q) for q in inputs],
        bpos=inputs[0].index(terms["b"]),
        dpos=inputs[0].index(terms["d"]),
        sign=[first, -first],
    )


def contrast(plus, minus, pattern):
    return min(s * (p - m) / 2 for s, p, m in zip(pattern, plus, minus, strict=True))


def score(ref_pos, ref_neg, edit_pos, edit_neg, center):
    """T tests differences across signs. Q also requires the center to lie between."""
    t = min(contrast(ref_pos, ref_neg, SAME), contrast(edit_pos, edit_neg, OPPOSITE))
    q = min(
        contrast(ref_pos, center, SAME),
        contrast(center, ref_neg, SAME),
        contrast(edit_pos, center, OPPOSITE),
        contrast(center, edit_neg, OPPOSITE),
    )
    return t, q


def one_head(endpoints, h):
    """Generous control. A head may choose the most favorable pairs in hindsight."""
    points = [endpoints[f"one{h}{k}"] for k in range(4)]
    center = endpoints[f"one{h}c"]
    # Evaluate each physical pair once, then require distinct pairs for the two roles.
    strengths = [
        tuple(max(contrast(a, b, p), contrast(b, a, p)) for p in (SAME, OPPOSITE))
        for a, b in combinations(points, 2)
    ]
    t = max(min(x[0], y[1]) for x, y in permutations(strengths, 2))
    q = max(score(*order, center)[1] for order in permutations(points))
    return t, q


def scores(design, v):
    results = {}
    for name in (*POLICIES, "halfProp", "matchedproposed", "matchedfixed", "matcheddirect"):
        ref = "halfRef" if name == "halfProp" else "ref"
        results[name] = score(
            v[ref + "_pos"], v[ref + "_neg"], v[name + "_pos"], v[name + "_neg"], v["L0"]
        )
    singles = [one_head(v, h) for h in (1, 3) if int(design[f"valid{h}"])]
    # If neither head was eligible this prefix still contributes to the denominator.
    results["one"] = tuple(max((x[j] for x in singles), default=0.0) for j in range(2))
    return results


def calibration(v):
    """Closed form for a positive 2 × 2 fixed-scale response on the unit box."""
    a, c = [(x - y) / 2 for x, y in zip(v["Eaxis0_pos"][2:], v["Eaxis0_neg"][2:])]
    b, d = [(x - y) / 2 for x, y in zip(v["Eaxis1_pos"][2:], v["Eaxis1_neg"][2:])]
    if min(a, b, c, d) <= 0:
        raise ValueError("The positive-matrix shortcut is inapplicable")
    det = a * d - b * c
    norm = max(a + c, b + d)
    sign = (det > 0) - (det < 0)
    return sign * (b + d) / norm, -sign * (a + c) / norm, abs(det) / norm


def performance(design, answers):
    """Orient both questions with one sign, using the binding alone."""
    sign = "negative" if int(design["binding"]) else "positive"
    data = unique(answers, lambda r: (r["query"], r["change"]))
    totals = {}
    for key in ("clean", "center", sign):
        correct, top, logp = [], [], []
        for query in "AC":
            r = data[query, key]
            value, other = (float(r[x]) for x in ("bd" if r["target"] == "B" else "db"))
            correct.append(value > other)
            top.append(int(r["top"]))
            logp.append(value - float(r["log_z"]))
        totals["edited" if key == sign else key] = {
            "correct": sum(correct),
            "choices": correct,
            "top": sum(top),
            "both": all(correct),
            "logp": logp,
        }
    totals["both_improve"] = all(
        x > y for x, y in zip(totals["edited"]["logp"], totals["clean"]["logp"])
    )
    return totals


def cases():
    points, answers = by_case("endpoints"), by_case("answers")
    all_cases = []
    for design in rows("attention/cases"):
        i = int(design["case"])
        records = unique(points[i], lambda r: r["condition"])
        v = {n: tuple(float(r[k]) for k in COLS) for n, r in records.items()}
        fitted = calibration(v)
        saved = tuple(float(design[k]) for k in ("u1", "u3", "predicted"))
        if max(abs(x - y) for x, y in zip(fitted, saved)) > 1e-10:
            raise ValueError(f"Case {i} fails the pre-evaluation coefficient check")
        all_cases.append(
            dict(
                id=i,
                group=int(design["group"]),
                scores=scores(design, v),
                u=saved,
                behavior=performance(design, answers[i]),
            )
        )
    return all_cases


def counts(cases, threshold, component=0):
    return {
        method: sum(c["scores"][method][component] > threshold for c in cases)
        for method in cases[0]["scores"]
    }


def decision(cases, threshold):
    hits = counts(cases, threshold)
    n = len(cases)
    p = hits["proposed"] / n
    r = sum(hits[k] for k in ROTATIONS) / (n * len(ROTATIONS))
    margins = {
        "absolute": p - 0.20,
        "fixed": p - hits["fixed"] / n - 0.10,
        "rotations": p - r - 0.10,
        "one": p - hits["one"] / n - 0.05,
        "direct": p - hits["direct"] / n + 0.05,
        "native": p - hits["native"] / n + 0.05,
    }
    return dict(
        hits=hits,
        n=n,
        rate=p,
        rotation_rate=r,
        difference=p - r,
        rotations=sum(hits[k] for k in ROTATIONS),
        margins=margins,
        score=min(margins.values()),
    )


def best_cut(cases):
    """Exact event sweep for strict > comparisons. Tied scores move together."""
    changes = defaultdict(int)
    for item in cases:
        for name in ("proposed", *ROTATIONS):
            value = item["scores"][name][0]
            if value > 0:
                changes[value] += len(ROTATIONS) if name == "proposed" else -1
    # At a cutoff of zero every strictly positive score contributes.
    current = best = sum(changes.values())
    for x in sorted(changes):
        current -= changes[x]
        best = max(best, current)
    return best / (len(ROTATIONS) * len(cases))


def precision():
    fixtures = rows("attention/precision")
    records = rows("attention/repeats")
    return dict(
        entries=sum(int(x["entries"]) for x in fixtures),
        maximum={
            k: max(float(r[k]) for r in fixtures)
            for k in (
                "archive32",
                "archive64",
                "repeat32",
                "repeat64",
                "independent_attention",
                "independent_logit",
            )
        },
        repeat_max=max(float(r["maximum"]) for r in records),
    )


def summary(items):
    main, raised = (decision(items, x) for x in (CUTOFF, CUTOFF + EPSILON))
    grouped = collect(items, lambda item: item["group"])
    groups = [decision(v, CUTOFF) for _, v in sorted(grouped.items())]
    differences = [g["difference"] for g in groups]
    if len(groups) != 16 or any(g["n"] != 12 for g in groups):
        raise ValueError("Expected 16 word groups of size 12")
    half_width = 2.13144954556 * stdev(differences) / sqrt(16)  # t(.975, 15)
    rates = {}
    for arm in ("clean", "center", "edited"):
        states = [v["behavior"][arm] for v in items]
        rates[arm] = {k: sum(s[k] for s in states) for k in ("correct", "both", "top")}
        rates[arm]["mean_logp"] = fmean(p for s in states for p in s["logp"])
    transitions = {}
    for left, right in (("clean", "center"), ("center", "edited")):
        pairs = [
            (x, y)
            for r in items
            for x, y in zip(
                r["behavior"][left]["choices"], r["behavior"][right]["choices"], strict=True
            )
        ]
        transitions[f"{left}_to_{right}"] = {
            "lost": sum(x and not y for x, y in pairs),
            "gained": sum(y and not x for x, y in pairs),
        }
    covered = sum(g["hits"]["proposed"] >= 2 for g in groups)
    return dict(
        main=main,
        precision=precision(),
        transitions=transitions,
        raised=raised,
        groups=groups,
        coverage=covered,
        q05=counts(items, 0.05, 1),
        q10=counts(items, 0.10, 1),
        delete_scores=[
            decision([v for v in items if v["group"] != i], CUTOFF)["score"]
            for i in sorted(grouped)
        ],
        best_cut=best_cut(items),
        interval=[main["difference"] + k * half_width for k in (-1, 1)],
        rate_gate=covered >= 8 and min(main["score"], raised["score"]) >= -1e-14,
        both_improve=sum(v["behavior"]["both_improve"] for v in items),
        **rates,
    )
