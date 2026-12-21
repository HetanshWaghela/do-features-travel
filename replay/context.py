"""Crossed designs. Rows select interventions, columns select evaluation contexts."""

from itertools import combinations
from math import exp, fsum
from statistics import correlation, fmean

from .tables import collect, rows, unique


def matrix(entries, field="agreement"):
    cells = unique(entries, lambda r: (int(r["row"]), int(r["column"])))
    n = len({i for i, _ in cells})
    if n < 2 or cells.keys() != {(i, j) for i in range(n) for j in range(n)}:
        raise ValueError("Expected one complete square with at least two classes")
    return [[float(cells[i, j][field]) for j in range(n)] for i in range(n)]


def score(values):
    """Keep the diagonal, mismatches and strongest constant row on the same scale."""
    n = len(values)
    if n < 2 or any(len(row) != n for row in values):
        raise ValueError("Expected a square with at least two classes")
    home = fmean(row[i] for i, row in enumerate(values))
    away = fmean(v for i, row in enumerate(values) for j, v in enumerate(row) if i != j)
    row_means = list(map(fmean, values))
    fixed = max(row_means)
    minors = [
        values[i][i] * values[j][j] - values[i][j] * values[j][i]
        for i, j in combinations(range(n), 2)
    ]
    return dict(
        n=n,
        home=home,
        away=away,
        contrast=home - away,
        uniform=fmean(row_means),
        oracle=fmean(max(column) for column in zip(*values, strict=True)),
        fixed=fixed,
        fixed_row=row_means.index(fixed),
        advantage=home - fixed,
        minor=fmean(minors),
    )


def aggregate(scores):
    """Weight each token/source block by its number of classes minus one."""
    weights = [s["n"] - 1 for s in scores]
    w = sum(weights)
    if not w:
        raise ValueError("No usable blocks")
    means = {
        k: fsum(s[k] * a for s, a in zip(scores, weights)) / w
        for k in ("home", "away", "contrast", "uniform", "fixed", "oracle", "advantage", "minor")
    }
    return dict(
        blocks=len(scores),
        classes=sum(s["n"] for s in scores),
        weight=w,
        positive=sum(s["contrast"] > 0 for s in scores),
        wins=sum(s["advantage"] > 0 for s in scores),
        **means,
    )


def blocks(partition="mfa", field="agreement"):
    records = [r for r in rows("context/blocks") if r["partition"] == partition]
    sets = collect(records, lambda r: (r["token"], r["source"]))
    output = []
    for (token, source), entries in sets.items():
        values = matrix(entries, field)
        output.append({"token": token, "source": source, "values": values, **score(values)})
    return output


def restrict(values, keep):
    """Take the same subset of rows and columns. Preserve the original pairing."""
    return score([[values[i][j] for j in keep] for i in keep])


def same_source(sets):
    blocks_by_source = []
    for _, entries in sets:
        m = matrix(entries)
        labels = [
            r["row_source"]
            for r in sorted(entries, key=lambda x: int(x["row"]))
            if r["row"] == r["column"]
        ]
        for source in sorted(set(labels)):
            keep = [i for i, label in enumerate(labels) if label == source]
            if len(keep) > 1:
                blocks_by_source.append(restrict(m, keep))
    return aggregate(blocks_by_source)


def selection(original):
    """How much do partitions overlap, and which classes appeared in earlier runs?"""
    sets = collect(rows("context/membership"), lambda r: r["partition"])
    ids = {p: {r["cut"] for r in v} for p, v in sets.items()}
    classes = [r for r in rows("context/classes") if r["partition"] == "mfa"]
    by_block = collect(classes, lambda r: (r["token"], r["source"]))
    fresh = []
    for b in original:
        candidates = by_block[b["token"], b["source"]]
        keep = [int(r["class"]) for r in candidates if not int(r["used_before"])]
        if len(keep) > 1:
            fresh.append(restrict(b["values"], keep))
    return dict(
        cuts={p: len(v) for p, v in ids.items()},
        all_cuts=len(set.union(*ids.values())),
        snippets=len({r["snippet"] for v in sets.values() for r in v}),
        shared_cuts=len(ids["mfa"] & ids["km"]),
        from_h=sum(int(r["in_h"]) for r in classes),
        reused=sum(int(r["used_before"]) for r in classes),
        fresh=aggregate(fresh),
        outside_court=aggregate([b for b in original if b["source"] != "legal"]),
        kl_ratio=exp(aggregate(blocks(field="log_kl"))["contrast"]),
    )


def ranks(values):
    """One-based midranks, including ties in the rounded tables."""
    groups = collect(enumerate(values), lambda pair: pair[1])
    result = [0.0] * len(values)
    lo = 1
    for v in sorted(groups):
        count = len(groups[v])
        for i, _ in groups[v]:
            result[i] = lo + (count - 1) / 2
        lo += count
    return result


def diagnostics():
    validity = [r for r in rows("context/validity") if r["family"] == "random_audit"]
    checks = collect(validity, lambda r: r["placement"])
    widths = collect(rows("context/widths"), lambda r: r["placement"])
    return dict(
        failed_cells={k: sum(float(r["p"]) <= 0.05 for r in group) for k, group in checks.items()},
        sae_gaps={
            r["run"] + "_" + r["placement"]: {
                k: float(r[k]) for k in ("gap", "gap_fixed", "gap_prompt_specific")
            }
            for r in rows("context/profiles")
            if r["group"] == "sae_pairs" and r["gap"]
        },
        kl={
            r["basis"] + "_" + r["scale"]: [float(r["kl_own"]), float(r["kl_foreign"])]
            for r in rows("context/token_strength")
        },
        width_agreement_by_cosine={
            k: correlation(
                ranks([float(r["decoder_cosine"]) for r in group]),
                ranks([float(r["agreement"]) for r in group]),
            )
            for k, group in widths.items()
        },
    )


def summary():
    early = collect(rows("context/crossover"), lambda r: (r["measure"], r["token"]))
    first = collect(early.items(), lambda item: item[0][0])
    original = blocks()
    base = rows("context/bases")
    swaps = [r for r in rows("context/token_swap") if r["basis"] == "mfa" and r["scale"] == "3"]
    return {
        "diagnostics": diagnostics(),
        "basis_gap": fmean(float(x["mfa"]) - float(x["pca"]) for x in base),
        "token_gap": fmean(float(x["own"]) - float(x["foreign"]) for x in swaps),
        "crossover": {
            name: aggregate([score(matrix(v)) for _, v in group]) for name, group in first.items()
        },
        "partitions": {p: aggregate(blocks(p)) for p in ("mfa", "km", "prev")},
        "sensitivity": {
            k: aggregate(blocks(field=k))["contrast"]
            for k in ("triple_dose", "matched_kl", "unsteered")
        },
        "blocks": original,
        "same_source_h": same_source(first["PS_mfa_sd1"]),
        "selection": selection(original),
    }
