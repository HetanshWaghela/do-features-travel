"""Reconstruct the scalar benchmark, calibration comparison and CCA summary."""

from statistics import fmean, median

from .tables import collect, rows, unique

CONTROLS = ("random_feature", "wrong_feature", "random_direction", "wrong_layer")


def bh_indices(values, level=0.05):
    """Indices passing the Benjamini-Hochberg step-up rule within ONE family."""
    if not 0 < level < 1 or any(not 0 <= x <= 1 for x in values):
        raise ValueError("Invalid level or p value")
    order = sorted(range(len(values)), key=values.__getitem__)
    last = max(
        (i for i, j in enumerate(order, 1) if values[j] <= i * level / len(values)), default=0
    )
    return set(order[:last])


def summarize_run(entries):
    p = [[float(r["p_" + c]) for r in entries] for c in CONTROLS]
    lists = [bh_indices(x) for x in p]
    # Stored zeros motivate this sensitivity. It is not a corrected original test.
    shifted = [bh_indices([(1000 * x + 1) / 1001 for x in family]) for family in p]
    fields = ("matched", *CONTROLS, "kl_matched")
    return {
        "n": len(entries),
        **{k: fmean(float(r[k]) for r in entries) for k in fields},
        "wins_vs_random_feature": sum(
            float(r["matched"]) > float(r["random_feature"]) for r in entries
        ),
        "bh_counts": dict(zip(CONTROLS, map(len, lists))),
        "zeros": [x.count(0) for x in p],
        "intersection": len(set.intersection(*lists)),
        "intersection_add_one": len(set.intersection(*shifted)),
    }


def factor_comparisons():
    paired = collect(rows("features/spectra"), lambda r: int(r["factor"]))
    result = []
    for factor, group in paired.items():
        samples = unique(group, lambda r: r["comparison"])
        a, b = (float(samples[k]["rho_1"]) for k in ("matched", "random_dir"))
        result.append(dict(factor=factor, matched=a, control=b, gap=a - b))
    return result


def screening():
    histogram = collect(rows("features/frequency"), lambda r: r["run"])
    return {
        r["run"]: {
            "candidates": int(r["n_features_a"]),
            "above": int(r["n_significant"]),
            "stable": int(r["n_stable"]),
            "level1": int(r["n_level1"]),
            "level2": int(r["n_level2"]),
            "combination_r2": float(r["mean_r2_test"]),
            "bins": [
                {
                    "lower": float(b["low"]),
                    "upper": float(b["high"]),
                    "n": int(b["total"]),
                    "at_least_level2": sum(int(b["level" + str(i)]) for i in (2, 3, 4)),
                }
                for b in histogram.get(r["run"], [])
            ],
        }
        for r in rows("features/screening")
    }


TIE = 1e-10


def retrieval_rows():
    """Annotate each CKA row by rank, ties and all highest-scoring candidates."""
    comparisons = {}
    for name, records in collect(rows("features/retrieval"), lambda r: r["condition"]).items():
        matrix = collect(records, lambda r: int(r["anchor"]))
        comparisons[name] = {}
        for anchor, entries in matrix.items():
            candidates = unique(entries, lambda r: int(r["candidate"]))
            if candidates.keys() != matrix.keys():
                raise ValueError(f"Missing candidate in {name}")
            scores = {i: float(r["cka"]) for i, r in candidates.items()}
            if not all(0 <= v <= 1 for v in scores.values()):
                raise ValueError(f"Invalid CKA in {name}")
            best = max(scores.values())
            target = scores[anchor]
            comparisons[name][anchor] = dict(
                scores=scores,
                rank=1 + sum(v - target >= TIE for v in scores.values()),
                tied=sum(abs(v - target) < TIE for v in scores.values()),
                winners=sorted(i for i, v in scores.items() if best - v < TIE),
            )
    return comparisons


def retrieval():
    """Top-one CKA with and without credit for tied winners."""
    comparisons = {}
    for name, matrix in retrieval_rows().items():
        ranks = [row["rank"] for row in matrix.values()]
        wins = [row for row in matrix.values() if row["rank"] == 1]
        comparisons[name] = dict(
            n=len(ranks),
            top=len(wins),
            unique=sum(row["tied"] == 1 for row in wins),
            fractional=sum(1 / row["tied"] for row in wins),
            median_rank=median(ranks),
        )
    return comparisons


def pair_records():
    """Join the CCA control and every available CKA row by factor-pair record."""
    matrix = retrieval_rows()
    factors = unique(factor_comparisons(), lambda r: r["factor"])
    if matrix["crossmodel"].keys() != factors.keys():
        raise ValueError("Misaligned CCA and CKA records")
    return {
        i: dict(
            factor=i,
            cca=record,
            comparisons={name: group.get(i) for name, group in matrix.items()},
        )
        for i, record in sorted(factors.items())
    }


def summary():
    runs = collect(rows("features/anchors"), lambda r: r["run"])
    shared, separate = (unique(runs[k], lambda r: r["anchor"]) for k in ("shared", "separate"))
    ids = sorted(shared.keys() & separate.keys())
    strengths = rows("features/strengths")
    spectra = collect(rows("features/spectra"), lambda r: r["comparison"])
    return {
        "screening": screening(),
        "retrieval": retrieval(),
        "cca_wins": sum(v["gap"] > 0 for v in factor_comparisons()),
        "runs": {k: summarize_run(v) for k, v in runs.items()},
        "paired": {
            "before": summarize_run([shared[i] for i in ids]),
            "after": summarize_run([separate[i] for i in ids]),
        },
        "strength_ratio": median(
            float(x["strength_a"]) / float(x["strength_b"])
            for x in strengths
            if float(x["strength_b"])
        ),
        "cca": {k: fmean(float(x["rho_1"]) for x in v) for k, v in spectra.items()},
    }
