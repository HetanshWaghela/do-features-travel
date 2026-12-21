"""Matched attention changes and two retrospective tests of simple explanations.

Each row contains the B-minus-D logit gaps for questions A and C.
The two columns are treated symmetrically. Live and fixed scales are fit separately.
"""

from fractions import Fraction
from itertools import combinations, pairwise
from statistics import fmean

from .tables import by_case, collect, rows, unique

LABELS = ("H_neg", "H_pos", "K_neg", "K_pos", "L_neg", "L_pos")
SCALES = ("live", "fixed")
TOLERANCE = 0.10


def _minimax_edge(contrasts, sign):
    """Minimize max |p w + q sign (1-w)| over 0 <= w <= 1.

    Each affine line yields a lower or upper bound on the feasible w. Match all
    lower bounds to all upper bounds, including the endpoints of the interval.
    This gives the smallest feasible error with no grid or optimizer.
    """
    falling, rising = [], []
    bound = 0.0
    for p, q in contrasts:
        slope, intercept = p - sign * q, sign * q
        if slope == 0:
            bound = max(bound, abs(intercept))
            continue
        if slope < 0:
            slope, intercept = -slope, -intercept
        # An absolute value is the maximum of a line and its reflection.
        rising.append((slope, intercept))
        falling.append((slope, -intercept))
        bound = max(bound, intercept, -intercept - slope)
    for a, left in falling:
        for b, right in rising:
            bound = max(bound, (b * left + a * right) / (a + b))
    return bound


def correction_distance(y, t, extra=(2, 3)):
    """Smallest maximum cell repair for an affine relay plus one shared correction.

    The original four rows are always used. Set extra to (), (2,) or (3,) to
    withhold one or both K signs. See docs/matched.md for a derivation.
    """
    if not 0 < t < 1 or len(y) != 6 or any(len(row) != 2 for row in y):
        raise ValueError("Need a 6 by 2 table and a strictly smaller nonzero dose")
    if len(set(extra)) != len(extra) or not set(extra) <= {2, 3}:
        raise ValueError("Only K rows can be optional")
    x = (-1, 1, -t, t, -t, t)
    pairs = []
    for i, j in [*combinations((0, 1, *extra), 2), (4, 5)]:
        if x[i] > x[j]:
            i, j = j, i
        pairs.append((x[j] - x[i], y[j][0] - y[i][0], y[j][1] - y[i][1]))
    contrasts = []
    for (a, r, s), (b, u, v) in combinations(pairs, 2):
        contrasts.append(((b * r - a * u) / (2 * (a + b)), (b * s - a * v) / (2 * (a + b))))
    return min(_minimax_edge(contrasts, sign) for sign in (1, -1))


def orders(t):
    """Enumerate the common orders induced by translating the two L points."""
    if not 0 < t < 1:
        raise ValueError("Degenerate dose ratio")
    # For 0 < t < 1 the positive crossings are 1+t, 1-t and 2t. Their
    # order changes only at 1-t == 2t. Use an integer representative from
    # each region so the two coincident events at 1/3 stay together.
    third = 1 / 3 if isinstance(t, float) else Fraction(1, 3)
    large = 4 if t < third else 2 if t > third else 3
    fixed = (-large, large, -1, 1)
    knots = sorted({a - b for a in fixed for b in (-1, 1)})
    # Double every position to keep the midpoints integral.
    offsets = [2 * knots[0] - 1, *(a + b for a, b in pairwise(knots)), 2 * knots[-1] + 1]
    for d in offsets:
        x = (-2 * large, 2 * large, -2, 2, d - 2, d + 2)
        yield sorted(range(6), key=x.__getitem__)


def _peak_cost(v):
    # A dip between two higher neighbors needs a repair of at least half its depth.
    return max(min(max(v[: j + 1]), max(v[j:])) - v[j] for j in range(len(v))) / 2


def shape_distance(y, t):
    """One shared projection, a separate single peak or valley for each query."""

    def cost(order, column):
        v = [y[i][column] for i in order]
        return min(_peak_cost(v), _peak_cost([-x for x in v]))

    return min(max(cost(order, j) for j in (0, 1)) for order in orders(t))


def prediction_errors(y, t):
    """Return errors on the two unmeasured entries for each two-read policy."""
    h, k, low = [[(y[i + 1][j] - y[i][j]) / 2 for j in (0, 1)] for i in (0, 2, 4)]
    mid = [(a + b) / 2 for a, b in zip(y[0], y[1])]
    r = [low[j] - t * h[j] for j in (0, 1)]
    source = int(abs(r[1]) > abs(r[0]))
    dest = 1 - source
    if r[source] == 0:
        raise ValueError("The original four rows do not identify a gain ratio")
    across = []
    for i, sign in [(2, -1), (3, 1)]:
        residual = [y[i][j] - (mid[j] + sign * t * h[j]) for j in (0, 1)]
        across.append(abs(residual[dest] - (r[dest] / r[source]) * residual[source]))
    # Reading K- at each query removes its unknown midpoint. Predict K+ by adding
    # twice the average of two candidate half-changes. Reversing signs has equal MAE.
    split = [abs(2 * k[j] - t * h[j] - low[j]) for j in (0, 1)]
    return across, split


def measure(y, t):
    half = [[(y[i + 1][j] - y[i][j]) / 2 for j in (0, 1)] for i in (0, 2, 4)]
    h, k, low = map(fmean, half)
    across, split = prediction_errors(y, t)
    return dict(
        raw=h - low,
        matched=k - low,
        shape=shape_distance(y, t),
        six=correction_distance(y, t),
        plus=correction_distance(y, t, (3,)),
        minus=correction_distance(y, t, (2,)),
        across=across,
        split=split,
        flips=sum(y[i][j] * y[i + 2][j] < 0 for i in (2, 3) for j in (0, 1)),
    )


def readout(records, scale):
    def gap(entry):
        return float(entry["b_" + scale]) - float(entry["d_" + scale])

    return [[gap(records[q, key]) for q in "AC"] for key in LABELS]


def cases():
    swaps = by_case("swaps")
    results = []
    for design in rows("attention/cases"):
        i = int(design["case"])
        v = unique(swaps[i], lambda r: (r["query"], r["condition"]))
        a, b = sorted(abs(float(design[k])) for k in ("slot_a", "slot_c"))
        t = a / b
        values = {scale: readout(v, scale) for scale in SCALES}
        by_scale = {name: measure(y, t) for name, y in values.items()}
        joint = {k: min(r[k] for r in by_scale.values()) for k in ("six", "plus", "minus", "shape")}
        results.append(
            dict(
                id=i,
                group=int(design["group"]),
                t=t,
                values=values,
                by_scale=by_scale,
                joint=joint,
                flips=by_scale["live"]["flips"],
            )
        )
    return results


def summary(items, tolerance=TOLERANCE):
    def hits(key):
        return {r["id"] for r in items if r["joint"][key] > tolerance}

    shape, six, plus, minus = map(hits, ("shape", "six", "plus", "minus"))
    extra = six - (plus | minus)
    selected = [x for x in items if x["id"] in six]
    result = dict(
        shape=len(shape),
        six=len(six),
        tolerance=tolerance,
        sensitivity={str(e): sum(x["joint"]["six"] > e for x in items) for e in (0.05, 0.1, 0.2)},
        plus=len(plus),
        minus=len(minus),
        both_five=len(plus & minus),
        overlap=len(shape & six),
        six_groups=len({x["group"] for x in selected}),
        six_only=sorted(extra),
        flips_on_six=sum(x["flips"] for x in selected),
        changed=[x["id"] for x in selected if x["flips"]],
        flips_on_extra=sum(x["flips"] for x in selected if x["id"] in extra),
    )
    groups = collect(items, lambda x: x["group"])
    for scale in SCALES:
        data = [x["by_scale"][scale] for x in items]

        def mean_loss(group, policy, reading=scale):
            return fmean(v for x in group for v in x["by_scale"][reading][policy])

        result[scale] = {
            "raw": fmean(x["raw"] for x in data),
            "matched": fmean(x["matched"] for x in data),
            "negative_groups": sum(
                fmean(x["by_scale"][scale]["matched"] for x in g) < 0 for g in groups.values()
            ),
            "across_missing": mean_loss(items, "across"),
            "split_missing": mean_loss(items, "split"),
            "large_split_errors": sum(v > tolerance for x in data for v in x["split"]),
            "favor_split": sum(
                mean_loss(g, "split") < mean_loss(g, "across") for g in groups.values()
            ),
        }
    return result
