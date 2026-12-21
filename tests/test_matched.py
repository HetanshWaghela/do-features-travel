"""Falsification checks, including the limits of the six-reading diagnostic."""

import unittest
from fractions import Fraction
from itertools import combinations, pairwise

from replay import matched
from replay.tables import by_case, unique


def scalar_example(t=0.5):
    return [(-1, 0), (1, 0), (-t, 0), (t, 0), (-t, 1), (t, 1)]


def envelope_by_vertices(contrasts, sign):
    """Slow independent check. Try both endpoints and every pair of line crossings."""
    lines = [(k * (p - sign * q), k * sign * q) for p, q in contrasts for k in (-1, 1)]
    points = [0, 1]
    for (a, b), (c, d) in combinations(lines, 2):
        if a != c:
            w = (d - b) / (a - c)
            if 0 < w < 1:
                points.append(w)
    return min(max(a * w + b for a, b in lines) for w in points)


class Algebra(unittest.TestCase):
    def test_bound_solver_against_crossing_enumeration(self):
        for contrasts in [
            [(1, 2)],
            [(3, 3), (3, -3)],
            [(0.125, -0.5), (0, 0.75), (-1, 0), (4, -0.01)],
            [(0, 0)],
        ]:
            for sign in (-1, 1):
                self.assertAlmostEqual(
                    matched._minimax_edge(contrasts, sign), envelope_by_vertices(contrasts, sign)
                )

    def test_affine_plus_one_arbitrary_correction_always_fits(self):
        f = [0, 1, -20, 4, 3, 0.5]
        y = [
            (1 + 2 * x + 4 * b + u, -5 + 3 * x - b - 7 * u)
            for (x, b), u in zip(scalar_example(), f, strict=True)
        ]
        self.assertAlmostEqual(matched.correction_distance(y, 0.5), 0)

    def test_both_extra_signs_can_be_necessary(self):
        y = [[0.0, 0.0] for _ in range(6)]
        y[2][0] = 1.0
        y[3][1] = 1.0
        for subset in ((), (2,), (3,)):
            self.assertAlmostEqual(matched.correction_distance(y, 0.5, subset), 0)
        self.assertGreater(matched.correction_distance(y, 0.5), 0.1)
        with self.assertRaises(ValueError):
            matched.prediction_errors(y, 0.5)

    def test_one_scalar_can_fail_both_explanations(self):
        q = [x + 2 * b for x, b in scalar_example()]
        y = [(z * z, z**3 - 0.5 * z) for z in q]
        self.assertGreater(matched.correction_distance(y, 0.5), 0.1)
        self.assertGreater(matched.shape_distance(y, 0.5), 0.1)
        # An identical response in both columns can violate the one-turn test alone.
        same = [(r, r) for _, r in y]
        self.assertAlmostEqual(matched.correction_distance(same, 0.5), 0)
        self.assertGreater(matched.shape_distance(same, 0.5), 0.1)
        # These two responses use one turn or fewer but require different corrections.
        smooth = [(z * z, z**3) for z in q]
        self.assertAlmostEqual(matched.shape_distance(smooth, 0.5), 0)
        self.assertGreater(matched.correction_distance(smooth, 0.5), 0)

    def test_degenerate_design_and_wrong_subsets(self):
        y = scalar_example()
        for t in (0, 1, -1, float("nan")):
            with self.assertRaises(ValueError):
                matched.correction_distance(y, t)
            with self.assertRaises(ValueError):
                list(matched.orders(t))
        for subset in ((1,), (2, 2), (2, 4)):
            with self.assertRaises(ValueError):
                matched.correction_distance(y, 0.5, subset)
        with self.assertRaises(ValueError):
            matched.correction_distance(y[:-1], 0.5)
        for t, expected in ((1 / 3, 6), (0.01, 8), (0.5, 8), (0.999999999, 8)):
            orders = list(matched.orders(t))
            self.assertEqual(len({tuple(order) for order in orders}), expected)
            self.assertEqual(len(orders), expected)

    def test_orders_match_exact_rational_interleavings(self):
        for t in (Fraction(1, 5), Fraction(1, 3), Fraction(5, 7)):
            fixed = (-1, 1, -t, t)
            cuts = sorted({a - b for a in fixed for b in (-t, t)})
            offsets = [-3, *[(x + y) / 2 for x, y in pairwise(cuts)], 3]
            expected = []
            for d in offsets:
                x = (*fixed, d - t, d + t)
                expected.append(sorted(range(6), key=x.__getitem__))
            self.assertEqual(list(matched.orders(t)), expected)
            self.assertEqual(list(matched.orders(float(t))), expected)


class MeasuredCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = matched.cases()
        cls.result = matched.summary(cls.cases)

    def test_rows_and_order(self):
        saved = by_case("swaps")
        for case in self.cases:
            rows = unique(saved[case["id"]], lambda r: (r["query"], r["condition"]))
            self.assertEqual(
                set(rows), {(q, condition) for q in "AC" for condition in matched.LABELS}
            )
            for scale in matched.SCALES:
                for h0, h1, k0, k1, l0, l1 in zip(*case["values"][scale], strict=True):
                    self.assertTrue(h0 < k0 < k1 < h1 and l0 < l1)

    def test_uniform_repair_is_monotone_and_affine_invariant(self):
        for c in self.cases:
            for scale in matched.SCALES:
                y = c["values"][scale]
                t = c["t"]
                d = c["by_scale"][scale]
                self.assertAlmostEqual(matched.correction_distance(y, t, ()), 0.0)
                self.assertGreaterEqual(d["six"] + 1e-12, max(d["plus"], d["minus"]))
                shifted = [
                    (r + 3 + 2 * x + b, s - 0.25 - 4 * x + 5 * b)
                    for (r, s), (x, b) in zip(y, scalar_example(t), strict=True)
                ]
                self.assertAlmostEqual(matched.correction_distance(shifted, t), d["six"])
                self.assertAlmostEqual(
                    matched.correction_distance([r[::-1] for r in y], t), d["six"]
                )

    def test_matched_step_reverses_mean(self):
        r = self.result["live"]
        self.assertAlmostEqual(r["raw"], 1.389124627)
        self.assertAlmostEqual(r["matched"], -0.170601133)
        self.assertEqual(r["negative_groups"], 16)
        self.assertEqual(self.result["fixed"]["negative_groups"], 14)
        self.assertAlmostEqual(r["split_missing"], 0.12210356)
        self.assertAlmostEqual(r["across_missing"], 0.22051008)
        self.assertEqual((r["large_split_errors"], r["favor_split"]), (159, 13))

    def test_joint_counts_and_near_tie(self):
        r = self.result
        self.assertEqual((r["shape"], r["six"], r["overlap"], r["six_groups"]), (16, 24, 8, 12))
        self.assertEqual((r["plus"], r["minus"], r["both_five"]), (14, 14, 9))
        self.assertEqual(r["sensitivity"], {"0.05": 56, "0.1": 24, "0.2": 5})
        self.assertEqual(r["six_only"], [44, 72, 82, 135, 150])
        self.assertEqual(r["changed"], [68, 170])
        self.assertEqual((r["flips_on_six"], r["flips_on_extra"]), (2, 0))
        self.assertAlmostEqual(self.cases[68]["values"]["live"][3][0], 0.949813, 6)
        self.assertAlmostEqual(self.cases[68]["values"]["live"][5][0], -0.402377, 6)
        self.assertAlmostEqual(self.cases[170]["values"]["live"][5][1], 0.004748, 6)
        self.assertAlmostEqual(self.cases[183]["joint"]["six"], 0.27180, 5)
