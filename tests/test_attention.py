"""Checks on listed inputs, calibrated directions, success rules and probability budgets."""

import unittest
from itertools import product

from replay import attention, support
from replay.tables import by_case, rows, unique


class Attention(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = attention.cases()
        cls.results = attention.summary(cls.cases)

    def test_exact_crossing_and_disjoint_groups(self):
        groups = rows("attention/groups")
        words = [int(v) for r in groups for k, v in r.items() if k != "group"]
        self.assertEqual(len(words), 448)
        self.assertEqual(len(set(words)), 448)
        inputs = set()
        expected = set(product((0, 1), (0, 1), (0, 4, 12)))
        for group, items in enumerate([self.cases[i : i + 12] for i in range(0, 192, 12)]):
            designs = rows("attention/cases")[12 * group : 12 * (group + 1)]
            self.assertEqual(
                {tuple(int(d[k]) for k in ("binding", "order", "gap")) for d in designs}, expected
            )
            for case, d in zip(items, designs, strict=True):
                spec = attention.specification(d, groups[group])
                self.assertEqual(case["id"], spec["index"])
                self.assertEqual(case["group"], group)
                a, c = spec["input"]
                self.assertEqual(a[:-1], c[:-1])
                self.assertEqual(len(a), 6 + 2 * spec["gap"])
                self.assertEqual((a[0], a[-1], c[-1]), (0, spec["a"], spec["c"]))
                self.assertEqual(a[1], spec["c" if spec["order"] else "a"])
                for answer in ("b", "d"):
                    position = spec[answer + "pos"]
                    self.assertEqual(a[position], spec[answer])
                    prev = "a" if (answer == "b") != bool(spec["binding"]) else "c"
                    self.assertEqual(a[position - 1], spec[prev])
                inputs.add(tuple(a[:-1]))
        self.assertEqual(len(inputs), 192)

    def test_endpoint_completeness_and_identity(self):
        ep = by_case("endpoints")
        answers = by_case("answers")
        self.assertEqual(set(ep), set(range(192)))
        for i in ep:
            p = unique(ep[i], lambda r: r["condition"])
            q = unique(answers[i], lambda r: (r["query"], r["change"]))
            self.assertEqual((len(p), len(q)), (53, 8))
            for question in "AC":
                for step, label in (
                    ("center", "L0"),
                    ("positive", "proposed_pos"),
                    ("negative", "proposed_neg"),
                ):
                    r = q[question, step]
                    self.assertEqual(
                        float(r["b"]) - float(r["d"]), float(p[label][question.lower() + "_live"])
                    )
                    self.assertEqual(int(r["rank"]) == 1, bool(int(r["top"])))

    def test_positive_calibration_solution(self):
        g = {"Eaxis0_pos": (0, 0, 2, 1), "Eaxis1_pos": (0, 0, 1, 2)}
        for j in (0, 1):
            g[f"Eaxis{j}_neg"] = tuple(-x for x in g[f"Eaxis{j}_pos"])
        self.assertEqual(attention.calibration(g), (1, -1, 1))
        g["Eaxis0_pos"] = g["Eaxis0_neg"]
        with self.assertRaises(ValueError):
            attention.calibration(g)
        for item in self.cases:
            a, b, margin = item["u"]
            self.assertEqual(max(abs(a), abs(b)), 1.0)
            self.assertGreater(margin, 0)

    def test_signs_and_center(self):
        r = (1, 1, 1, 1)
        u = (1, -1, 1, -1)
        z = (0, 0, 0, 0)

        def neg(v):
            return tuple(-x for x in v)

        self.assertEqual(attention.score(r, neg(r), u, neg(u), z), (1, 0.5))
        self.assertEqual(attention.score(r, neg(r), z, z, z), (0, 0))
        t, q = attention.score(r, neg(r), u, neg(u), r)
        self.assertEqual(t, 1)
        self.assertEqual(q, 0)
        self.assertLess(attention.score(r, neg(r), u, neg(u), (2, 2, 2, 2))[1], 0)
        for item in self.cases:
            for method, (t, q) in item["scores"].items():
                if method != "one":
                    self.assertLessEqual(q, t / 2 + 1e-13)

    def test_original_and_sensitivity_cutoffs(self):
        s = self.results
        base = s["main"]
        self.assertEqual((base["n"], base["rotations"], s["raised"]["rotations"]), (192, 388, 383))
        self.assertEqual(
            [base["hits"][k] for k in ("proposed", "fixed", "one", "direct", "native")],
            [53, 2, 11, 31, 53],
        )
        self.assertEqual(
            [base["hits"][k] for k in attention.ROTATIONS], [63, 59, 58, 46, 56, 55, 51]
        )
        self.assertEqual(s["raised"]["hits"]["proposed"], 53)
        self.assertEqual((s["q05"]["proposed"], s["q10"]["proposed"]), (20, 9))
        self.assertEqual(
            [sum(s[name][k] for k in attention.ROTATIONS) for name in ("q05", "q10")], [199, 107]
        )
        self.assertAlmostEqual(base["score"], -757 / 6720)
        self.assertAlmostEqual(s["raised"]["score"], -61 / 560)
        self.assertEqual(s["coverage"], 11)
        self.assertTrue(all(d < 0 for d in s["delete_scores"]))
        self.assertFalse(s["rate_gate"])
        self.assertEqual(s["best_cut"], 0.046875)
        self.assertAlmostEqual(s["interval"][0], -0.1425, 4)
        self.assertAlmostEqual(s["interval"][1], 0.1172, 4)

    def test_tied_scores_and_strict_inequality(self):
        dummy = [{"scores": {k: (0.1, 0.05) for k in ("proposed", *attention.ROTATIONS)}}]
        self.assertEqual(attention.counts(dummy, 0.10)["proposed"], 0)
        self.assertEqual(attention.best_cut(dummy), 0)
        dummy[0]["scores"]["proposed"] = (0.11, 0.05)
        self.assertEqual(attention.best_cut(dummy), 1)

    def test_actual_probability_and_candidate_outcomes(self):
        s = self.results
        for key, counts in (
            ("clean", (378, 186, 92)),
            ("center", (207, 36, 13)),
            ("edited", (209, 36, 7)),
        ):
            self.assertEqual(tuple(s[key][x] for x in ("correct", "both", "top")), counts)
        self.assertEqual(s["transitions"]["clean_to_center"], {"lost": 171, "gained": 0})
        self.assertEqual(s["transitions"]["center_to_edited"], {"lost": 2, "gained": 4})
        self.assertEqual(s["both_improve"], 0)

    def test_precision_failure_preserved(self):
        d = self.results["precision"]
        self.assertEqual(d["entries"], 9600)
        self.assertEqual(d["repeat_max"], attention.EPSILON)
        self.assertTrue(
            all(d["maximum"][k] > 1e-4 for k in ("archive32", "archive64", "repeat32", "repeat64"))
        )
        self.assertLess(d["maximum"]["independent_attention"], 1e-8)
        self.assertLess(d["maximum"]["independent_logit"], 1e-8)


class ProbabilityCosts(unittest.TestCase):
    def test_probability_floors_and_unequal_masses(self):
        self.assertAlmostEqual(support.shared_minimum([1, 0], [0, 1], 0.7, 0.4, [0.3, 0.3]), 0.49)
        self.assertAlmostEqual(support.shared_minimum([0, 1], [1, 0], 0.4, 0.7, [0.3, 0.3]), 0.49)
        self.assertAlmostEqual(support.shared_minimum([1, 0], [1, 0], 0.6, 0.4, [0.2, 0.4]), 0.4)
        with self.assertRaises(ValueError):
            support.shared_minimum([1, 0], [0, 1], 1, 1, [0.7, 0.4])

    def test_answer_slot_weights_before_and_after_the_edit(self):
        table = support.allocations()
        groups = rows("attention/groups")
        original = by_case("weights")
        for i, design in enumerate(rows("attention/cases")):
            spec = attention.specification(design, groups[int(design["group"])])
            for r in original[i]:
                q, h = r["query"], r["head"]
                path = table[i][q][h]
                before = [float(r["p" + str(spec[k])]) for k in ("bpos", "dpos")]
                self.assertEqual(path["clean"], before)
                self.assertEqual(path["center"][0], path["center"][1])
                self.assertAlmostEqual(sum(path["center"]), sum(path["edited"]))
                self.assertTrue(0 <= min(path["edited"]) <= max(path["edited"]) <= 1)
                other = table[i]["C" if q == "A" else "A"][h]
                shift = path["edited"][0] - path["center"][0]
                self.assertAlmostEqual(shift, other["edited"][0] - other["center"][0])
        a = table[68]["A"]
        self.assertEqual([f"{x:.6%}" for x in a["1"]["clean"]], ["0.000335%", "93.455290%"])
        for h, points in [("1", 11.02), ("3", -32.76)]:
            change = a[h]["edited"][0] - a[h]["center"][0]
            self.assertAlmostEqual(100 * change, points, 2)

    def test_every_list_from_all_four_attention_rows(self):
        items = support.cases()
        self.assertEqual(len(items), 192)
        for r in items:
            self.assertTrue(r["aligned"])
            self.assertLessEqual(r["min_cost_chosen"], r["min_cost_reference"] + 1e-12)
            self.assertLessEqual(r["min_cost_reference"], r["common"] + 1e-12)
            self.assertLessEqual(r["common"], min(r["actual_E"], r["actual_L"]) + 1e-12)
        results = support.summary(items)
        self.assertAlmostEqual(results["common"]["mean"], 0.39754, 5)
        self.assertAlmostEqual(results["actual_L"]["mean"], 0.40838, 5)
        self.assertAlmostEqual(results["retain_chosen"]["median"], 0.0000117052, 10)
        self.assertLess(results["retain_chosen"]["maximum"], 0.05)
        self.assertEqual(results["at_least_one_percent"], 5)
