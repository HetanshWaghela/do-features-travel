"""Regression tests for the earlier screens and comparisons."""

import unittest
from collections import Counter
from math import isclose

from replay import context, features
from replay.tables import rows, unique


class Anchors(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = features.summary()

    def test_original_comparison_families(self):
        out = self.report
        totals = {"gemma": 1040, "shared": 406, "separate": 766, "concepts": 39, "bank": 83}
        self.assertEqual({name: g["n"] for name, g in out["runs"].items()}, totals)
        for name, r in out["screening"].items():
            self.assertEqual(r["level2"], totals[name])
            self.assertLessEqual(r["level2"], r["level1"])
            self.assertLessEqual(r["level1"], min(r["above"], r["stable"]))
        self.assertEqual(out["paired"]["before"]["n"], 406)
        self.assertEqual(out["paired"]["after"]["n"], 406)
        self.assertAlmostEqual(out["paired"]["before"]["kl_matched"], 12.401544, 6)
        self.assertAlmostEqual(out["paired"]["after"]["kl_matched"], 2.216671, 6)
        self.assertAlmostEqual(out["paired"]["after"]["matched"], 0.173616, 6)
        self.assertAlmostEqual(out["paired"]["after"]["random_direction"], 0.163965, 6)
        self.assertAlmostEqual(out["strength_ratio"], 13.04, 2)
        later = {r["anchor"] for r in rows("features/anchors") if r["run"] == "separate"}
        self.assertEqual(later, set(unique(rows("features/strengths"), lambda r: r["anchor"])))

    def test_bin_support_and_exclusions(self):
        for r in rows("features/frequency"):
            self.assertEqual(sum(int(r[f"level{i}"]) for i in range(5)), int(r["total"]))
        bins = self.report["screening"]["gemma"]["bins"]
        self.assertEqual(sum(b["n"] for b in bins), 3992)
        self.assertEqual(
            [(b["n"], b["at_least_level2"]) for b in bins[:2]], [(3925, 979), (47, 38)]
        )

    def test_sensitivity_to_bootstrap_zeros(self):
        r = self.report["runs"]["gemma"]
        self.assertEqual(r["zeros"], [56, 42, 30, 10])
        self.assertEqual((r["intersection"], r["intersection_add_one"]), (5, 0))
        for k, x in self.report["runs"].items():
            if k != "gemma":
                self.assertEqual(x["intersection"], 0)

    def test_bh_step_up_and_ties(self):
        self.assertEqual(features.bh_indices([0.026, 0.029, 0.8]), {0, 1})
        self.assertEqual(features.bh_indices([0.05, 0.05]), {0, 1})
        self.assertEqual(features.bh_indices([]), set())
        for vals in ([-1], [1.1], [float("nan")]):
            with self.assertRaises(ValueError):
                features.bh_indices(vals)

    def test_retrieval_with_ties(self):
        d = self.report["retrieval"]
        self.assertEqual(
            d["crossmodel"], dict(n=16, top=2, unique=1, fractional=1.5, median_rank=8)
        )
        self.assertEqual(d["withinA_half"]["unique"], 15)
        self.assertEqual(d["withinB_half"]["unique"], 11)
        self.assertEqual(d["withinB_half"]["n"], 15)
        self.assertEqual(d["crossmodel_conditional_rank8"]["unique"], 0)

    def test_individual_pairs_and_missing_comparison(self):
        pairs = features.pair_records()
        self.assertEqual(len(pairs), 16)
        n = 0
        missing = []
        for i, pair in pairs.items():
            self.assertEqual(i, pair["factor"])
            for key, entry in pair["comparisons"].items():
                if entry is None:
                    missing.append((i, key))
                    continue
                scores = entry["scores"]
                n += len(scores)
                ordered = sorted(scores, key=scores.get, reverse=True)
                self.assertIn(ordered[0], entry["winners"])
                self.assertEqual(i in entry["winners"], entry["rank"] == 1)
                self.assertLessEqual(entry["rank"], 1 + ordered.index(i))
        self.assertEqual(n, 993)
        self.assertEqual(missing, [(360, "withinB_half")])
        self.assertEqual(pairs[240]["comparisons"]["crossmodel"]["winners"], [240, 300])
        self.assertEqual(pairs[40]["comparisons"]["crossmodel"]["rank"], 15)
        self.assertEqual(pairs[40]["comparisons"]["withinA_half"]["rank"], 1)
        self.assertEqual(pairs[40]["comparisons"]["withinB_half"]["rank"], 1)
        self.assertAlmostEqual(pairs[40]["cca"]["matched"], 0.941175, places=6)

    def test_all_held_out_coefficients(self):
        spectra = rows("features/spectra")
        self.assertEqual(len(unique(spectra, lambda r: (r["factor"], r["comparison"]))), 128)
        self.assertEqual(set(Counter(r["comparison"] for r in spectra).values()), {16})
        for r in spectra:
            self.assertTrue(all(-1 <= float(r[f"rho_{j}"]) <= 1 for j in range(1, 51)))
        self.assertEqual(self.report["cca_wins"], 7)
        for k, n in [
            ("matched", 0.949413),
            ("random_dir", 0.954081),
            ("randAB", 0.953781),
            ("anchor_a_half", 0.997404),
        ]:
            self.assertAlmostEqual(self.report["cca"][k], n, 6)


class Context(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = context.summary()

    def test_signed_control_and_dictionary_checks(self):
        d = self.report["diagnostics"]
        self.assertEqual(d["failed_cells"], {"ctx4": 3, "last": 0})
        self.assertAlmostEqual(d["width_agreement_by_cosine"]["last"], 0.98746, 5)
        self.assertEqual(context.ranks([0.4, 0.1, 0.1, 0.2]), [4, 1.5, 1.5, 3])
        for r in d["sae_gaps"].values():
            self.assertTrue(
                isclose(r["gap"], r["gap_fixed"] + r["gap_prompt_specific"], abs_tol=0.00011)
            )
        self.assertAlmostEqual(self.report["basis_gap"], -0.0074, 4)
        self.assertAlmostEqual(self.report["token_gap"], 0.0497, 4)
        self.assertAlmostEqual(self.report["crossover"]["A_mfa_matched"]["contrast"], 0.02447, 5)
        self.assertAlmostEqual(self.report["crossover"]["PS_mfa_sd1"]["contrast"], 0.046783, 6)
        self.assertAlmostEqual(self.report["same_source_h"]["contrast"], 0.022695, 6)

    def test_join_every_class_and_example(self):
        def key(row):
            return row["token"], row["source"], row["partition"], row["class"]

        classes = unique(rows("context/classes"), key)
        members = rows("context/membership")
        self.assertEqual(
            Counter(map(key, members)), Counter({k: int(r["n_eval"]) for k, r in classes.items()})
        )
        self.assertEqual(len(unique(members, lambda r: (r["partition"], r["cut"]))), 4641)
        for r in rows("context/blocks"):
            for field in ("row", "column"):
                self.assertIn((r["token"], r["source"], r["partition"], r[field]), classes)
        s = self.report["selection"]
        self.assertEqual((s["all_cuts"], s["snippets"], s["shared_cuts"]), (4300, 1914, 221))
        self.assertEqual((s["from_h"], s["reused"], s["fresh"]["classes"]), (12, 19, 26))
        self.assertAlmostEqual(s["fresh"]["contrast"], 0.015149, 6)
        self.assertEqual(s["outside_court"]["wins"], 0)
        self.assertEqual(s["outside_court"]["weight"], 11)

    def test_all_blocks_and_baselines(self):
        m = self.report["partitions"]["mfa"]
        self.assertEqual((m["blocks"], m["classes"], m["weight"]), (12, 45, 33))
        self.assertEqual((m["positive"], m["wins"]), (12, 4))
        self.assertAlmostEqual(m["contrast"], 0.0229430303, 9)
        self.assertAlmostEqual(m["advantage"], -0.0006021717, 9)
        self.assertAlmostEqual(m["oracle"], 0.0884053, 7)
        self.assertAlmostEqual(self.report["partitions"]["km"]["contrast"], 0.018751, 6)
        for b in self.report["blocks"]:
            self.assertGreaterEqual(b["oracle"] + 1e-14, max(b["home"], b["fixed"]))
            self.assertAlmostEqual(b["home"] - b["uniform"], b["contrast"] * (b["n"] - 1) / b["n"])
            moved = context.score([[x - 0.03 for x in r] for r in b["values"]])
            self.assertAlmostEqual(b["minor"] - 0.06 * b["contrast"], moved["minor"])
            self.assertAlmostEqual(b["advantage"], moved["advantage"])

    def test_incomplete_or_duplicate_blocks_are_rejected(self):
        small = [
            {"row": i, "column": j, "agreement": int(i == j)} for i in range(2) for j in range(2)
        ]
        self.assertEqual(context.score(context.matrix(small))["contrast"], 1)
        for entries in ([], small[:-1], small + small[:1]):
            with self.assertRaises(ValueError):
                context.matrix(entries)
        with self.assertRaises(ValueError):
            context.score([[1, 2], [3]])

    def test_row_strength_can_win_in_spite_of_matching(self):
        b = context.score([[0.1, 0], [0.9, 1]])
        self.assertGreater(b["contrast"], 0)
        self.assertLess(b["advantage"], 0)
        self.assertEqual(b["fixed_row"], 1)
