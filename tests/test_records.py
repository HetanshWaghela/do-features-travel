"""Record format invariants that can be checked without a model or original run files."""

import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from replay import matched
from tools import compare_records as records


class Records(unittest.TestCase):
    def test_bound_choices(self):
        with TemporaryDirectory() as temp:
            p = Path(temp)
            choices = b'{"coefficient":0.4}\n'
            file = p / "068.choices.json"
            file.write_bytes(choices)
            result = {"spec": {"index": 68}, "plan_hash": hashlib.sha256(choices).hexdigest()}
            (p / "068.outcomes.json").write_text(json.dumps(result), encoding="utf-8")
            self.assertEqual(records.read_pair(p, 68), ({"coefficient": 0.4}, result))
            file.write_bytes(b'{"coefficient":0.5}\n')
            with self.assertRaisesRegex(ValueError, "different choices"):
                records.read_pair(p, 68)

    def test_mirrored_and_donor_rows(self):
        locate = records.swap_location
        # A came first and has the smaller step. The larger pattern is the later key.
        slots = (0.15, -0.60)
        self.assertEqual(locate("H_neg", 1, 0, slots), ("stock", 1))
        self.assertEqual(locate("H_neg", 0, 0, slots), ("L.donors", 0))
        self.assertEqual(locate("H_pos", 0, 0, slots), ("L.mirror1", 0))
        self.assertEqual(locate("L_neg", 1, 0, slots), ("E.mirror1", 1))
        self.assertEqual(locate("L_pos", 1, 0, slots), ("E.donors", 0))
        self.assertEqual(locate("K_neg", 1, 0, slots), ("match-", 1))
        self.assertEqual(locate("K_pos", 0, 0, slots), ("match+", 0))
        with self.assertRaises(ValueError):
            locate("missing", 0, 0, slots)

    def test_six_readings_cover_both_source_patterns(self):
        tables = records.reference()
        for index, design in tables["design"].items():
            order = int(design["order"])
            slots = tuple(float(design[k]) for k in ("slot_a", "slot_c"))
            points = {
                records.swap_location(label, q, order, slots)
                for q in (0, 1)
                for label in matched.LABELS
            }
            self.assertEqual(
                points,
                {
                    (key, q)
                    for q in (0, 1)
                    for key in ("stock", "match+", "match-", "E.mirror1", "L.mirror1")
                }
                | {("E.donors", 0), ("L.donors", 0)},
            )
            self.assertEqual(len(tables["swaps"][index]), len(points))
            self.assertEqual(len(tables["endpoints"][index]), 53)
