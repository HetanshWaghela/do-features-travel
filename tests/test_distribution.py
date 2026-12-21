"""Checks a reader can run in a fresh copy using the Python standard library."""

import base64
import csv
import hashlib
import io
import json
import re
import subprocess
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from xml.etree import ElementTree as ET

from replay import integrity
from replay.tables import DATA, ROOT
from tools import casebook, checksums, figures


class Distribution(unittest.TestCase):
    def test_snapshot(self):
        self.assertEqual(checksums.verify(), 25)
        total = 0
        with (DATA / "README.md").open(encoding="utf-8") as f:
            dictionary = f.read()
        for path in DATA.rglob("*.csv"):
            with self.subTest(table=path.name), path.open(encoding="utf-8", newline="") as f:
                records = csv.reader(f, strict=True)
                fields = next(records)
                self.assertEqual(len(set(fields)), len(fields))
                n = 0
                for record in records:
                    self.assertEqual(len(record), len(fields))
                    n += 1
                relative = path.relative_to(DATA).as_posix()
                self.assertIn(f"]({relative}) | {n:,} |", dictionary)
                total += n
        self.assertEqual(total, 25773)

    def test_changed_and_missing_measurements(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            a, b = root / "a.csv", root / "b.csv"
            a.write_bytes(b"v\n1\n")
            b.write_bytes(b"v\n2\n")
            (root / integrity.MANIFEST).write_bytes(integrity.snapshot(root))
            self.assertEqual(integrity.verify(root), 2)
            a.write_bytes(b"v\n3\n")
            with self.assertRaisesRegex(ValueError, "a.csv"):
                integrity.verify(root)
            a.rename(root / "new.csv")
            with self.assertRaisesRegex(ValueError, "a.csv, new.csv"):
                integrity.verify(root)

    def test_local_links(self):
        pages = [
            *ROOT.glob("*.md"),
            *ROOT.glob("docs/*.md"),
            DATA / "README.md",
            ROOT / "methods/README.md",
        ]
        targets = set()
        for path in pages:
            body = path.read_text(encoding="utf-8")
            links = re.findall(r"\]\(([^)\s]+)\)", body) + re.findall(
                r'(?:href|src)="([^"]+)"', body
            )
            for link in links:
                with self.subTest(page=path.name, link=link):
                    url = urlsplit(link)
                    if url.scheme:
                        self.assertEqual(url.scheme, "https")
                        continue
                    self.assertFalse(url.netloc or Path(url.path).is_absolute())
                    target = (path.parent / url.path).resolve() if url.path else path
                    self.assertTrue(target.is_relative_to(ROOT))
                    self.assertTrue(target.exists(), link)
                    if url.fragment:
                        headings = re.findall(
                            r"^#+ (.+)$", target.read_text(encoding="utf-8"), flags=re.MULTILINE
                        )
                        anchors = {
                            re.sub(r"[^\w -]", "", s.lower()).replace(" ", "-") for s in headings
                        }
                        self.assertIn(url.fragment, anchors)
                    targets.add(target)
        self.assertTrue(set(pages).issubset(targets))
        self.assertTrue(set((ROOT / "figures").glob("*.svg")).issubset(targets))

    def test_figure_sources(self):
        with redirect_stdout(io.StringIO()):
            figures.check_or_write(check=True)
        for path in (ROOT / "figures").glob("*.svg"):
            svg = ET.parse(path).getroot()
            self.assertEqual(svg.get("role"), "img")
            self.assertTrue(svg.findtext("{*}title"))
            self.assertTrue(svg.findtext("{*}desc"))
            self.assertEqual(svg.get("viewBox"), f"0 0 {svg.get('width')} {svg.get('height')}")
            for element in svg.iter():
                self.assertNotIn(element.tag.split("}")[-1], {"script", "image", "foreignObject"})
                self.assertFalse(any(k.endswith("href") for k in element.attrib))

    def test_offline_casebook(self):
        page = casebook.OUTPUT.read_bytes()
        self.assertTrue(casebook.build() == page, "Rebuild casebook.html")
        markup = page.decode("utf-8")
        self.assertNotIn("<script src=", markup)
        self.assertIn("default-src 'none'", markup)
        (script,) = re.findall(r"<script>(.*?)</script>", markup, re.DOTALL)
        digest = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode("ascii")
        self.assertIn(f"script-src 'sha256-{digest}'", markup)
        (encoded,) = re.findall(
            r'<script type="application/json" id="data">(.*?)</script>', markup, re.DOTALL
        )
        self.assertNotIn("<", encoded)
        payload = json.loads(encoded)
        self.assertEqual(len(payload["pairs"]), 16)
        self.assertEqual(len(payload["blocks"]), 12)
        self.assertEqual([r["id"] for r in payload["cases"]], list(range(192)))
        self.assertEqual(payload["pairs"]["40"]["comparisons"]["crossmodel"]["rank"], 15)
        self.assertTrue(all(b["n"] == len(b["values"]) for b in payload["blocks"]))


class Commands(unittest.TestCase):
    def cli(self, *args, status=0):
        result = subprocess.run(
            [sys.executable, "-B", "-S", "-m", "replay", *args],
            cwd=ROOT,
            capture_output=True,
            encoding="utf-8",
            timeout=45,
        )
        self.assertEqual(result.returncode, status, result.stderr)
        return result.stderr if status else result.stdout

    def test_report(self):
        out = self.cli()
        self.assertIn("0.949413 vs 0.954081", out)
        self.assertRegex(out, r"Rate rule\s+FAIL")
        self.assertIn("24/192", out)
        summary = json.loads(self.cli("--json"))
        self.assertEqual(set(summary), {"features", "context", "attention", "matched", "support"})
        self.assertFalse(summary["attention"]["rate_gate"])

    def test_examples(self):
        feature = json.loads(self.cli("feature", "40", "--json"))
        self.assertEqual(feature["comparisons"]["crossmodel"]["winners"], [29])
        self.assertIn("unavailable", self.cli("feature", "360"))
        block = json.loads(self.cli("--json", "block", "0"))
        self.assertEqual(block["fixed_row"], 2)
        self.assertIn("Fit 3", self.cli("block", "0"))
        case = json.loads(self.cli("case", "68", "--json"))
        self.assertEqual(case["specification"]["sign"], [-1, 1])
        self.assertEqual(case["matched"]["flips"], 1)
        self.assertIn("0.94981", self.cli("case", "68"))

    def test_range_errors(self):
        for mode, index in [("feature", "0"), ("case", "-1"), ("case", "192"), ("block", "12")]:
            with self.subTest(mode=mode, index=index):
                err = self.cli(mode, index, status=2)
                self.assertIn("error:", err)
                self.assertNotIn("Traceback", err)
