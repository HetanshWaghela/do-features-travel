"""Build a single offline artifact from local measurements, styles and script."""

import argparse
import base64
import hashlib
import json
from pathlib import Path

from replay import attention, context, features, matched, support
from replay.tables import ROOT, rows

SOURCE = Path(__file__).resolve().parent / "web"
OUTPUT = ROOT / "casebook.html"


def data():
    primary = attention.cases()
    single = matched.cases()
    design = rows("attention/cases")
    weights = support.allocations()
    cases = []
    for i, (r, a, m) in enumerate(zip(design, primary, single, strict=True)):
        if not i == int(r["case"]) == a["id"] == m["id"]:
            raise ValueError(f"Unaligned source rows at {i}")
        cases.append(
            {
                "id": i,
                "group": a["group"],
                "binding": int(r["binding"]),
                "order": int(r["order"]),
                "gap": int(r["gap"]),
                "score": a["scores"]["proposed"][0],
                "rotations": sum(a["scores"][k][0] > attention.CUTOFF for k in attention.ROTATIONS),
                "ratio": m["t"],
                "allocation": weights[i],
                "behavior": {k: a["behavior"][k] for k in ("clean", "center", "edited")},
                "values": m["values"],
                "joint": m["joint"],
                "flips": m["flips"],
                "errors": {
                    scale: {k: x[k] for k in ("minus", "plus", "six", "shape")}
                    for scale, x in m["by_scale"].items()
                },
            }
        )
    return {
        "pairs": features.pair_records(),
        "retrieval": features.retrieval(),
        "cases": cases,
        "blocks": context.blocks(),
    }


def build():
    def read(f):
        return (SOURCE / f).read_text(encoding="utf-8")

    script = read("casebook.js")
    art = (ROOT / "figures/source/traces.svg").read_text(encoding="utf-8")
    replacements = {
        "STYLE": read("style.css"),
        "TRACES": art,
        "SCRIPTHASH": base64.b64encode(hashlib.sha256(script.encode()).digest()).decode("ascii"),
        "SCRIPT": script,
        "DATA": json.dumps(data(), allow_nan=False, separators=(",", ":")).replace("<", r"\u003c"),
    }
    page = read("template.html")
    for name, value in replacements.items():
        key = "@@" + name + "@@"
        if page.count(key) != 1:
            raise ValueError(f"Template requires one {key}")
        page = page.replace(key, value)
    return page.encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify without modifying the file")
    args = parser.parse_args()
    page = build()
    if args.check:
        if OUTPUT.read_bytes() != page:
            raise ValueError("Stale casebook")
        print("Checked casebook.html")
    else:
        OUTPUT.write_bytes(page)
        print(f"Wrote {OUTPUT.name} ({len(page):,} bytes)")


if __name__ == "__main__":
    main()
