"""Check local binary64 outputs of methods.attention.measure.prefix against the snapshot."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from replay import attention, matched
from replay.integrity import verify
from replay.tables import by_case, rows, unique

STAGES = {"clean": "stock", "center": "L0", "positive": "proposed+", "negative": "proposed-"}


def read_pair(folder, index):
    """Check the link between each saved set of choices and its outcomes."""
    choices = (folder / f"{index:03d}.choices.json").read_bytes()
    result = json.loads((folder / f"{index:03d}.outcomes.json").read_bytes())
    if result["plan_hash"] != hashlib.sha256(choices).hexdigest():
        raise ValueError(f"Case {index} points to different choices")
    if result["spec"]["index"] != index:
        raise ValueError(f"Unexpected case ID in record {index}")
    return json.loads(choices), result


def swap_location(label, recipient, order, slots):
    """Resolve a six-reading label into the original state and row within that state."""
    if label not in matched.LABELS:
        raise ValueError(f"Unknown reading {label}")
    positive = label.endswith("_pos")
    if label.startswith("K"):
        return ("match+" if positive else "match-"), recipient

    high = int(abs(slots[1]) > abs(slots[0]))
    source = high if label.startswith("H") else 1 - high
    name = "E" if source == order else "L"
    if positive != (slots[source] > 0):
        return name + ".mirror1", recipient
    if recipient == source:
        return "stock", recipient
    # A donor record has one row per head, in head order 1, 3.
    return name + ".donors", 0


def reference():
    """Read the tables once, even when checking all 192 cases."""
    return {
        "design": unique(rows("attention/cases"), lambda r: int(r["case"])),
        "groups": unique(rows("attention/groups"), lambda r: int(r["group"])),
        **{k: by_case(k) for k in ("weights", "endpoints", "answers", "swaps", "geometry")},
    }


def check_case(index, plan, outcome, tables):
    """Check exact equality of the distributed fields, stopping at the first difference."""
    design = tables["design"][index]
    group = tables["groups"][int(design["group"])]
    spec = attention.specification(design, group)
    if spec != outcome["spec"]:
        raise ValueError(f"Case {index} has different inputs")
    records = outcome["records"]
    chosen = plan["strategies"]["proposed"]
    slots = [r[0] for r in outcome["slot"]]
    count = 0

    def check(label, actual, expected):
        nonlocal count
        if actual != expected:
            raise ValueError(f"Case {index}, {label} differs from the snapshot")
        count += 1

    for j, h in enumerate(("1", "3")):
        check("slot", slots[j], float(design[("slot_a", "slot_c")[j]]))
        check("coefficient", chosen["u"][j], float(design["u" + h]))
        check("eligibility", int(outcome["onevalid"][h]), int(design["valid" + h]))
    check("predicted score", chosen["optimum"], float(design["predicted"]))

    for row in tables["weights"][index]:
        q, h = "AC".index(row["query"]), int(row["head"])
        weights = outcome["rows"][q][h]
        check("attention length", len(weights), len(spec["input"][q]))
        for i, value in enumerate(weights):
            check(f"query {q} head {h} position {i}", value, float(row[f"p{i}"]))

    (geometry,) = tables["geometry"][index]
    a, b = outcome["W"]
    for key, left, right in (("gram11", a, a), ("gram13", a, b), ("gram33", b, b)):
        dot = math.fsum(x * y for x, y in zip(left, right, strict=True))
        check(key, dot, float(geometry[key]))

    for row in tables["endpoints"][index]:
        key = row["condition"].replace("_pos", "+").replace("_neg", "-")
        for j, col in enumerate(attention.COLS):
            q = j % 2
            scale = ("live", "fix")[j // 2]
            b, d = records[key][scale][q]
            check(f"{key} {col}", b - d, float(row[col]))
            check(f"{key} cached gap", records[key]["g"][q][j // 2], b - d)

    for row in tables["answers"][index]:
        q = "AC".index(row["query"])
        state = records[STAGES[row["change"]]]
        target = int(spec["sign"][q] < 0)
        check("target", "BD"[target], row["target"])
        check("B logit", state["live"][q][0], float(row["b"]))
        check("D logit", state["live"][q][1], float(row["d"]))
        check("log normalizer", state["logZ"][q], float(row["log_z"]))
        check("rank", state["rank"][q][target], int(row["rank"]))
        check("target wins", state["top"][q] == spec["bd"[target]], bool(int(row["top"])))

    for row in tables["swaps"][index]:
        q = "AC".index(row["query"])
        name, position = swap_location(row["condition"], q, spec["order"], slots)
        record = records[name]
        for scale, column in (("live", "live"), ("fix", "fixed")):
            for j, token in enumerate("bd"):
                key = f"{token}_{column}"
                check(f"{name} {key}", record[scale][position][j], float(row[key]))
        top = record["top"][position]
        wanted = spec["b"] if spec["sign"][q] > 0 else spec["d"]
        check(name + " winner", top, int(row["top_id"]))
        check(name + " target", top == wanted, bool(int(row["target_top"])))
    return count


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path, help="directory containing the paired JSON records")
    cli.add_argument("--case", type=int, metavar="ID", help="check one case only (0 to 191)")
    args = cli.parse_args()
    verify()
    tables = reference()
    if args.case is not None and args.case not in tables["design"]:
        cli.error("case must be between 0 and 191")
    ids = [args.case] if args.case is not None else sorted(tables["design"])
    count = 0
    try:
        for index in ids:
            plan, outcome = read_pair(args.folder, index)
            count += check_case(index, plan, outcome, tables)
    except (OSError, KeyError, IndexError, TypeError, ValueError) as exc:
        cli.error(str(exc))
    print(f"Checked {len(ids)} record pairs and {count:,} numerical or categorical comparisons")


if __name__ == "__main__":
    main()
