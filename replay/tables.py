"""Small CSV readers. Paths are relative to this package, never the current folder."""

import csv
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def rows(table):
    with (DATA / (table + ".csv")).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def collect(records, key):
    groups = defaultdict(list)
    for record in records:
        groups[key(record)].append(record)
    return dict(groups)


def unique(records, key):
    output = {}
    for record in records:
        name = key(record)
        if name in output:
            raise ValueError(f"Duplicate entry {name}")
        output[name] = record
    return output


def by_case(table):
    return collect(rows("attention/" + table), lambda row: int(row["case"]))
