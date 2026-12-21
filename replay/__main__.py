"""Run with python3 -m replay from the repository root."""

import argparse
import json

from . import attention, context, features, matched, support
from .integrity import verify
from .tables import rows


def case_record(index):
    designs = rows("attention/cases")
    spec = designs[index]
    points = attention.cases()[index]
    single = matched.cases()[index]
    if not (int(spec["case"]) == points["id"] == single["id"] == index):
        raise ValueError("Inconsistent case numbering")
    group = rows("attention/groups")[points["group"]]
    return dict(
        design=spec,
        specification=attention.specification(spec, group),
        primary=points,
        matched=single,
        support=support.cases()[index],
        allocation=support.allocations()[index],
    )


def show_case(report):
    s, p, m = report["design"], report["primary"], report["matched"]
    key_a, key_c = ("AD", "CB") if int(s["binding"]) else ("AB", "CD")
    print(
        f"Case {p['id']:03d}   group {p['group']:02d}   {key_a} {key_c}   "
        f"first {'AC'[int(s['order'])]}   filler {s['gap']}"
    )
    t = p["scores"]["proposed"][0]
    r = sum(p["scores"][k][0] > attention.CUTOFF for k in attention.ROTATIONS)
    print(f"Two heads     T = {t:+.5f}   {r}/7 rotations pass")
    print(
        "Correct within B/D   "
        + "   ".join(
            f"{key} {p['behavior'][key]['correct']}/2" for key in ("clean", "center", "edited")
        )
    )
    print(f"Retained around the original attention rows   {report['support']['retain_chosen']:.5%}")
    print(
        "\nAttention on B / D       Original                    Center                    Signed step"
    )
    for q, heads in report["allocation"].items():
        for h, stages in heads.items():
            print(
                f"Ask {q}   head {h}  "
                + "  ".join(f"{b:10.6%} / {d:10.6%}" for b, d in stages.values())
            )
    print(f"\nOne head      ratio = {m['t']:.6f}")
    print("B-D scores       A live     C live    A fixed    C fixed")
    for tag, left, right in zip(matched.LABELS, *m["values"].values(), strict=True):
        print(f"{tag:12}" + "".join(f"{v:11.5f}" for v in (*left, *right)))
    print(f"Smallest per-score allowance across readouts   {m['joint']['six']:.5f}")
    print(f"Matched B/D winner changes on live scores       {m['flips']}/4")


def show_feature(record):
    i, cca = record["factor"], record["cca"]
    print(f"Pair {i}   Gemma to Llama")
    print(
        f"Leading test CCA   matched {cca['matched']:.6f}   random direction {cca['control']:.6f}"
    )
    print("\nPartner retrieval by CKA         intended    rank     best candidate IDs")
    labels = {
        "crossmodel": "Gemma to Llama",
        "withinA_half": "Gemma at half strength",
        "withinB_half": "Llama at half strength",
        "crossmodel_conditional_rank8": "Gemma to Llama, projected",
    }
    for key, row in record["comparisons"].items():
        name = labels[key]
        if row is None:
            print(f"{name:32} unavailable")
            continue
        rank = f"{row['rank']}/{len(row['scores'])}"
        winners = ", ".join(map(str, row["winners"]))
        print(f"{name:32} {row['scores'][i]:.6f}   {rank:8} {winners}")


def show_block(b):
    print(f"Token {b['token']}   source {b['source']}   {b['n']} classes")
    print("Rows choose axes. Columns choose the evaluation context. * marks a match.")
    for i, row in enumerate(b["values"]):
        print(
            f"Fit {i + 1}   "
            + "  ".join(f"{v: .4f}{'*' if j == i else ' '}" for j, v in enumerate(row))
        )
    print(
        f"Matched {b['home']:.6f}   mismatched {b['away']:.6f}   "
        f"best fixed row (Fit {b['fixed_row'] + 1}) {b['fixed']:.6f}"
    )
    print(f"Match advantage over mismatches {b['contrast']:+.6f}")
    print(f"Match advantage over fixed row  {b['advantage']:+.6f}")


def report():
    return dict(
        features=features.summary(),
        context=context.summary(),
        attention=attention.summary(attention.cases()),
        matched=matched.summary(matched.cases()),
        support=support.summary(support.cases()),
    )


def show_summary(results):
    f, c, a, m = (results[k] for k in ("features", "context", "attention", "matched"))
    print("DO FEATURES TRAVEL?   /   Saved measurements\n")
    print("01  KL rank agreement       N     matched    random direction")
    for name, row in f["runs"].items():
        print(
            f"    {name:19} {row['n']:4d}   {row['matched']:9.6f}   {row['random_direction']:9.6f}"
        )
    z = f["cca"]
    print(f"    Leading held-out correlation   {z['matched']:.6f} vs {z['random_dir']:.6f}")
    for key, name in (("withinA_half", "Gemma at half strength"), ("crossmodel", "Gemma to Llama")):
        r = f["retrieval"][key]
        print(f"    CKA unique wins   {name:25} {r['unique']:2}/{r['n']}")
    x = c["partitions"]["mfa"]
    print("\n02  Context, holding token and source fixed")
    print(
        f"    Matched minus mismatched     {x['contrast']:+.6f}    {x['positive']}/{x['blocks']} positive"
    )
    print(
        f"    Matched minus best fixed     {x['advantage']:+.6f}    {x['wins']}/{x['blocks']} positive"
    )
    g = a["main"]
    print("\n03  Two-head intervention")
    print(f"    Calibrated    {g['hits']['proposed']:3}/{g['n']:<4}    {g['rate']:.2%}")
    print(f"    Rotations     {g['rotations']:3}/{7 * g['n']:<4}    {g['rotation_rate']:.2%}")
    print(f"    Paired difference   {100 * g['difference']:+.2f} points    required +10.00")
    print(f"    Rate rule           {'PASS' if a['rate_gate'] else 'FAIL'}")
    print(
        "    Correct within B/D   "
        + "   ".join(f"{key} {a[key]['correct']}/384" for key in ("clean", "center", "edited"))
    )
    print(f"    Both target probabilities improved   {a['both_improve']}/{g['n']}")
    print("\n04  Matched changes in one head (exploratory)")
    z = m["live"]
    print(f"    Mean contrast     {z['raw']:+.4f} before    {z['matched']:+.4f} after matching")
    print(
        f"    Shared correction fails in {m['six']}/{g['n']} lists across {m['six_groups']} groups"
    )
    print(f"    Both extra readings required   {len(m['six_only'])} lists")
    print(
        f"    Missing-entry MAE    one sign each {z['split_missing']:.5f}    "
        f"both on one {z['across_missing']:.5f}"
    )


def main():
    cli = argparse.ArgumentParser(description="Read the saved measurements offline.")
    cli.add_argument("--json", action="store_true", help="write machine-readable results")
    commands = cli.add_subparsers(dest="action")
    pair = commands.add_parser("feature", help="inspect a fitted pair by its original ID")
    pair.add_argument("index", type=int, metavar="ID")
    pair.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
    for name, n, description in (
        ("case", 192, "inspect one synthetic list"),
        ("block", 12, "inspect one token/source matrix"),
    ):
        cmd = commands.add_parser(name, help=description)
        cmd.add_argument("index", type=int, metavar=f"0..{n - 1}")
        cmd.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
        cmd.set_defaults(limit=n)
    args = cli.parse_args()
    try:
        verify()
    except (OSError, ValueError) as exc:
        cli.error(str(exc))
    if args.action in ("case", "block") and not 0 <= args.index < args.limit:
        cli.error(f"{args.action} index must be between 0 and {args.limit - 1}")
    if args.action == "feature":
        records = features.pair_records()
        if args.index not in records:
            cli.error("choose a pair from " + ", ".join(map(str, records)))
        data, display = records[args.index], show_feature
    elif args.action == "case":
        data, display = case_record(args.index), show_case
    elif args.action == "block":
        data, display = context.blocks()[args.index], show_block
    else:
        data, display = report(), show_summary
    if args.json:
        print(json.dumps(data, indent=2, allow_nan=False))
    else:
        display(data)


if __name__ == "__main__":
    main()
