"""Generate the self-contained README and guide illustrations from the replay."""

import argparse
from html import escape
from xml.etree import ElementTree as ET

from replay import attention, context, features, support
from replay.tables import ROOT

DEST = ROOT / "figures"
INK = "#101e30"
MILK = "#f7f4eb"
MINT = "#52dfc4"
CORAL = "#ff9165"
TEAL = "#006959"
RUST = "#a13c1b"
LIGHT = "#bacbd8"
SLATE = "#445872"
GRAY = "#cbd2cf"

SANS = "Arial, Helvetica, sans-serif"
MONO = "Courier New, Courier, monospace"
SERIF = "Georgia, Times New Roman, serif"


def signed(x, places=2):
    return f"{x:+.{places}f}".replace("-", "−")


class Canvas:
    def __init__(self, height, label, description, color=MILK, width=1200):
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
            f'width="{width}" height="{height}" role="img" aria-labelledby="title desc">',
            f'<title id="title">{escape(label)}</title><desc id="desc">{escape(description)}</desc>',
        ]
        self.rect(0, 0, width, height, color)

    def rect(self, x, y, w, h, fill, radius=0):
        self.parts.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" fill="{fill}"/>'
        )

    def text(
        self,
        x,
        y,
        value,
        size=23,
        fill=INK,
        font=SANS,
        weight=400,
        anchor="start",
        spacing=0,
        italic=False,
    ):
        self.parts.append(
            f'<text x="{x}" y="{y}" fill="{fill}" text-anchor="{anchor}" '
            f'font-family="{font}" font-size="{size}" font-weight="{weight}" '
            f'letter-spacing="{spacing}" font-style="{"italic" if italic else "normal"}">'
            f"{escape(str(value))}</text>"
        )

    def line(self, x, y, xx, yy, color=GRAY, weight=1, dash="none"):
        self.parts.append(
            f'<path d="M{x:.2f},{y:.2f} L{xx:.2f},{yy:.2f}" '
            f'stroke="{color}" stroke-width="{weight}" stroke-dasharray="{dash}"/>'
        )

    def dot(self, x, y, r, color, border="none", weight=0):
        self.parts.append(
            f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{color}" '
            f'stroke="{border}" stroke-width="{weight}"/>'
        )

    def header(self, index, caption):
        self.text(50, 49, index, 21, TEAL, MONO, 700, spacing=1.5)
        self.text(1150, 49, caption, 21, SLATE, MONO, 700, anchor="end")
        self.line(50, 70, 1150, 70)

    def svg(self):
        blob = "\n".join([*self.parts, "</svg>", ""])
        ET.fromstring(blob)
        return blob


def cover():
    canvas = Canvas(
        430,
        "Do features travel?",
        "A visual investigation of feature matching and interventions in language "
        "models. The crossing traces are schematic.",
        INK,
    )
    canvas.rect(57, 54, 17, 17, CORAL)
    canvas.text(94, 70, "MECHANISTIC INTERPRETABILITY", 20, LIGHT, MONO, 700, spacing=2)
    canvas.text(52, 196, "Do features", 98, MILK, SERIF, spacing=-3)
    canvas.text(52, 297, "travel?", 110, MINT, SERIF, spacing=-3, italic=True)
    canvas.line(56, 342, 542, 342, "#4c6380", 1.3)
    canvas.text(56, 383, "Gemma", 23, MILK, SANS, 700)
    canvas.text(178, 383, "/", 24, CORAL, MONO)
    canvas.text(224, 383, "Llama", 23, MILK, SANS, 700)
    canvas.text(328, 383, "/", 24, CORAL, MONO)
    canvas.text(374, 383, "Pythia", 23, MILK, SANS, 700)
    traces = (DEST / "source" / "traces.svg").read_text(encoding="utf-8")
    # This standalone illustration has no external references, fonts or script.
    inner = traces.partition(">")[2].rpartition("</svg>")[0]
    canvas.parts.append(f'<g transform="translate(570 15)" fill="none">{inner}</g>')
    return canvas.svg()


def comparison():
    b = context.blocks()[0]
    p = Canvas(
        565,
        "The same three-by-three table, two choices",
        "Code contexts. Picking the diagonal averages 0.0605. Reusing row 3 "
        "averages 0.0735. This fixed row was selected in hindsight.",
    )
    p.header("CONTEXT  /  BLOCK 00", "AGREEMENT  ·  HIGHER IS BETTER")
    p.line(600, 105, 600, 524)
    for left, fixed in ((54, False), (648, True)):
        tint = RUST if fixed else TEAL
        head = "Reuse the best row" if fixed else "Match each context"
        p.text(left, 135, head, 40, INK, SERIF)
        for j in range(3):
            p.text(left + 143 + 135 * j, 191, f"Set {j + 1}", 23, SLATE, anchor="middle")
        for i, row in enumerate(b["values"]):
            p.text(left, 253 + i * 70, f"Fit {i + 1}", 23, SLATE)
            for j, value in enumerate(row):
                chosen = (i == b["fixed_row"]) if fixed else (i == j)
                x, y = left + 143 + 135 * j, 244 + i * 70
                p.rect(x - 64, y - 31, 128, 62, tint if chosen else "#e4e7e3", 5)
                p.text(
                    x,
                    y + 8,
                    f"{value:.4f}",
                    25,
                    "#ffffff" if chosen else INK,
                    MONO,
                    700 if chosen else 400,
                    anchor="middle",
                )
        p.text(left, 517, f"{b['fixed' if fixed else 'home']:.4f}", 57, tint, SERIF)
        p.text(left + 219, 512, "selected mean", 25, SLATE)
    return p.svg()


def scalar():
    f = features.summary()
    p = Canvas(
        478,
        "Recalibration changed both curves",
        "On the same 406 anchors, the matched correlation rose from −0.028 to "
        "0.174. Random directions also rose, from −0.026 to 0.164.",
    )
    p.header("CALIBRATION  /  406 SHARED ANCHORS", "KL RANK AGREEMENT")
    p.text(51, 131, "A control that moves with the signal", 43, INK, SERIF)

    def pos(value):
        return 265 + (value + 0.045) * 3520

    for tick in (-0.04, 0, 0.04, 0.08, 0.12, 0.16):
        x = pos(tick)
        p.text(x, 200, f"{tick:.2f}".replace("-", "−"), 21, SLATE, MONO, anchor="middle")
        p.line(x, 215, x, 383, SLATE if tick == 0 else GRAY, 1.4, "5,4" if tick else "none")
    for name, label, y, tint in [
        ("matched", "Matched", 260, TEAL),
        ("random_direction", "Random axis", 350, RUST),
    ]:
        a, b = [f["paired"][key][name] for key in ("before", "after")]
        x, xx = pos(a), pos(b)
        p.text(51, y + 8, label, 26, INK, SANS, 700)
        p.line(x, y, xx, y, tint, 4)
        p.dot(x, y, 10, MILK, tint, 4)
        p.dot(xx, y, 11, tint)
        p.text(x, y - 23, signed(a, 3), 22, tint, MONO, 700, anchor="middle")
        p.text(xx + 22, y + 8, signed(b, 3), 23, tint, MONO, 700)
    p.dot(263, 432, 9, MILK, SLATE, 3)
    p.text(287, 440, "One shared strength", 23, SLATE)
    p.dot(641, 432, 10, SLATE)
    p.text(665, 440, "Separate strengths", 23, SLATE)
    return p.svg()


def retrieval():
    p = Canvas(
        748,
        "Finding a counterpart on held-out prompts",
        "The intended partner is the only top-scoring candidate on 15 of 16 "
        "Gemma half-dose rows, and on just one of 16 Gemma to Llama rows. "
        "All tied winners are marked.",
    )
    p.header("IDENTITY  /  16 FACTORS", "HELD-OUT CKA  ·  EACH ROW IS A SEARCH")
    data = features.retrieval_rows()
    summary = features.retrieval()
    for start, name, label in [
        (92, "withinA_half", "Gemma at half strength"),
        (692, "crossmodel", "Llama counterparts"),
    ]:
        grid = data[name]
        ids = sorted(grid)
        center = start + 208
        p.text(center, 133, label, 36, INK, SERIF, anchor="middle")
        for i, key in enumerate(ids):
            winners = grid[key]["winners"]
            for j, other in enumerate(ids):
                x = start + j * 26
                y = 168 + i * 26
                winner = other in winners
                if i == j:
                    p.rect(x, y, 23, 23, INK, 2)
                    p.rect(x + 2.5, y + 2.5, 18, 18, MILK, 1)
                else:
                    p.rect(x, y, 23, 23, "#e3e5df", 2)
                if winner:
                    p.dot(x + 11.5, y + 11.5, 7.25, TEAL if i == j else RUST)
        n = summary[name]
        p.text(
            center,
            633,
            f"{n['unique']} / {n['n']} unique hits",
            28,
            INK,
            MONO,
            700,
            anchor="middle",
        )
    p.line(602, 100, 602, 646, GRAY, 1.2)
    p.line(50, 669, 1150, 669, GRAY, 1.2)
    p.rect(66, 698, 22, 22, INK, 2)
    p.rect(69, 701, 16, 16, MILK, 1)
    p.text(103, 717, "Intended pair", 23, INK)
    p.dot(379, 709, 9, TEAL)
    p.text(404, 717, "Intended winner", 23, INK)
    p.dot(706, 709, 9, RUST)
    p.text(731, 717, "Other winner   (ties shown)", 23, INK)
    return p.svg()


def factors():
    paired = sorted(features.factor_comparisons(), key=lambda v: v["gap"])
    count = sum(d["gap"] > 0 for d in paired)
    p = Canvas(
        578,
        "Which intervention gets a higher correlation?",
        f"Matched minus random direction on each of {len(paired)} factors. "
        f"The matched intervention wins on {count} factors. The random direction wins on the others.",
    )
    p.header("IDENTITY  /  LOGIT CHANGES", "FIRST HELD-OUT CORRELATION")
    p.text(50, 135, f"Matched beats random in {count} of {len(paired)} comparisons", 42, INK, SERIF)

    def height(gap):
        return 302 - 4175 * gap

    for tick in (-0.03, -0.02, -0.01, 0, 0.01, 0.02, 0.03):
        y = height(tick)
        p.line(146, y, 1146, y, SLATE if not tick else GRAY, 2.4 if not tick else 1)
        p.text(126, y + 7, signed(tick) if tick else "0", 20, SLATE, MONO, anchor="end")
    for i, d in enumerate(paired):
        x = 175 + i * 62.5
        y = height(d["gap"])
        color = TEAL if d["gap"] > 0 else RUST
        p.line(x, height(0), x, y, color, 5)
        p.dot(x, y, 9, color)
        p.text(x, 479, d["factor"], 21, INK, MONO, anchor="middle")
    p.text(50, 480, "ID", 20, SLATE, MONO, 700)
    p.rect(51, 524, 15, 15, RUST)
    p.text(81, 540, "Random higher", 23, RUST, SANS, 700)
    p.rect(334, 524, 15, 15, TEAL)
    p.text(364, 540, "Matched higher", 23, TEAL, SANS, 700)
    p.text(1148, 540, "Sorted by paired difference", 23, SLATE, anchor="end")
    return p.svg()


def paired():
    a = attention.summary(attention.cases())
    p = Canvas(
        590,
        "Success by word group",
        "Teal shows the calibrated two-head rule and orange the seven controls "
        "pooled within each group. Seven groups favor the rule and nine favor controls.",
    )
    p.header("TWO HEADS  /  ALL 16 GROUPS", "SUCCESS RATE  ·  T > 0.10")
    p.dot(68, 126, 11, TEAL)
    p.text(92, 136, f"Calibrated    {a['main']['rate']:.2%}", 29, TEAL, SANS, 700)
    p.rect(499, 115, 22, 22, RUST)
    p.text(538, 136, f"Rotations    {a['main']['rotation_rate']:.2%}", 29, RUST, SANS, 700)

    def y(r):
        return 462 - 270 * r

    for pct in (0, 0.25, 0.5, 0.75, 1):
        p.text(106, y(pct) + 7, f"{pct:.0%}", 21, SLATE, MONO, anchor="end")
        p.line(125, y(pct), 1144, y(pct), GRAY, 1.5)
    for i, g in enumerate(a["groups"]):
        x = 154 + i * 64
        y1, y2 = y(g["rate"]), y(g["rotation_rate"])
        p.line(x - 6, y1, x + 6, y2, "#84919b", 3)
        p.dot(x - 6, y1, 10, TEAL, MILK, 2)
        p.rect(x - 4, y2 - 10, 20, 20, MILK)
        p.rect(x - 2, y2 - 8, 16, 16, RUST)
        p.text(x, 505, f"{i:02d}", 21, INK, MONO, 700, anchor="middle")
    p.text(
        635,
        557,
        "Word group    /    12 lists and 84 paired control scores per group",
        23,
        SLATE,
        anchor="middle",
    )
    return p.svg()


def six():
    from replay.matched import cases

    m = cases()[68]
    t = m["t"]
    p = Canvas(
        608,
        "The six readings on list 68",
        "Two new points on the first background reproduce the step size on "
        "the second. At the positive endpoint A changes its B/D preference.",
    )
    p.header("ONE HEAD  /  CASE 068", "SIGNED CHANGE IN ATTENTION")
    p.text(52, 136, "Same step, different background", 43, INK, SERIF)
    mid, span = 700, 378

    def xpos(v):
        return mid + v * span

    for i, (label, mag, color, note) in enumerate(
        (
            ("H", 1, SLATE, "Original pair"),
            ("K", t, TEAL, "Two added points"),
            ("L", t, RUST, "Original pair"),
        )
    ):
        y = 238 + 127 * i
        p.text(52, y + 8, label, 41, color, SERIF, 700)
        p.text(109, y + 6, note, 21, color, SANS, 700)
        for sign in (-1, 1):
            x = xpos(mag * sign)
            if i == 1:
                p.line(x, y + 15, x, y + 66, SLATE, 1.7, "4 6")
            p.text(x, y - 28, label + ("−" if sign < 0 else "+"), 26, color, SANS, 700, "middle")
        p.line(xpos(-1), y, xpos(1), y, GRAY, 2)
        p.line(xpos(-mag), y, xpos(mag), y, color, 5)
        p.line(mid, y - 11, mid, y + 11, color, 2)
        for sign in (-1, 1):
            p.dot(xpos(sign * mag), y, 11, color)
        if i == 0:
            p.text(mid, y - 30, "Full change", 24, SLATE, anchor="middle")
        else:
            value = m["values"]["live"][2 * i + 1][0]
            p.text(mid, y - 30, f"{t:.1%} of H", 24, color, anchor="middle")
            p.rect(xpos(mag) + 20, y - 21, 129, 40, MILK)
            p.text(xpos(mag) + 28, y + 8, signed(value, 3), 25, color, MONO, 700)
    p.line(52, 541, 1148, 541)
    p.text(
        52,
        581,
        "Numbers at K+ and L+ show the live B−D score for question A. Positive favors B.",
        24,
        INK,
    )
    return p.svg()


def allocation():
    i = 68
    example = support.allocations()[i]
    p = Canvas(
        712,
        "The same step starts from two different attention patterns",
        "Case 68, layer 3 head 1. At first A puts over 93 percent on D and C puts "
        "almost 60 percent on B. At the new centers B and D are balanced. The "
        "signed edit then moves 11.02 percent of attention from D to B for each query.",
    )
    p.header("TWO HEADS  /  CASE 068", "LAYER 3  ·  HEAD 1 SHOWN")
    p.text(50, 134, "What changes before the step?", 48, INK, SERIF, spacing=-1)
    x0, span = 275, 553
    for x, name, color in (
        (x0, "B position", TEAL),
        (445, "D position", RUST),
        (615, "Other positions", GRAY),
    ):
        p.rect(x, 169, 17, 17, color, 2)
        p.text(x + 27, 186, name, 22)
    for x, label, color in ((987, "B", TEAL), (1144, "D", RUST)):
        p.text(x, 186, label, 24, color, MONO, 700, anchor="end")
    for q, y in [("A", 233), ("C", 451)]:
        values = example[q]["1"]
        p.text(50, y, "Ask " + q, 32, INK, SERIF)
        p.line(159, y - 8, 1150, y - 8)
        for k, (key, label) in enumerate(
            [("clean", "Original"), ("center", "Center"), ("edited", "Signed step")]
        ):
            cy = y + 27 + k * 48
            b, d = values[key]
            p.text(50, cy + 22, label, 25, SLATE)
            p.rect(x0, cy, span, 24, GRAY)
            p.rect(x0, cy, span * b, 24, TEAL)
            p.rect(x0 + span * b, cy, span * d, 24, RUST)
            for x, val, c in [(987, b, TEAL), (1144, d, RUST)]:
                shown = f"{val:.6%}" if val < 1e-5 else f"{val:.2%}"
                p.text(x, cy + 21, shown, 23, c, MONO, 700, anchor="end")
    p.line(50, 637, 1150, 637)
    vals = example["A"]["1"]
    change = 100 * (vals["edited"][0] - vals["center"][0])
    p.text(
        50,
        682,
        f"From each center, the same {change:.2f} percentage points move from D to B.",
        27,
        INK,
    )
    return p.svg()


def centers():
    cases = attention.cases()
    a = attention.summary(cases)
    p = Canvas(
        594,
        "What happened to each answer?",
        "Each row follows one word group. The original model picks the correct "
        "candidate on 378 questions. Equalizing the answer slots leaves 207 correct. "
        "The binding-signed edit recovers four and loses two, ending at 209.",
    )
    p.header("TWO HEADS  /  384 QUESTIONS", "CORRECT WITHIN THE B/D PAIR")
    starts = (50, 431, 812)
    for k, (arm, label) in enumerate(
        (("clean", "Original"), ("center", "Edited center"), ("edited", "Signed step"))
    ):
        x = starts[k]
        p.text(x, 131, label, 35, INK, SERIF)
        p.text(x + 335, 131, a[arm]["correct"], 35, TEAL, MONO, 700, "end")
        for i, c in enumerate(cases):
            for j, ok in enumerate(c["behavior"][arm]["choices"]):
                cx = x + 6 + (i % 12) * 29 + j * 9
                cy = 179 + (i // 12) * 16
                if ok:
                    p.dot(cx, cy, 4.0, TEAL)
                else:
                    p.rect(cx - 3.5, cy - 3.5, 7, 7, "#adb9be", 0.8)
                if k == 2 and ok != c["behavior"]["center"]["choices"][j]:
                    p.dot(cx, cy, 6.5, "none", RUST, 2.1)
        if k:
            x -= 23
            p.line(x, 104, x, 429, GRAY, 1.4)
    p.line(50, 454, 1150, 454)
    p.dot(59, 493, 6, TEAL)
    p.text(79, 501, "Correct", 23, INK)
    p.rect(247, 487, 12, 12, "#adb9be", 1)
    p.text(274, 501, "Incorrect", 23, INK)
    p.dot(475, 493, 8, "none", RUST, 3)
    p.text(496, 501, "Changed on the signed step", 23, INK)
    change = a["transitions"]["center_to_edited"]
    p.text(1149, 501, f"+{change['gained']}   /   −{change['lost']}", 24, RUST, MONO, 700, "end")
    p.text(
        50,
        554,
        "Each row is a word group. Read across in pairs, one question for A and one for C.",
        24,
        SLATE,
    )
    return p.svg()


def check_or_write(check=False):
    figures = {
        "cover": cover,
        "context": comparison,
        "calibration": scalar,
        "factors": factors,
        "retrieval": retrieval,
        "groups": paired,
        "center": centers,
        "allocation": allocation,
        "six-readings": six,
    }
    for name, build in figures.items():
        path = DEST / (name + ".svg")
        svg = build()
        if check:
            if not path.is_file() or path.read_bytes() != svg.encode("utf-8"):
                raise ValueError(f"Stale or missing figure {path.name}")
        else:
            path.write_bytes(svg.encode("utf-8"))
        print(("Checked " if check else "Wrote ") + path.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare with existing SVG files")
    check_or_write(parser.parse_args().check)
