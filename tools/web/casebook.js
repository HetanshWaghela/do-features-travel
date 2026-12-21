"use strict";

const { cases, blocks, pairs, retrieval } = JSON.parse(document.getElementById("data").textContent);
const el = id => document.getElementById(id);
const put = (id, text) => { el(id).textContent = text; };
const pad = (id, width = 3) => String(id).padStart(width, "0");
const signed = (n, d = 3) => (n < 0 ? "−" : "+") + Math.abs(n).toFixed(d);
const options = (id, items) => el(id).replaceChildren(...items.map(([text, value]) => new Option(text, value)));
const node = (name, text = "") => {
  const element = document.createElement(name);
  element.textContent = text;
  return element;
};

const comparisons = [
  ["crossmodel", "Llama partners",
    "Start with a Gemma factor. Search among the Llama interventions. Then try the same factor against Gemma at half strength."],
  ["withinA_half", "Gemma at half strength",
    "Compare the same Gemma factors at two strengths. Can each one find its own half-strength response?"],
  ["withinB_half", "Llama at half strength",
    "Compare Llama factors at two strengths. Pair 360 has no recorded half-strength view. The search uses the remaining 15."],
  ["crossmodel_conditional_rank8", "Llama after projection",
    "Exploratory check. Remove eight components learned from random-direction responses on the training prompts, then try the cross-model search again."]
];

function drawFeature() {
  const record = pairs[el("pair").value];
  const id = record.factor;
  const key = el("family").value;
  const row = record.comparisons[key];
  const study = retrieval[key];
  const body = el("candidates").tBodies[0];
  body.replaceChildren();
  put("pairTitle", "Pair " + id);
  put("familyNote", comparisons.find(c => c[0] === key)[2]);
  el("candidates").hidden = !row;
  if (!row) {
    put("pairRank", "Unavailable");
    put("winner", "This pair has no Llama half-strength measurement. Choose another comparison or pair.");
  } else {
    const ranking = Object.entries(row.scores)
      .map(([i, value]) => [Number(i), value])
      .sort((a, b) => b[1] - a[1] || a[0] - b[0]);
    const best = ranking[0][1];
    put("pairRank", (row.tied > 1 ? "Tied at " : "Rank ") + row.rank + " of " + study.n);
    const leaders = row.winners.join(" and ");
    put("winner", row.rank === 1 && row.tied === 1
      ? "The intended partner scores highest."
      : row.rank === 1
        ? "Pairs " + leaders + " tie for first. The intended partner shares the top spot."
        : (row.winners.length > 1 ? "Pairs " + leaders + " tie for first." : "Pair " + leaders + " scores highest.") +
          " The intended partner is " + id + ".");
    for (const [candidate, value] of ranking) {
      const tr = body.insertRow();
      const intended = candidate === id;
      const winner = row.winners.includes(candidate);
      tr.className = intended ? "intended" : winner ? "best" : "";
      const th = node("th", candidate);
      th.scope = "row";
      if (intended || winner) {
        const label = intended ? "Intended" : row.winners.length > 1 ? "Tied" : "Top";
        th.append(node("span", label));
      }
      tr.append(th);
      const rail = tr.insertCell();
      rail.setAttribute("aria-hidden", "true");
      const mark = node("i");
      mark.style.width = (best ? 100 * value / best : 0) + "%";
      rail.append(mark);
      const number = tr.insertCell();
      number.textContent = value.toFixed(5);
      number.title = String(value);
    }
  }
  put("winRate", "Across this comparison, the intended partner wins outright in " +
    study.unique + " of " + study.n + " searches. " +
    (study.top === study.unique ? "Counting ties gives the same result."
      : "Counting ties for first raises that to " + study.top + "."));
  put("cca", "For pair " + id + " the leading held-out correlation between Gemma and Llama is " +
    record.cca.matched.toFixed(4) + ". Replacing the Llama factor with a random direction gives " +
    record.cca.control.toFixed(4) + ".");
  put("command", "python3 -m replay feature " + id);
}

const subsets = [
  ["All lists", () => true],
  ["Two-head successes", item => item.score > 0.1],
  ["Correction fails", item => item.joint.six > 0.1],
  ["Needs all six", item => item.joint.six > 0.1 &&
    Math.max(item.joint.plus, item.joint.minus) <= 0.1],
  ["Failure and B/D flip", item => item.joint.six > 0.1 && item.flips > 0],
  ["One-turn curve fails", item => item.joint.shape > 0.1]
];
let query = 0;
let head = 1;
let scale = "live";
let highlight = "own";
let subset = cases;

function exclusive(ids, choose) {
  ids.forEach((id, index) => {
    el(id).onclick = () => {
      for (const button of ids) el(button).setAttribute("aria-pressed", String(button === id));
      choose(id, index);
    };
  });
}

function chooseList() {
  const previous = el("case").value === "" ? 68 : Number(el("case").value);
  subset = cases.filter(subsets[Number(el("subset").value)][1]);
  options("case", subset.map(c => ["Case " + pad(c.id), c.id]));
  if (subset.some(c => c.id === previous)) el("case").value = previous;
  drawCase();
}

function scoreBars(y) {
  const limit = Math.max(...y.flat().map(Math.abs));
  const labels = ["H−", "H+", "K−", "K+", "L−", "L+"];
  const marks = y.map((pair, i) => {
    const x = pair[query];
    const row = node("div");
    row.className = "scoreRow " + ["", "teal", "rust"][Math.floor(i / 2)];
    row.setAttribute("role", "row");
    const label = node("span", labels[i]);
    label.setAttribute("role", "rowheader");
    const rail = node("div");
    rail.className = "rail";
    rail.setAttribute("aria-hidden", "true");
    const bar = node("i");
    const width = limit ? 49 * Math.abs(x) / limit : 0;
    bar.style.left = (x < 0 ? 50 - width : 50) + "%";
    bar.style.width = width + "%";
    rail.append(bar);
    const value = node("strong", signed(x));
    value.setAttribute("role", "cell");
    value.title = x.toFixed(8);
    row.append(label, rail, value);
    return row;
  });
  el("bars").replaceChildren(...marks);
  const changes = ["negative", "positive"].flatMap((sign, i) => {
    const k = y[2+i][query], l = y[4+i][query];
    if (k*l >= 0) return [];
    return ["At the " + sign + " step, K favors " + (k > 0 ? "B" : "D") +
      " and L favors " + (l > 0 ? "B" : "D") + "."];
  });
  const note = changes.length ? changes.join(" ") : "Neither matched step reverses the B/D preference.";
  const diff = ((y[3][query] - y[2][query]) - (y[5][query] - y[4][query])) / 2;
  put("explain", note + " The difference in half-changes (K minus L) is " + signed(diff) + ".");
}

function drawCase() {
  const i = Number(el("case").value);
  const c = cases[i];
  const pos = el("case").selectedIndex;
  el("prev").disabled = pos === 0;
  el("next").disabled = pos === subset.length-1;
  put("mapKey", "Group " + pad(c.group, 2) + "   ·   " + subset.length + " lists selected");
  const ids = new Set(subset.map(x => x.id));
  for (const [idx,marker] of markers.entries()) {
    marker.disabled = !ids.has(idx);
    marker.setAttribute("aria-pressed", String(idx === i));
    marker.tabIndex = idx === i ? 0 : -1;
  }
  put("caseTitle", "Case " + pad(i));
  put("binding", c.binding ? "A → D   /   C → B" : "A → B   /   C → D");
  put("caseMeta", "Word group " + pad(c.group, 2) + ". " + (c.order ? "C" : "A") +
    " comes first. Filler length " + c.gap + ". K and L use " +
    (100 * c.ratio).toFixed(1) + "% of the H step.");
  scoreBars(c.values[scale]);
  const fails = c.joint.six > 0.1;
  const result = fails
    ? "Neither readout fits if each score can move by at most 0.10."
    : "At least one readout fits if each score can move by at most 0.10.";
  put("repair", result + " The smaller of the two required allowances is " +
    c.joint.six.toFixed(5) + ". This exploratory test cannot count the underlying features.");
  const body = el("distances").tBodies[0];
  body.replaceChildren();
  const tests = [["H and L only", ""], ["Add K−", "minus"], ["Add K+", "plus"],
    ["All six", "six"], ["One-turn, all six", "shape"]];
  for (const [name, key] of tests) {
    const row = body.insertRow();
    const heading = node("th", name);
    heading.scope = "row";
    row.append(heading);
    for (const readout of ["live", "fixed"]) {
      const amount = key ? c.errors[readout][key] : 0;
      row.insertCell().textContent = amount.toFixed(5);
    }
  }
  put("primary", "The calibrated margin is " + signed(c.score, 5) +
    (c.score > 0.1 ? ", above" : ", at or below") + " the required 0.10. " +
    c.rotations + " of 7 rotations pass on this same list. The comparison uses all 192 lists.");
  const target = c.binding === query ? "B" : "D";
  put("target", "For question " + "AC"[query] + " the target is " + target +
      ". These are ordinary scores for the separate two-head edit.");
  const scores = el("behavior").tBodies[0];
  const weights = el("allocation").tBodies[0];
  const trace = c.allocation["AC"[query]][head];
  scores.replaceChildren();
  weights.replaceChildren();
  for (const [key, name] of [["clean","Original"],["center","Center"],["edited","Signed step"]]) {
    const stage = c.behavior[key];
    const row = scores.insertRow();
    const label = node("th", name);
    label.scope = "row";
    row.append(label);
    row.insertCell().textContent = stage.choices[query] ? "Yes" : "No";
    row.insertCell().textContent = signed(stage.logp[query]);
    const att = weights.insertRow();
    att.append(label.cloneNode(true));
    for (const v of trace[key]) att.insertCell().textContent = (100 * v).toFixed(6) + "%";
  }
  const change = trace.edited[0] - trace.center[0];
  put("move", "Head " + head + " moves " + (100 * Math.abs(change)).toFixed(3) +
    " percentage points from " + (change > 0 ? "D to B" : "B to D") + " on the signed step.");
  put("command", "python3 -m replay case " + i);
}

const sourceName = {
  code: "Code", legal: "Court text", creative: "Creative writing",
  nlp: "NLP", math_science: "Math and science"
};

function drawBlock() {
  const i = Number(el("block").value);
  const b = blocks[i];
  put("blockTitle", "Block " + pad(i, 2));
  put("source", sourceName[b.source]);
  put("blockMeta", "Token IDs " + b.token.split("_").join(" / ") + ". " + b.n +
    " classes and three paired axes per fit. Each set contains evaluation contexts.");
  const table = el("matrix");
  table.replaceChildren();
  table.className = highlight;
  const header = table.createTHead().insertRow();
  for (let j = 0; j <= b.n; j++) {
    const th = node("th", j ? "Set " + j : "");
    th.scope = "col";
    header.append(th);
  }
  const body = table.createTBody();
  b.values.forEach((scores, r) => {
    const tr = body.insertRow();
    const label = node("th", "Fit " + (r+1));
    label.scope = "row";
    tr.append(label);
    scores.forEach((value, col) => {
      const selected = { own: r === col, reuse: r === b.fixed_row, away: r !== col }[highlight];
      const cell = tr.insertCell();
      cell.textContent = value.toFixed(4).replace("-", "−");
      cell.classList.toggle("selected", selected);
      if (selected) cell.setAttribute("aria-label", "Selected " + cell.textContent);
    });
  });
  const [choice, mean] = {
    own: ["Matching each set to its own fit", b.home],
    reuse: ["Reusing fit " + (b.fixed_row+1) + " everywhere", b.fixed],
    away: ["Using the mismatched cells", b.away]
  }[highlight];
  put("mean", choice + " gives a mean of " + mean.toFixed(5) + ".");
  put("lesson", "Relative to mismatches, matching changes agreement by " + signed(b.contrast, 5) +
    ". Relative to the strongest single row, the difference is " + signed(b.advantage, 5) + ".");
  put("command", "python3 -m replay block " + i);
}

function selectMarker(i, focus) {
  el("case").value = i;
  drawCase();
  if (focus) markers[i].focus();
}

const markers = cases.map(c => {
  const button = node("button");
  const success = c.score > 0.1;
  button.classList.toggle("success", success);
  button.title = "Group " + pad(c.group, 2) + ", case " + pad(c.id) +
    (success ? ", two-head success" : ", two-head test fails");
  button.setAttribute("aria-label", button.title);
  button.onclick = () => selectMarker(c.id, false);
  button.onkeydown = event => {
    const step = {ArrowLeft:-1, ArrowRight:1, ArrowUp:-12, ArrowDown:12}[event.key];
    if (!step) return;
    event.preventDefault();
    for (let i = c.id + step; i >= 0 && i < markers.length; i += step) {
      if (!markers[i].disabled) return selectMarker(i, true);
    }
  };
  return button;
});
el("groupMap").replaceChildren(...markers);

exclusive(["feat", "ctx", "att"], id => {
  el("features").hidden = id !== "feat";
  el("attention").hidden = id !== "att";
  el("context").hidden = id !== "ctx";
  if (id === "att") drawCase();
  else if (id === "ctx") drawBlock();
  else drawFeature();
});
exclusive(["firstHead", "thirdHead"], (_, i) => { head = i ? 3 : 1; drawCase(); });
exclusive(["askA", "askC"], (_, i) => { query = i; drawCase(); });
exclusive(["live", "fixed"], id => { scale = id; drawCase(); });
exclusive(["own", "reuse", "away"], id => { highlight = id; drawBlock(); });

options("subset", subsets.map(([label, test], i) => [label + " (" + cases.filter(test).length + ")", i]));
options("block", blocks.map((b, i) => [pad(i, 2) + "   " + b.token.replace("_", "/") + "   " + sourceName[b.source], i]));
options("pair", Object.keys(pairs).map(id => ["Pair " + id, id]));
el("pair").value = 40;
options("family", comparisons.map(([key, label]) => [label, key]));
el("pair").onchange = drawFeature;
el("family").onchange = drawFeature;
el("block").onchange = drawBlock;
el("subset").onchange = chooseList;
el("case").onchange = drawCase;
for (const [key, distance] of [["prev", -1], ["next", 1]]) {
  el(key).onclick = () => {
    el("case").selectedIndex += distance;
    drawCase();
  };
}
chooseList();
drawFeature();
