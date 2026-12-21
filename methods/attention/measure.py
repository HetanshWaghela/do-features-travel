"""Each prefix is calibrated and sealed before scoring any changed L outputs."""

import itertools
import json

import numpy as np

from .intervene import Case, collect_errors, half, response
from .rules import (
    EYES,
    HEADS,
    POLICIES,
    ROTS,
    R,
    V,
    dimensions,
    mixed,
    orient,
    rotated,
    second,
    strategy,
)
from .storage import require, save, sha


def calibrate(c, frozen=None):
    geom = dimensions(c.W, c.neutrals)
    if frozen is None:
        planes, control = rotated(c.W, c.neutrals, c.readrows, c.p)
        c.check("plane", control["rotation_error"])
    else:
        # The rotated physical directions and coefficients are frozen in the primary pass.
        planes = {name: np.array(frozen["planes"][name], dtype=c.dt) for name in ROTS}
    c.singles(0)
    tmp = {"E0": c.neutrals[0]}
    for i, u in enumerate(EYES):
        c.put(tmp, "Eaxis" + str(i), 0, u)
    c.put(tmp, "direct0", 0, V)
    c.evaluate("E", tmp)
    tmp = {}
    for name, plane in planes.items():
        for i, u in enumerate(EYES):
            c.put(tmp, name + "axis" + str(i), 0, u, plane)
    c.evaluate("E_rotations", tmp)
    g0 = half(c.data, "direct0")[:, 1]
    v1 = second(g0) if frozen is None else np.asarray(frozen["v1"])
    tmp = {}
    c.put(tmp, "direct1", 0, v1)
    c.evaluate("E_second", tmp)
    if frozen is not None:
        return frozen, planes
    g1 = half(c.data, "direct1")[:, 1]
    fx = orient(V, g0)[0]
    direct, mode = mixed(g0, g1, v1)
    G = response(c.data, "Eaxis")
    N = c.native_matrix()
    valid = bool(c.okmass and c.x.min() > 0)
    strategies = {
        "proposed": strategy(G, c.W, geom, valid),
        "native": strategy(N, c.W, geom, valid and c.d[c.early].min() > 0),
    }
    for name, u in (("fixed", fx), ("direct", direct)):
        # Box coordinates may still give a usable contrast if one axis vanishes.
        ok = np.linalg.norm(u @ c.W) > 0 and c.okmass
        strategies[name] = dict(
            u=(u if ok else np.zeros(2)).tolist(), reason="" if ok else "zero/invalid edit"
        )
    for name, plane in planes.items():
        strategies[name] = strategy(
            response(c.data, name + "axis"), plane, dimensions(plane, c.neutrals), valid
        )
    lengths = {
        k: float(np.linalg.norm(s["u"] @ (planes[k] if k in planes else c.W)))
        for k, s in strategies.items()
    }
    keys = ["fixed", "proposed", "direct"]
    cap = min((lengths[k] for k in keys if lengths[k] > 0), default=0.0)
    scaled = {
        k: (np.array(strategies[k]["u"]) * (cap / lengths[k] if lengths[k] > 0 else 0.0)).tolist()
        for k in keys
    }
    require(
        set(strategies) == set(POLICIES)
        and all(max(map(abs, v["u"])) <= 1.0 + 1e-12 for v in strategies.values()),
        "selection",
    )
    require(
        set(c.data)
        == set(
            ["stock", "E0", "E.mirror1", "E.mirror3", "E.donors"]
            + [
                x + y
                for x in ["Eaxis0", "Eaxis1", "direct0", "direct1"]
                + [n + "axis" + str(i) for i in range(2) for n in ROTS]
                for y in ("+", "-")
            ]
        ),
        "E boundary",
    )
    plan = dict(
        prefix=c.p,
        geometry=geom,
        control=control,
        strategies=strategies,
        lengths=lengths,
        matched=scaled,
        matchlength=cap,
        v1=v1.tolist(),
        direct_mode=mode,
        high=int(c.d[1, 0] > c.d[0, 0]),
        planes={k: v.tolist() for k, v in planes.items()},
        available=sorted(c.data),
    )
    return plan, planes


def evaluate(c, plan, planes):
    tmp = {"L0": c.neutrals[1]}
    c.put(tmp, "ref", 1, R)
    for name in POLICIES:
        c.put(tmp, name, 1, plan["strategies"][name]["u"], planes.get(name))
    c.evaluate("held", tmp)
    c.singles(1)
    onevalid = c.one(plan)
    tmp = {}
    for i in range(2):
        c.put(tmp, "Laxis" + str(i), 1, EYES[i])
    c.put(tmp, "halfRef", 1, 0.5 * R)
    actual = np.array(plan["strategies"]["proposed"]["u"])
    c.put(tmp, "halfProp", 1, 0.5 * actual)
    for name, u in plan["matched"].items():
        c.put(tmp, "matched" + name, 1, u)
    c.evaluate("diagnostics", tmp)
    last_norm = c.nulls()
    c.compare_full(np.asarray(actual, dtype=c.dt), "proposed+")
    v = {h: float(np.linalg.norm(c.net.blocks[3].difference(c.tr, h, c.i, c.j))) for h in HEADS}
    require(
        c.count
        == {
            "single_E": 6,
            "E": 14,
            "E_rotations": 56,
            "E_second": 4,
            "held": 50,
            "single_L": 6,
            "one": 20,
            "match": 4,
            "diagnostics": 28,
            "duplicate": 4,
            "last": 4,
        },
        c.count,
    )
    require(sum(c.count.values()) == 196 and len(c.data) == 99, "state accounting")
    return dict(
        spec=c.spec,
        rows=c.orig.tolist(),
        mass=c.m.tolist(),
        slot=c.slot.tolist(),
        x=c.x.tolist(),
        W=c.W.tolist(),
        centers=c.neutrals.tolist(),
        native_residual=c.tr["z"].tolist(),
        readrows=c.readrows.tolist(),
        value_norm=v,
        last_norm=last_norm,
        common_scale=c.denom,
        onevalid=onevalid,
        checks=c.errors,
        counts=c.count,
        records=c.data,
    )


def repeat_diff(a, b):
    da, db = a["records"], b["records"]
    require(set(da) == set(db), "same precision record IDs")
    pairs = [(key, key[:-1] + "-") for key in da if key.endswith("+")]
    pairs.extend(
        (f"one{h}{i}", f"one{h}{j}") for i, j in itertools.combinations(range(4), 2) for h in HEADS
    )
    return collect_errors(da, db, pairs)


def prefix(m64, m32, spec, folder, repeat):
    key = "%03d" % spec["index"]
    c = Case(m64, spec)
    plan, planes = calibrate(c)
    seal = folder / (key + ".choices.json")
    save(seal, plan)
    # Only the serialized choices can be used for the held condition.
    plan = json.loads(seal.read_text())
    paired = evaluate(c, plan, {k: np.asarray(v) for k, v in plan["planes"].items()})
    paired["plan_hash"] = sha(seal)
    save(folder / (key + ".outcomes.json"), paired)
    repeat_max = 0.0
    if repeat:
        f = Case(m32, spec)
        same, planes = calibrate(f, plan)
        smaller = evaluate(f, same, planes)
        smaller["plan_hash"] = paired["plan_hash"]
        smaller["diff"] = repeat_diff(paired, smaller)
        repeat_max = smaller["diff"]["max"]
        save(folder / (key + ".float32.json"), smaller)
        require(repeat_max <= 0.01, ("precision", spec["index"], repeat_max))
    return repeat_max
