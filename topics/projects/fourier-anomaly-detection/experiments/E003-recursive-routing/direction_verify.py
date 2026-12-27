"""R71. Match R19 and R27, then aggregate only actual low-side neighbor diagnostics."""
from collections import Counter, defaultdict
import math

import numpy as np

from arm_checks import EVIDENCE, VISUAL, same, eq_or_fail
from control import R, get, put, sha
from direction_router import ANCHOR, ARMS, PARENT, RULE, CELLS, NN, validate
from online_equivalence import witnesses
from paired import label
from route_arms import row_signature
from runio import product, rows
from study import path_for, select_paths
from verify_run import readlines


COMMON = ("gate_arm", "branch", "action", "x", "steps", "signals", "maps_sha", "merger_sha", "gram_sha")
DETAIL = ("method", "short_ids", "subset_sha", "full_nn", "short_nn", "original_nn", "residual_sha",
          "full_fallback", "fallback", "diagnostic")
PARTS = ("kept", "removed", "added")


def metadata(products):
    prior, plan = (get(path_for(tag, "out/orders.json")) for tag in ("D01", "D71"))
    assert plan.keys() == prior.keys() and len(plan) == 27 and sum(v["n"] for v in plan.values()) == 844
    result = {}
    for p in sorted(products):
        path = R/"bank"/p/"verified.json"
        bank = get(path)
        assert bank["product"] == p
        ids = [x["id"] for x in bank["refs"]]
        validate(ids, sha(path), bank["fields"]["merger"]["sha"], prior[p], plan[p])
        result[p] = plan[p]["methods"]
    return result


def _bounds(d, cells):
    assert type(d["valid"]) is int and 0 <= d["valid"] <= cells
    assert math.isfinite(d["loss_sum"]) and 0 <= d["loss_sum"] <= 2*d["valid"]
    assert 0 <= d["first_same"] <= cells and d["first_same"] <= d["slots_same"] <= cells*NN


def diagnostics(d, a, b):
    before, after = set(a["selected"]), set(b["selected"])
    assert len(before) == len(after) == 192
    assert d["shared"] == len(before & after)
    _bounds(d, CELLS)
    assert 0 <= d["loss_max"] <= 2. and d["loss_sum"] <= d["loss_max"] * d["valid"] + 1.e-10
    assert d["loss_max"] <= d["loss_sum"] + 1.e-10
    assert d["first_same"] <= d["first_present"] <= CELLS
    assert d["first_same"] <= d["slots_rank"] <= d["slots_same"] <= d["slots_present"] <= CELLS*NN
    h = d["overlap_hist"]
    assert len(h) == NN+1 and all(type(v) is int and v >= 0 for v in h) and sum(h) == CELLS
    assert sum(j*v for j, v in enumerate(h)) == d["slots_same"]
    assert 0 <= d["all_rank"] <= d["all_same"] == h[-1] and d["all_rank"] <= d["first_same"]
    for key, cells in zip(PARTS, (before & after, before-after, after-before), strict=True):
        assert d[key]["cells"] == len(cells)
        _bounds(d[key], len(cells))
    for key in ("loss_sum", "valid", "slots_same", "first_same"):
        assert sum(d[p][key] for p in PARTS) <= d[key] + 1.e-10


def check(group, ref, random, methods):
    assert list(group) == ARMS and ref["arm"] == PARENT and random["arm"] == ANCHOR
    same(ref, random, (*VISUAL, *COMMON))
    low = ref["branch"] == "L"
    assert ref["branch"] in ("L", "H") and ref["action"] == ("X_RO_2_FO" if low else "j12_joint")
    assert ref["steps"] == ref["k"] == 192
    original = row_signature(np.asarray(ref["order"], dtype=np.int64))
    assert original == random["original_sha"]
    same(group[ARMS[0]], random, EVIDENCE)
    if not low:
        same(ref, random, EVIDENCE)
    for a, r in group.items():
        assert r["arm"] == a and r["original_sha"] == original
        same(r, ref, COMMON)
        for other in (ref, random, *group.values()):
            eq_or_fail(r, other)
        if not low:
            same(r, ref, EVIDENCE)
            assert not any(k in r for k in DETAIL)
            continue
        item = methods[RULE[a]]
        assert r["method"] == RULE[a] and r["short_ids"] == item["indices"]
        assert r["subset_sha"] == item["merger_sha"] and r["full_nn"] == random["full_nn"]
        for key in ("short_nn", "full_nn", "original_nn", "residual_sha"):
            assert len(r[key]) == 64 and bytes.fromhex(r[key]).hex() == r[key]
        for key in ("fallback", "full_fallback"):
            assert type(r[key]) is int and 0 <= r[key] <= CELLS
        same(r, group[ARMS[0]], ("full_fallback",))
        diagnostics(r["diagnostic"], ref, r)
        if a == ARMS[0]:
            same(r, random, ("short_ids", "short_nn", "residual_sha"))
        for other in group.values():
            if r["short_ids"] == other["short_ids"]:
                same(r, other, DETAIL[1:])
            if r["residual_sha"] == other["residual_sha"]:
                same(r, other, EVIDENCE)
        if r["original_nn"] == r["full_nn"]:
            assert r["diagnostic"]["all_rank"] == CELLS
            same(r, ref, EVIDENCE)
    return low


def counts(row, ref, random):
    low = ref["branch"] == "L"
    c = Counter(images=1, low=int(low), high=int(not low), primary=int(row["readout_arm"] == row["arm"]))
    if not low:
        return c
    d = row["diagnostic"]
    c.update(cells=CELLS, slots=CELLS*NN, selected=192, fallback=row["fallback"],
             full_fallback=row["full_fallback"], order_changed=int(row["order"] != ref["order"]),
             set_changed=int(row["selected"] != ref["selected"]),
             random_set_changed=int(row["selected"] != random["selected"]),
             random_shared=len(set(row["selected"]) & set(random["selected"])),
             **{k: d[k] for k in ("shared", "slots_present", "slots_same", "slots_rank", "first_same",
                                   "first_present", "all_rank", "all_same", "valid", "loss_sum")})
    for key in PARTS:
        c.update({key+"_"+k: v for k, v in d[key].items()})
    c.update({"hist_"+str(i): v for i, v in enumerate(d["overlap_hist"])})
    if ref["hit"] is not None:
        old, new, n = ref["hit"], row["hit"], ref["defect"]
        assert n == row["defect"] and 0 <= old <= n and 0 <= new <= n
        c.update(defects=1, hit_gain=int(new > old), hit_loss=int(new < old),
                 any_gain=int(old == 0 < new), any_loss=int(new == 0 < old),
                 all_gain=int(old < n == new), all_loss=int(new < n == old))
    return c


def rates(c):
    out = dict(c)
    for key, numerator, denominator in (
            ("retained", "slots_same", "slots"), ("available", "slots_present", "slots"),
            ("rank_match", "slots_rank", "slots"), ("first_match", "first_same", "cells"),
            ("direction_error", "loss_sum", "valid"), ("selection_retained", "shared", "selected"),
            ("set_change_rate", "set_changed", "low")):
        out[key] = c[numerator]/c[denominator] if c[denominator] else None
    return out


def audit(root, f):
    cfg = f["config"]
    assert cfg["extension"] == "direction_router" and cfg["arms"] == ARMS and cfg["k"] == 192
    assert not cfg["write_cache"] and cfg["audit"] == (not cfg.get("cache_run"))
    assert bool(cfg.get("reuse_index")) == (not cfg["audit"])
    assert {"R01", "R19", "R27"} <= set(cfg["requires"])
    assert {"D01", "D71"} <= f["cpu"].keys()
    for tag in ("D01", "D71"):
        path = path_for(tag, "out/orders.json")
        assert f["assets"][str(path)] == sha(path) and f["cpu"][tag]["run_id"] == path.parent.parent.name
    data = {r["id"]: r for r in rows(cfg["samples"])}
    assert len(data) == {"smoke": 6, "regression": 72, "A": 12221}[cfg["samples"][0]]
    assert cfg["audit"] == (len(data) != 12221)
    methods = metadata({product(r) for r in data.values()})
    sources = witnesses(f, data, {"R19": [PARENT], "R27": [ANCHOR]})
    earlier = {}
    if cfg["repeat_parent"]:
        assert cfg["repeat_parent"] in cfg["requires"]
        for file in select_paths([cfg["repeat_parent"]]):
            for r in readlines(file):
                key = r["id"], r["arm"]
                assert key not in earlier and key[1] in ARMS and key[0] in data
                earlier[key] = r
    repeats = len(earlier)
    assert repeats == len(ARMS) * {6: 0, 72: 6, 12221: 72}[len(data)]
    by_product, by_size, by_dataset = (defaultdict(Counter) for _ in range(3))
    lows = 0
    for path in sorted(root.glob("attempt-001/*/predictions.jsonl")):
        stream = iter(readlines(path))
        for first in stream:
            sid = first["id"]
            item = data[sid]
            group = {}
            for i, a in enumerate(ARMS):
                row = first if not i else next(stream)
                assert row["id"] == sid and row["arm"] == a and row["sha256"] == item["sha256"]
                assert row["role"] == item["role"] and (not cfg["audit"] or row["readout_arm"] == a)
                if (sid, a) in earlier:
                    old = earlier.pop((sid, a))
                    assert all(row[k] == old[k] for k in old.keys() | row.keys() if k != "readout_arm")
                group[a] = row
            basis = sources.pop(sid)
            ref, random = basis[PARENT], basis[ANCHOR]
            lows += int(check(group, ref, random, methods[product(item)]))
            ds, prod, role = item["dataset"], item["product"], item["role"]
            size = label(item) if role == "A" else "calibration"
            for a, row in group.items():
                c = counts(row, ref, random)
                by_product[ds, prod, role, a].update(c)
                by_size[ds, prod, role, size, a].update(c)
                by_dataset[ds, role, size, a].update(c)
    assert not earlier and not sources
    assert sum(c["images"] for c in by_size.values()) == len(ARMS)*len(data)
    assert sum(c["low"] for c in by_product.values()) == len(ARMS)*lows
    if not cfg["audit"]:
        assert lows == 9299 and len(methods) == 27
    out = root/"arm_checks.json"
    put(out, dict(images=len(data), low=lows, repeated=repeats, methods=methods,
                  summary=[dict(dataset=d, role=r, size=s, arm=a, **rates(c))
                           for (d, r, s, a), c in sorted(by_dataset.items())],
                  products=[dict(dataset=d, product=p, role=r, arm=a, **rates(c))
                            for (d, p, r, a), c in sorted(by_product.items())],
                  strata=[dict(dataset=d, product=p, role=r, size=s, arm=a, **rates(c))
                          for (d, p, r, s, a), c in sorted(by_size.items())]))
    return dict(arm_rows=len(ARMS)*len(data), arm_checks=sha(out), repeated=repeats, low=lows,
                parent_controls=len(data), random_controls=len(data), high_identical=len(data)-lows,
                products_checked=len(methods))
