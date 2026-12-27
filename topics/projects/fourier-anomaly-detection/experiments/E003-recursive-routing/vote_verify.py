"""Independent vote-bank receipts, R71 identity and paired R19 evidence checks."""
from collections import Counter, defaultdict

import numpy as np

from arm_checks import EVIDENCE, VISUAL, eq_or_fail, same
from control import R, get, put, sha
import direction_verify as dv
from online_equivalence import witnesses
from paired import label
from route_arms import row_signature
from runio import product, rows
from study import path_for, select_paths
from verify_run import readlines
from vote_router import ALL, ANCHOR, ARMS, BUDGET, CHECK, CONTROL, INPUTS, PARENT, RULE, WIDTH, validate


RANDOM = "r71_random"
EXTRA = ("positions_sha", "subset_bytes")
COMPARE = tuple(k for k in dv.DETAIL if k not in ("short_ids", "method"))


def metadata(products):
    books = [get(path_for(tag, "out/orders.json")) for tag in INPUTS]
    assert all(book.keys() == books[0].keys() and len(book) == 27 for book in books)
    assert sum(v["n"] for v in books[-1].values()) == 844
    result = {}
    for p in sorted(products):
        path = R/"bank"/p/"verified.json"
        bank = get(path)
        assert bank["product"] == p and len(bank["refs"]) == (12 if p == "MVTec/toothbrush" else 32)
        ids = [x["id"] for x in bank["refs"]]
        methods = validate(ids, sha(path), bank["fields"]["merger"]["sha"], *(b[p] for b in books))
        result[p] = {k: {i: v for i, v in entry.items() if i != "positions"} for k, entry in methods.items()}
    return result


def check(group, ref, identity, random, methods):
    assert list(group) in (ALL, ARMS)
    assert (ref["arm"], identity["arm"], random["arm"]) == (PARENT, ANCHOR, RANDOM)
    low = ref["branch"] == "L"
    assert ref["branch"] in ("L", "H") and ref["action"] == ("X_RO_2_FO" if low else "j12_joint")
    assert ref["k"] == ref["steps"] == 192
    original = row_signature(np.asarray(ref["order"], dtype=np.int64))
    for old in (identity, random):
        same(old, ref, (*VISUAL, *dv.COMMON))
        assert old["original_sha"] == original
        if not low:
            same(old, ref, EVIDENCE)
    if low:
        same(identity, random, ("full_nn", "full_fallback"))
        assert identity["short_ids"] == methods["identity"]["short_ids"]
        assert identity["subset_sha"] == methods["identity"]["merger_sha"]
    if CHECK in group:
        same(group[CHECK], identity, (*VISUAL, *EVIDENCE, *dv.COMMON, "original_sha"))
        if low:
            same(group[CHECK], identity, dv.DETAIL)
    for arm, row in group.items():
        assert row["arm"] == arm and row["original_sha"] == original
        same(row, ref, dv.COMMON)
        for other in (ref, identity, random, *group.values()):
            eq_or_fail(row, other)
        if not low:
            same(row, ref, EVIDENCE)
            assert not any(k in row for k in (*dv.DETAIL, *EXTRA))
            continue
        assert row["method"] == RULE[arm] and ("short_ids" in row) == (arm == CHECK)
        entry = methods[RULE[arm]]
        assert row["positions_sha"] == entry["positions_sha"]
        assert row["subset_sha"] == entry["merger_sha"] and row["subset_bytes"] == entry["raw_bytes"] == BUDGET*WIDTH*2
        same(row, identity, ("full_nn", "full_fallback"))
        assert type(row["fallback"]) is int and 0 <= row["fallback"] <= 576
        for key in ("full_nn", "short_nn", "original_nn", "residual_sha"):
            assert len(row[key]) == 64 and bytes.fromhex(row[key]).hex() == row[key]
        dv.diagnostics(row["diagnostic"], ref, row)
        for other in group.values():
            if row["positions_sha"] == other["positions_sha"]:
                same(row, other, COMPARE)
        for other in (identity, random, *group.values()):
            if row["residual_sha"] == other["residual_sha"]:
                same(row, other, EVIDENCE)
        if row["original_nn"] == row["full_nn"]:
            assert row["diagnostic"]["all_rank"] == 576
            same(row, ref, EVIDENCE)
    return low


def counts(row, ref, identity, random, random_rows):
    c = dv.counts(row, ref, random)
    if ref["branch"] == "L":
        d = row["diagnostic"]
        c.update(none_ten=d["overlap_hist"][0], all_ten=d["all_same"],
                 identity_set_changed=int(row["selected"] != identity["selected"]),
                 identity_shared=len(set(row["selected"]) & set(identity["selected"])),
                 random_rows_set_changed=int(row["selected"] != random_rows["selected"]),
                 random_rows_shared=len(set(row["selected"]) & set(random_rows["selected"])))
    return c


def audit(root, f):
    cfg = f["config"]
    batch = cfg["samples"][0]
    control = CONTROL[batch]
    assert cfg["extension"] == "vote_router" and cfg["k"] == 192 and not cfg["write_cache"]
    assert cfg["arms"] == (ALL if cfg["audit"] else ARMS)
    assert {"R01", "R19", control} <= set(cfg["requires"]) and set(INPUTS) <= f["cpu"].keys()
    assert cfg["audit"] == (batch != "A") == (not cfg.get("cache_run")) == (not cfg.get("reuse_index"))
    if not cfg["audit"]:
        idx = cfg["reuse_index"]
        assert idx["tag"] == "D01x" and "D01x" in f["cpu"]
        assert cfg["cache_run"] == idx["source"] and idx["source"] in f["parent_run_ids"]
    for tag in INPUTS:
        path = path_for(tag, "out/orders.json")
        assert f["assets"][str(path)] == sha(path) and f["cpu"][tag]["run_id"] == path.parent.parent.name
    data = {r["id"]: r for r in rows(cfg["samples"])}
    n = len(data)
    assert n == {"smoke": 6, "regression": 72, "A": 12221}[batch]
    methods = metadata({product(r) for r in data.values()})
    sources = witnesses(f, data, {"R19": [PARENT], control: [ANCHOR, RANDOM]})
    earlier = {}
    if cfg["repeat_parent"]:
        assert cfg["repeat_parent"] in cfg["requires"]
        for file in select_paths([cfg["repeat_parent"]]):
            for r in readlines(file):
                if r["arm"] in cfg["arms"]:
                    key = r["id"], r["arm"]
                    assert key not in earlier and key[0] in data
                    earlier[key] = r
    repeats = len(earlier)
    assert repeats == len(cfg["arms"]) * {6: 0, 72: 6, 12221: 72}[n]
    by_product, by_size, by_dataset = (defaultdict(Counter) for _ in range(3))
    lows = 0
    for path in sorted(root.glob("attempt-001/*/predictions.jsonl")):
        stream = iter(readlines(path))
        for first in stream:
            sid = first["id"]
            item = data[sid]
            group = {}
            for i, a in enumerate(cfg["arms"]):
                row = first if not i else next(stream)
                assert (row["id"], row["arm"], row["sha256"]) == (sid, a, item["sha256"])
                assert row["role"] == item["role"] and (not cfg["audit"] or row["readout_arm"] == a)
                if (sid, a) in earlier:
                    old = earlier.pop((sid, a))
                    same(row, old, (set(row) | set(old))-{"readout_arm"})
                group[a] = row
            basis = sources.pop(sid)
            ref, identity, random = basis[PARENT], basis[ANCHOR], basis[RANDOM]
            lows += int(check(group, ref, identity, random, methods[product(item)]))
            ds, prod, role = item["dataset"], item["product"], item["role"]
            size = label(item) if role == "A" else "calibration"
            for a in ARMS:
                c = counts(group[a], ref, identity, random, group[ARMS[0]])
                by_product[ds, prod, role, a].update(c)
                by_size[ds, prod, role, size, a].update(c)
                by_dataset[ds, role, size, a].update(c)
    assert not earlier and not sources
    assert sum(c["images"] for c in by_size.values()) == len(ARMS)*n
    assert sum(c["low"] for c in by_product.values()) == len(ARMS)*lows
    if not cfg["audit"]:
        assert lows == 9299 and len(methods) == 27
    out = root/"arm_checks.json"
    put(out, dict(images=n, low=lows, repeated=repeats, methods=methods, control=control,
                  summary=[dict(dataset=d, role=r, size=s, arm=a, **dv.rates(c))
                           for (d, r, s, a), c in sorted(by_dataset.items())],
                  products=[dict(dataset=d, product=p, role=r, arm=a, **dv.rates(c))
                            for (d, p, r, a), c in sorted(by_product.items())],
                  strata=[dict(dataset=d, product=p, role=r, size=s, arm=a, **dv.rates(c))
                          for (d, p, r, s, a), c in sorted(by_size.items())]))
    return dict(arm_rows=n*len(cfg["arms"]), arm_checks=sha(out), repeated=repeats, low=lows,
                parent_controls=n, identity_controls=n if cfg["audit"] else 0, high_identical=n-lows,
                products_checked=len(methods))
