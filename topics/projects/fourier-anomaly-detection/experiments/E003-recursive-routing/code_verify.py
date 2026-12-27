"""R79 audit. Bind physical code tables, the two mixed4 interventions and the LF/J parent."""
from collections import Counter, defaultdict

import numpy as np

from arm_checks import EVIDENCE, VISUAL, same, eq_or_fail
from code_router import (ALL, ANCHOR, ARMS, CHECK, CENTER, INDEX, MIXED4, PARENT, RAW4,
                         RULE, validate)
from control import R, get, put, sha
import direction_verify as dv
from online_equivalence import witnesses
from paired import label
from route_arms import row_signature
from runio import rows, product
from study import path_for, select_paths
from verify_run import readlines


LOW, MERGER = "X_RO_2_FO", "merger-only"
FULL = ("raw_sha", "full_nn", "full_residual_sha", "full_fallback")
CODES = ("packed_sha", "decoded_sha", "packed_bytes")
ONE = ("one_residual_sha", "one_order_sha", "one_fallback")
DETAIL = (*FULL, *CODES, *ONE, "index_mode", "center_mode", "nn_sha", "residual_sha",
          "fallback", "diagnostic", "code_upload")
ID_STATS = ("slots_same", "slots_rank", "first_same", "all_rank", "all_same", "overlap_hist")


def metadata(products, path):
    book = get(path)
    assert len(book) == 27 and sum(p["n"] for p in book.values()) == 844
    out = {}
    for name in sorted(products):
        source = R/"bank"/name/"verified.json"
        rec = get(source)
        ids = [row["id"] for row in rec["refs"]]
        assert rec["product"] == name and len(ids) == (12 if name == "MVTec/toothbrush" else 32)
        out[name] = validate(ids, sha(source), rec["fields"]["merger"]["sha"], book[name])
    return out


def _order_sha(row):
    return row_signature(np.asarray(row["order"], dtype=np.int64))


def check(group, basis, methods):
    assert list(group) in (ALL, ARMS) and all(row["arm"] == a for a, row in group.items())
    ref, one = basis[PARENT], basis[ANCHOR]
    assert all(row["arm"] == a for a, row in basis.items())
    low = ref["branch"] == "L"
    assert ref["branch"] in ("L", "H") and ref["action"] == (LOW if low else "j12_joint")
    assert ref["k"] == ref["steps"] == 192 and basis[MERGER]["maps_sha"] == ref["merger_sha"]
    same(ref, one, (*VISUAL, *dv.COMMON))
    original = _order_sha(ref)
    assert one["original_sha"] == original
    if low:
        same(ref, basis[LOW], (*VISUAL, *EVIDENCE))
    else:
        same(ref, one, EVIDENCE)
    for a, row in group.items():
        assert row["original_sha"] == original
        same(row, ref, dv.COMMON)
        for other in (*basis.values(), *group.values()):
            eq_or_fail(row, other)
        if not low:
            same(row, ref, EVIDENCE)
            assert not any(k in row for k in DETAIL)
            continue
        lookup, center = RULE[a]
        assert (row["index_mode"], row["center_mode"]) == (lookup, center)
        same(row, group[RAW4], FULL)
        assert row["full_nn"] == one["full_nn"] and row["raw_sha"] == methods["raw4"]["raw_sha"]
        for key in ("full_nn", "nn_sha", "full_residual_sha", "residual_sha"):
            assert len(row[key]) == 64 and bytes.fromhex(row[key]).hex() == row[key]
        for key in ("fallback", "full_fallback"):
            assert type(row[key]) is int and 0 <= row[key] <= dv.CELLS
        if a == CHECK:
            assert not any(key in row for key in CODES)
            assert row["one_residual_sha"] == one["residual_sha"]
            assert row["one_order_sha"] == _order_sha(one) and row["one_fallback"] == one["fallback"]
            same(row, ref, EVIDENCE)
        else:
            assert not any(key in row for key in ONE)
            receipt = methods[lookup if lookup != "full" else center]
            assert row["packed_sha"] == receipt["packed_sha"] and row["packed_bytes"] == receipt["bytes"]
            assert row["decoded_sha"] == receipt["decoded_sha"]
        d = row["diagnostic"]
        dv.diagnostics(d, ref, row)
        assert d["slots_present"] == dv.CELLS*dv.NN and d["first_present"] == dv.CELLS
        assert (row["nn_sha"] == row["full_nn"]) == (d["all_rank"] == dv.CELLS)
        if lookup == "full":
            assert row["nn_sha"] == row["full_nn"]
        if center == "full" and row["nn_sha"] == row["full_nn"]:
            assert row["residual_sha"] == row["full_residual_sha"] and row["fallback"] == row["full_fallback"]
        if row["residual_sha"] == row["full_residual_sha"]:
            same(row, ref, EVIDENCE)
        if row["residual_sha"] == one["residual_sha"]:
            same(row, one, EVIDENCE)
        for other in group.values():
            if row["nn_sha"] == other["nn_sha"]:
                assert all(d[k] == other["diagnostic"][k] for k in ID_STATS)
                if center == other["center_mode"]:
                    same(row, other, ("residual_sha", "fallback", "diagnostic"))
            if row["residual_sha"] == other["residual_sha"]:
                same(row, other, EVIDENCE)
    if low:
        same(group[MIXED4], group[INDEX], ("nn_sha", *CODES))
        same(group[MIXED4], group[CENTER], CODES)
    return low


def counts(row, ref, mixed):
    c = dv.counts(row, ref, mixed)
    if ref["branch"] == "L":
        c["mixed4_shared"] = c.pop("random_shared")
        c["mixed4_set_changed"] = c.pop("random_set_changed")
        c.update(code_upload=row["code_upload"], none_ten=row["diagnostic"]["overlap_hist"][0],
                 all_ten=row["diagnostic"]["all_same"], same_order=int(row["order"] == ref["order"]),
                 same_set=int(row["selected"] == ref["selected"]))
    return c


def audit(root, frozen):
    cfg = frozen["config"]
    arms = cfg["arms"]
    batch = cfg["samples"][0]
    assert cfg["extension"] == "code_router" and cfg["k"] == 192 and not cfg["write_cache"]
    assert arms == (ALL if cfg["audit"] else ARMS)
    assert cfg["audit"] == (batch != "A") == (not cfg.get("cache_run")) == (not cfg.get("reuse_index"))
    assert {"R01", "R19", "R27"} <= set(cfg["requires"])
    if not cfg["audit"]:
        idx = cfg["reuse_index"]
        assert idx["tag"] == "D01x" and "D01x" in frozen["cpu"]
        assert cfg["cache_run"] == idx["source"] and idx["source"] in frozen["parent_run_ids"]
    path = path_for("D79", "out/orders.json")
    assert frozen["assets"][str(path)] == sha(path) and frozen["cpu"]["D79"]["run_id"] == path.parent.parent.name
    data = {row["id"]: row for row in rows(cfg["samples"])}
    n = len(data)
    assert n == {"smoke": 6, "regression": 72, "A": 12221}[batch]
    methods = metadata({product(row) for row in data.values()}, path)
    sources = witnesses(frozen, data, {"R01": [LOW, MERGER], "R19": [PARENT], "R27": [ANCHOR]})
    earlier = {}
    if cfg["repeat_parent"]:
        assert cfg["repeat_parent"] in cfg["requires"]
        for file in select_paths([cfg["repeat_parent"]]):
            for row in readlines(file):
                if row["arm"] in arms:
                    key = row["id"], row["arm"]
                    assert key not in earlier and key[0] in data
                    earlier[key] = row
    repeated = len(earlier)
    assert repeated == len(arms)*{6: 0, 72: 6, 12221: 72}[n]
    products, strata, summary = (defaultdict(Counter) for _ in range(3))
    loads = []
    lows = 0
    for file in sorted(root.glob("attempt-001/*/predictions.jsonl")):
        stream = iter(readlines(file))
        loaded = set()
        for first in stream:
            sid = first["id"]
            item, basis = data[sid], sources.pop(sid)
            name = product(item)
            group = {}
            for i, a in enumerate(arms):
                row = first if not i else next(stream)
                assert (row["id"], row["arm"], row["sha256"]) == (sid, a, item["sha256"])
                assert row["role"] == item["role"] and (not cfg["audit"] or row["readout_arm"] == a)
                if (sid, a) in earlier:
                    old = earlier.pop((sid, a))
                    same(row, old, (set(row) | set(old))-{"readout_arm", "code_upload"})
                group[a] = row
            low = check(group, basis, methods[name])
            lows += int(low)
            if low:
                total = sum(m["bytes"] for m in methods[name].values())
                for a, row in group.items():
                    assert row["code_upload"] == (total if a == RAW4 and name not in loaded else 0)
                if name not in loaded:
                    loaded.add(name)
                    loads.append(dict(shard=file.parent.name, product=name, code_bytes=total,
                                      unit_bytes=4*methods[name]["raw4"]["rows"]*3584*4))
            ds, prod, role = item["dataset"], item["product"], item["role"]
            size = label(item) if role == "A" else "calibration"
            for a in ARMS:
                c = counts(group[a], basis[PARENT], group[MIXED4])
                products[ds, prod, role, a].update(c)
                strata[ds, prod, role, size, a].update(c)
                summary[ds, role, size, a].update(c)
    assert not earlier and not sources
    assert sum(c["images"] for c in summary.values()) == len(ARMS)*n
    assert sum(c["low"] for c in products.values()) == len(ARMS)*lows
    assert sum(c["code_upload"] for c in products.values()) == sum(x["code_bytes"] for x in loads)
    if not cfg["audit"]:
        assert lows == 9299 and len(methods) == 27
    out = root/"arm_checks.json"
    put(out, dict(images=n, low=lows, repeated=repeated, methods=methods, loads=loads,
                  summary=[dict(dataset=d, role=r, size=s, arm=a, **dv.rates(c))
                           for (d, r, s, a), c in sorted(summary.items())],
                  products=[dict(dataset=d, product=p, role=r, arm=a, **dv.rates(c))
                            for (d, p, r, a), c in sorted(products.items())],
                  strata=[dict(dataset=d, product=p, role=r, size=s, arm=a, **dv.rates(c))
                          for (d, p, r, s, a), c in sorted(strata.items())]))
    return dict(arm_rows=n*len(arms), arm_checks=sha(out), repeated=repeated, low=lows,
                parent_controls=n, identity_controls=n if cfg["audit"] else 0, high_identical=n-lows,
                products_checked=len(methods), code_loads=len(loads))
