"""R73. Post-hoc R01/R12/R19 controls, prefix and terminal certificates, grouped differences."""
from collections import Counter, defaultdict
from itertools import combinations
import math

import numpy as np

from arm_checks import eq_or_fail, same, EVIDENCE
from control import digest, put, sha
from online_equivalence import witnesses
from paired import label
from pivot_router import (ARMS, ALL, PRIMARY, CHECK, MODES, SCALARS, SEQUENCES,
                          SOURCES, PREFIX, K, N, TAU)
from route_arms import row_signature
from runio import rows
from study import select_paths
from verify_run import readlines


J, C18 = "j12_joint", "c18_p_j"
SOURCES_OLD = {"R01": ["merger-only", "ag", "A192"], "R12": [J], "R19": [C18]}
INFO = ("maps_sha", "gram_sha", "full_nn", "first_nn", "nearest_rows", "nearest_images",
        "direction_sha", "fallback", "source", "mode", "weight", "pivot", "metrics", "steps")
DIMS = ("dataset", "product", "role", "size", "c18")


def verify_trace(r, arm):
    src, mode, weight = MODES[arm]
    assert (r["source"], r["mode"], r["weight"]) == (src, mode, weight)
    assert r["trace_sha"] == digest(dict(order=r["order"], **{k: r[k] for k in INFO}))
    assert r["steps"] == (2 if mode == "frozen" else K)
    assert r["selected"] == sorted(set(r["order"])) and len(r["selected"]) == len(r["order"]) == K
    assert 0 <= r["selected"][0] < r["selected"][-1] < N
    t, m = r["pivot"], r["metrics"]
    assert t.keys() == set(SCALARS) | {k+"_sha" for k in SEQUENCES}
    for s in (r["full_nn"], r["first_nn"], r["direction_sha"], *(t[k+"_sha"] for k in SEQUENCES)):
        assert len(s) == 64 and bytes.fromhex(s).hex() == s
    assert t["steps"] == r["steps"] and -TAU <= t["min_raw"] <= 1. <= t["max_raw"] <= 1.+TAU
    assert 0 <= t["max_abs_corr"] and t["max_abs_corr"]**2 <= 1.+TAU+1.e-14
    fb = t["fallback_steps"]
    assert 0 <= fb < K and 0 <= r["fallback"] <= N
    assert t["rank"] == (K-fb if mode == "span" else None)
    assert t["first_fallback"] == (K-fb+1 if fb else None)
    assert t["zero_score_steps"] == fb+int(m["first_score"] == 0.)
    if fb:
        reason = t["fallback_reason"]
        assert reason in ("weight", "rank" if mode == "span" else "coverage")
        if reason == "weight":
            assert weight == "a"
        else:
            assert m["remaining"] == m["last_active"] == 0
        assert r["order"][-fb:] == sorted(set(range(N))-set(r["order"][:-fb]))[:fb]
    else:
        assert t["fallback_reason"] is None
    assert all(math.isfinite(x) and x >= 0 for x in m.values())
    assert m["first_score"] == (m["first_a"] if weight == "a" else 1.)
    assert m["last_score"] == m["last_novelty"] * (m["last_a"] if weight == "a" else 1.)
    assert (m["last_score"] == 0.) == bool(fb)
    assert m["last_score"] <= m["first_score"] <= 2. and m["last_a"] <= m["first_a"] <= 2.
    assert m["last_active"] <= N-K+1 and m["remaining"] <= min(N-K, m["last_active"])
    assert m["selected_a"] <= m["total_a"] <= 2.*N
    assert m["energy"] <= m["remaining"] and m["weighted_energy"] <= 2.*m["energy"]+1.e-10
    assert m["peak_energy"] <= 1. and all(m["line_energy_"+s] <= N-K for s in SOURCES)
    assert 1 <= m["first_images"] <= r["nearest_images"] <= 32
    assert 1 <= m["first_rows"] <= min(K, r["nearest_rows"]) and r["nearest_rows"] <= N
    assert m["first_images"] <= m["ten_images"] <= 32 and m["first_rows"] <= m["ten_rows"] <= 10*K
    if src == "x":
        assert r["direction_sha"] == r["gram_sha"] and r["fallback"] == 0


def verify(group, base):
    assert list(group) in (ARMS, ALL)
    parent = base[J]
    assert parent["maps_sha"] == base["merger-only"]["maps_sha"] == base[C18]["merger_sha"]
    assert parent["gram_sha"] == base[C18]["gram_sha"] and base[C18]["branch"] in ("H", "L")
    common = group[PRIMARY]
    by_src = {}
    for arm, row in group.items():
        assert row["arm"] == arm == row["action"] and row["branch"] == "single" and row["x"] is None
        assert row["k"] == K and ("oracle" in row) == (arm == CHECK)
        same(row, parent, ("maps_sha", "gram_sha"))
        same(row, common, ("first_nn", "full_nn", "nearest_rows", "nearest_images"))
        same(row, by_src.setdefault(row["source"], row), ("direction_sha", "fallback"))
        assert all(row["metrics"][key] == common["metrics"][key] for key in ("first_a", "total_a"))
        assert row["order"][0] == parent["order"][0] == base["A192"]["order"][0]
        verify_trace(row, PRIMARY if arm == CHECK else arm)
    for x, y in combinations([*group.values(), *base.values()], 2):
        eq_or_fail(x, y)
    for left, right in ((ARMS[0], ARMS[1]), (ARMS[1], ARMS[2]), (ARMS[3], ARMS[4])):
        assert group[left]["order"][:2] == group[right]["order"][:2]
    if CHECK in group:
        same(common, group[CHECK], (*EVIDENCE, *INFO, "trace_sha"))
        oracle = group[CHECK]["oracle"]
        assert oracle.keys() == set(ARMS)
        for arm in ARMS:
            e = oracle[arm]
            current = group[arm]
            assert e["prefix"] == PREFIX and e["order_sha"] == row_signature(
                np.asarray(current["order"][:PREFIX], dtype=np.int64))
            if current["pivot"]["fallback_reason"] == "rank":
                assert e["terminal_gap"] is None
            else:
                assert 0. <= e["terminal_gap"] <= (1.e-8 if current["mode"] == "span" else 1.e-12)


def aggregate(group, base, totals, pairs, key):
    all_sets = {a: set(r["selected"]) for a, r in {**base, **group}.items()}
    for a in ARMS:
        row = group[a]
        tr = row["pivot"]
        c = totals[(*key, a)]
        c.update(row["metrics"])
        c.update(images=1, selected=K, unselected=N-K, steps=row["steps"],
                 actual_lm=int(row["readout_arm"] == a), direction_fallback=row["fallback"],
                 rank=tr["rank"] or 0, rank_images=int(tr["rank"] is not None),
                 zero_steps=tr["zero_score_steps"], fallback_steps=tr["fallback_steps"],
                 fallback_images=int(bool(tr["fallback_steps"])), first_fallback=tr["first_fallback"] or 0,
                 rank_exhausted=int(tr["fallback_reason"] == "rank"),
                 weight_exhausted=int(tr["fallback_reason"] == "weight"),
                 coverage_exhausted=int(tr["fallback_reason"] == "coverage"),
                 nearest_rows=row["nearest_rows"], nearest_images=row["nearest_images"])
        for ref in (J, C18, "ag", "A192", "merger-only", PRIMARY):
            c["shared_"+ref] += len(all_sets[a] & all_sets[ref])
            c["equal_"+ref] += int(all_sets[a] == all_sets[ref])
    for a, b in combinations(ARMS, 2):
        x, y = group[a], group[b]
        first = next((j for j, (u, v) in enumerate(zip(x["order"], y["order"], strict=True), 1)
                      if u != v), 0)
        pairs[(*key, a, b)].update(images=1, selected=K, shared=len(all_sets[a] & all_sets[b]),
                                    same_set=int(all_sets[a] == all_sets[b]), same_order=int(first == 0),
                                    first_difference=first, order_changed=int(first > 0),
                                    same_score=int(x["score"] == y["score"]))


def audit(root, f):
    cfg = f["config"]
    assert cfg["k"] == K and cfg["extension"] == "pivot_router" and not cfg["write_cache"]
    assert cfg["arms"] == (ALL if cfg["audit"] else ARMS)
    assert {"R01", "R12", "R19"} <= set(cfg["requires"])
    data = {r["id"]: r for r in rows(cfg["samples"])}
    n = len(data)
    assert n == {"smoke": 6, "regression": 72, "A": 12221}[cfg["samples"][0]]
    assert cfg["audit"] == (n != 12221) == (not cfg.get("cache_run")) == (not cfg.get("reuse_index"))
    if not cfg["audit"]:
        assert cfg["cache_run"] == cfg["reuse_index"]["source"] and cfg["cache_run"] in f["parent_run_ids"]
    parent = witnesses(f, data, SOURCES_OLD)
    prior = {}
    if cfg["repeat_parent"]:
        assert cfg["repeat_parent"] in cfg["requires"]
        for path in select_paths([cfg["repeat_parent"]]):
            for r in readlines(path):
                if r["arm"] in cfg["arms"]:
                    k = r["id"], r["arm"]
                    assert k not in prior and r["id"] in data
                    prior[k] = r
    repeated = len(prior)
    assert repeated == len(cfg["arms"])*{6: 0, 72: 6, 12221: 72}[n]
    totals, pairs = defaultdict(Counter), defaultdict(Counter)
    gaps = defaultdict(list)
    for path in sorted(root.glob("attempt-001/*/predictions.jsonl")):
        stream = iter(readlines(path))
        for first in stream:
            sid = first["id"]
            item, base = data[sid], parent.pop(sid)
            group = {}
            for i, arm in enumerate(cfg["arms"]):
                row = first if not i else next(stream)
                assert (row["id"], row["arm"], row["sha256"]) == (sid, arm, item["sha256"])
                if cfg["audit"]:
                    assert row["readout_arm"] == arm
                if (sid, arm) in prior:
                    old = prior.pop((sid, arm))
                    same(row, old, (set(old) | set(row))-{"readout_arm"})
                group[arm] = row
            verify(group, base)
            if CHECK in group:
                for a, entry in group[CHECK]["oracle"].items():
                    gaps[a].append(entry["terminal_gap"])
            role = item["role"]
            size = label(item) if role == "A" else "calibration"
            key = (item["dataset"], item["product"], role, size, base[C18]["branch"])
            aggregate(group, base, totals, pairs, key)
    assert not prior and not parent
    assert sum(v["images"] for v in totals.values()) == n*len(ARMS)
    assert sum(v["images"] for v in pairs.values()) == n*21
    oracle = {}
    for a, values in gaps.items():
        assert len(values) == n
        valid = [x for x in values if x is not None]
        oracle[a] = dict(prefix=PREFIX, checks=len(valid), rank_skips=n-len(valid),
                         max_terminal_gap=max(valid, default=None))
    path = root/"arm_checks.json"
    steps = sum(v["steps"] for v in totals.values())
    put(path, dict(images=n, steps=steps, repeated=repeated, oracle=oracle,
                   summary=[dict(zip((*DIMS, "arm"), k, strict=True), **v) for k, v in sorted(totals.items())],
                   pairs=[dict(zip((*DIMS, "left", "right"), k, strict=True), **v) for k, v in sorted(pairs.items())]))
    return dict(arm_rows=n*len(cfg["arms"]), decision_steps=steps, arm_checks=sha(path),
                independent_oracles=n*len(ARMS) if cfg["audit"] else 0, repeated=repeated)
