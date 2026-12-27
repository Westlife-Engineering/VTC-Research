"""R76 post-hoc controls on direct scores, proposal binders and unchanged prompts."""
from collections import Counter, defaultdict
from itertools import combinations
import math

import numpy as np

from arm_checks import EVIDENCE, eq_or_fail, same
from control import digest, put, sha
from online_equivalence import witnesses
from paired import label
from route_arms import row_signature
from runio import rows
from source_router import ALL, ARMS, CHECK, INFO, K, MODES, N, PRIMARY
from study import select_paths
from verify_run import readlines


JOINT, DIVERSE, FROZEN = "j12_joint", "j12_diverse", "j12_frozen"
C18 = "c18_p_j"
BASIS = {"R01": ["A192", "merger-only", "ag"], "R12": [JOINT, DIVERSE, FROZEN], "R19": [C18]}
DIMS = ("dataset", "product", "role", "size", "c18")
LIMITS = ("a_lt_d", "a_eq_d", "a_gt_d")
JOINT_KEYS = (*LIMITS, "first_score", "last_score", "nonincreasing")


def verify_trace(row, arm):
    mode = MODES[arm]
    assert row["mode"] == mode and row["arm"] == arm == row["action"]
    assert row["branch"] == "single" and row["x"] is None and row["k"] == K
    assert row["selected"] == sorted(set(row["order"])) and len(row["order"]) == len(row["selected"]) == K
    assert 0 <= row["selected"][0] < row["selected"][-1] < N
    binding = digest(dict(order=row["order"], **{key: row[key] for key in INFO}))
    assert row["trace_binding"] == binding
    t, m = row["penalty"], row["metrics"]
    for key in (t["trace_sha"], t["offset_sha"], t["final_sha"], row["schedule_sha"], row["multiset_sha"]):
        assert len(key) == 64 and bytes.fromhex(key).hex() == key
    assert row["steps"] == t["steps"] == (2 if mode == "frozen" else K)
    assert t["offset_sha"] == row["schedule_sha"]
    assert t["source_steps"] == (K if mode == "rotate" else 0)
    assert t["nonincreasing"] is True and -2 <= t["last_score"] <= t["first_score"] <= 2
    assert 0 <= t["negative"] <= t["nonpositive"] <= K and t["negative"] < K
    assert bool(t["negative"]) == (t["last_score"] < 0) and bool(t["nonpositive"]) == (t["last_score"] <= 0)
    assert t["first_nonpositive"] == (K-t["nonpositive"]+1 if t["nonpositive"] else None)
    assert m["neg_first"] == (K-t["negative"]+1 if t["negative"] else 0)
    assert m["zero"] == t["nonpositive"]-t["negative"]
    assert 0 <= t["affected"] <= (N-1 if mode == "frozen" else (K-1)*(2*N-K)//2)
    assert 0 <= t["decrease"] <= 4*N and -2*(N-K) <= t["final_cost"] <= 2*(N-K)
    assert abs(m["total_a"] - m["score_sum"] - t["final_cost"] - t["decrease"]) < 1.e-9
    assert 0 <= t["joint_cost"] <= 2*(N-K)
    assert 0 <= t["remaining_positive"] <= N-K-m["final_negative"] <= N-K
    assert sum(t[k] for k in LIMITS) == K-1
    assert 0 <= t["discounted"] <= t["a_gt_d"] and 0 <= t["discount_sum"] <= 2*(K-1)
    assert 0 <= t["farther"]+m["farther_tie"] <= m["farther_all"] <= t["a_gt_d"]
    assert 0 <= m["strict_excess"] <= 2*t["farther"] and m["strict_advantage"] >= 0
    assert bool(m["strict_advantage"]) == bool(t["farther"]) == bool(m["strict_excess"])
    assert sum(m["own_j_"+x] for x in ("lt", "eq", "gt")) == K-1
    assert sum(m["active_j_"+x] for x in ("lt", "eq", "gt")) == K-1
    assert 0 <= m["negative_a"] <= m["selected_a"] <= m["total_a"] <= 2*N
    assert 0 <= m["nearest_sum"] <= m["active_sum"] <= m["source_sum"] <= 2*(K-1)
    assert all(math.isfinite(x) for x in m.values())
    if mode != "frozen":
        assert m["nearest_sum"] == m["active_sum"] and m["farther_all"] == t["farther"]+m["farther_tie"]
    if mode not in ("source", "rotate"):
        assert t["farther"] == 0
    if mode == "joint":
        assert t["negative"] == t["discounted"] == 0 and t["discount_sum"] == 0
        assert all(t["a_"+x+"_d"] == m["own_j_"+x] for x in ("lt", "eq", "gt"))


def verify(group, base):
    assert list(group) in (ARMS, ALL)
    j = base[JOINT]
    assert j["maps_sha"] == base["merger-only"]["maps_sha"] == base[C18]["merger_sha"]
    assert j["gram_sha"] == base[C18]["gram_sha"] and base[C18]["branch"] in ("L", "H")
    assert j["order"][:2] == base[FROZEN]["order"][:2]
    assert j["order"][0] == base["A192"]["order"][0] == base["ag"]["order"][0]
    a_sha = row_signature(np.asarray(base["A192"]["order"], dtype=np.int64))
    for tag in BASIS["R12"]:
        b = base[tag]
        same(j, b, ("maps_sha", "gram_sha", "first_score"))
        assert b["order"][0] == j["order"][0] and b["nonincreasing"] and sum(b[k] for k in LIMITS) == K-1
    for arm, r in group.items():
        assert ("oracle" in r) == (arm == CHECK)
        same(r, j, ("maps_sha", "gram_sha"))
        assert r["order"][0] == j["order"][0] and r["a192_sha"] == a_sha
        assert r["penalty"]["first_score"] == j["first_score"]
        assert r["metrics"]["total_a"] == group[PRIMARY]["metrics"]["total_a"]
        verify_trace(r, arm)
    for x, y in combinations([*group.values(), *base.values()], 2):
        eq_or_fail(x, y)
    for m in ("peak", "frozen", "rotate"):
        assert group[PRIMARY]["order"][:2] == group["r76_"+m]["order"][:2]
    rot = group["r76_rotate"]
    assert rot["multiset_sha"] == group[PRIMARY]["multiset_sha"]
    if rot["schedule_sha"] == group[PRIMARY]["schedule_sha"]:
        same(rot, group[PRIMARY], EVIDENCE)
    if CHECK in group:
        check = group[CHECK]
        same(check, j, EVIDENCE)
        assert all(check["penalty"][k] == j[k] for k in JOINT_KEYS)
        assert check["oracle"] == {arm: r["trace_binding"] for arm, r in group.items()}


def aggregate(group, base, totals, pairs, history, key):
    sets = {a: set(row["selected"]) for a, row in {**base, **group}.items()}
    for tag in BASIS["R12"]:
        b = base[tag]
        history[(*key, tag)].update(images=1, selected=K, decisions=K-1,
                                    shared_a=len(sets[tag] & sets["A192"]),
                                    equal_a=int(sets[tag] == sets["A192"]),
                                    **{field: b[field] for field in (*LIMITS, "first_score", "last_score")})
    for a in ARMS:
        row = group[a]
        t = row["penalty"]
        c = totals[(*key, a)]
        c.update(row["metrics"])
        c.update({k: t[k] for k in (*LIMITS, "steps", "source_steps", "first_score", "last_score",
                                     "negative", "nonpositive", "discounted", "discount_sum", "affected",
                                     "decrease", "remaining_positive", "final_cost", "joint_cost", "farther")})
        c.update(images=1, selected=K, decisions=K-1, actual_lm=int(row["readout_arm"] == a),
                 negative_images=int(t["negative"] > 0), nonpositive_images=int(t["nonpositive"] > 0),
                 first_nonpositive=t["first_nonpositive"] or 0, farther_images=int(t["farther"] > 0))
        for ref in (*BASIS["R12"], "ag", "A192", "merger-only", C18, PRIMARY):
            c["shared_"+ref] += len(sets[a] & sets[ref])
            c["equal_"+ref] += int(sets[a] == sets[ref])
            c["order_equal_"+ref] += int(row["order"] == (group if ref == PRIMARY else base)[ref]["order"])
    for a, b in combinations(ARMS, 2):
        x, y = group[a], group[b]
        first = next((j for j, (u, w) in enumerate(zip(x["order"], y["order"], strict=True), 1)
                      if u != w), 0)
        pairs[(*key, a, b)].update(images=1, selected=K, shared=len(sets[a] & sets[b]),
                                   same_set=int(sets[a] == sets[b]), same_order=int(first == 0),
                                   order_changed=int(first > 0), first_difference=first,
                                   same_score=int(x["score"] == y["score"]),
                                   same_schedule=int(x["schedule_sha"] == y["schedule_sha"]))


def audit(root, f):
    cfg = f["config"]
    assert cfg["k"] == K and cfg["extension"] == "source_router" and not cfg["write_cache"]
    assert cfg["arms"] == (ALL if cfg["audit"] else ARMS)
    assert BASIS.keys() <= set(cfg["requires"])
    data = {r["id"]: r for r in rows(cfg["samples"])}
    n = len(data)
    assert n == {"smoke": 6, "regression": 72, "A": 12221}[cfg["samples"][0]]
    assert cfg["audit"] == (n != 12221) == (not cfg.get("cache_run")) == (not cfg.get("reuse_index"))
    if not cfg["audit"]:
        idx = cfg["reuse_index"]
        assert idx["tag"] == "D01x" and "D01x" in f["cpu"]
        assert cfg["cache_run"] == idx["source"] and idx["source"] in f["parent_run_ids"]
    parent = witnesses(f, data, BASIS)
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
    totals, pairs, history = (defaultdict(Counter) for _ in range(3))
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
            role = item["role"]
            size = label(item) if role == "A" else "calibration"
            key = (item["dataset"], item["product"], role, size, base[C18]["branch"])
            aggregate(group, base, totals, pairs, history, key)
    assert not prior and not parent
    assert sum(v["images"] for v in totals.values()) == n*len(ARMS)
    assert sum(v["images"] for v in pairs.values()) == n*10
    assert sum(v["images"] for v in history.values()) == n*len(BASIS["R12"])
    path = root/"arm_checks.json"
    steps = sum(v["steps"] for v in totals.values())
    extra = sum(v["source_steps"] for v in totals.values())
    put(path, dict(images=n, steps=steps, source_steps=extra, repeated=repeated,
                   summary=[dict(zip((*DIMS, "arm"), k, strict=True), **v) for k, v in sorted(totals.items())],
                   history=[dict(zip((*DIMS, "arm"), k, strict=True), **v) for k, v in sorted(history.items())],
                   pairs=[dict(zip((*DIMS, "left", "right"), k, strict=True), **v) for k, v in sorted(pairs.items())]))
    return dict(arm_rows=n*len(cfg["arms"]), decision_steps=steps, source_steps=extra, arm_checks=sha(path),
                independent_oracles=n*len(ALL) if cfg["audit"] else 0, repeated=repeated)
