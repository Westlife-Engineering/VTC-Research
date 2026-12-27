"""R82. Whole-prefix checks and post-hoc aggregation. No branch input to selection."""
from collections import Counter, defaultdict
from functools import cache
from hashlib import sha256
from itertools import combinations

import numpy as np

import grid_predict as gp


PARENT = "c18_p_j"
FROZEN = {gp.GRID_FROZEN: 2, gp.BLIND_FROZEN: 2, gp.LEAST: 1}


@cache
def _distance(blind=False):
    ids = np.random.default_rng(42).permutation(576) if blind else np.arange(576)
    coords = np.column_stack(np.unravel_index(ids, (24, 24)))
    d = np.sum((coords[:, None]-coords[None, :])**2, axis=2).astype(np.int16)
    d.flags.writeable = False
    return d


def verify_prefix(a, arm, gram, order, source, scores, ties, changed, metrics):
    """Small-batch witness. Independently rebuild all active rows before each decision."""
    x = a.astype(np.float64)
    k = len(order)
    limit = FROZEN.get(arm, k)
    if arm == gp.GRAM:
        d = np.float32(1)-np.maximum(np.float32(-1), np.minimum(gram, np.float32(1)))
    else:
        d = _distance(arm in (gp.BLIND, gp.BLIND_FROZEN))
    available = np.ones(576, bool)
    distance_ties = 0
    previous = None
    for t, p in enumerate(order):
        ids = np.flatnonzero(available)
        if t:
            centers = order[:min(t, limit)]
            rows = d[centers]
            nearest = centers[rows.argmin(axis=0)]
            expected = np.abs(x[ids]-x[nearest[ids]])
            assert source[t] == nearest[p]
            distance_ties += int(np.count_nonzero(rows[:, p] == rows[:, p].min()) > 1)
            moves = len(ids) if previous is None else np.count_nonzero(nearest[ids] != previous[ids])
            assert changed[t-1] == moves
            previous = nearest
        else:
            assert source[t] == -1
            expected = x[ids]
        winners = ids[expected == expected.max()]
        assert p == winners[0] and ties[t] == len(winners) and scores[t] == expected.max()
        available[p] = False
    assert changed[-1] == 0 and metrics["distance_ties"] == distance_ties
    check_terminal(x, order, metrics)


def check_terminal(x, order, metrics):
    remaining = np.setdiff1d(np.arange(len(x)), order, assume_unique=True)
    rows = _distance()[remaining[:, None], order]
    nearest = rows.argmin(axis=1)
    delta = np.abs(x[remaining]-x[order[nearest]])
    d2 = rows.min(axis=1).astype(np.float64)
    assert metrics["remaining"] == len(remaining)
    assert metrics["mean_abs"] == (delta.mean() if len(delta) else 0.)
    assert metrics["max_abs"] == delta.max(initial=0.)
    assert metrics["exact"] == np.count_nonzero(delta == 0)
    assert metrics["mean_squared_distance"] == (d2.mean() if len(d2) else 0.)
    assert metrics["mean_distance"] == (np.sqrt(d2).mean() if len(d2) else 0.)
    assert metrics["selected_a"] == x[order].sum() and metrics["selected_min"] == x[order].min()


def _fixed(x, first, arm):
    """Full-batch witness with a separate lexicographic static ranking."""
    ids = np.arange(576)
    if arm == gp.LEAST:
        free = ids[ids != first[0]]
        return np.r_[first[0], free[np.lexsort((free, x[free]))[:191]]]
    d = _distance(arm == gp.BLIND_FROZEN)
    nearest = np.where(d[first[0]] <= d[first[1]], first[0], first[1])
    free = ids[(ids != first[0]) & (ids != first[1])]
    err = np.abs(x[free]-x[nearest[free]])
    return np.r_[first, free[np.lexsort((free, -err))[:190]]]


def verify(group, basis):
    from arm_checks import eq_or_fail, same, EVIDENCE
    parent, reference = basis[PARENT], basis["A192"]
    raw = bytes.fromhex(group[gp.GRID]["a_hex"])
    assert len(raw) == 576*4
    a = np.frombuffer(raw, np.float32)
    assert a.shape == (576,) and 0 <= a.min() <= a.max() <= 2
    assert sha256(raw).hexdigest() == parent["merger_sha"] == basis["merger-only"]["maps_sha"]
    x = a.astype(np.float64)
    assert reference["order"] == np.argsort(-a, kind="stable")[:192].tolist()
    assert parent["branch"] in ("L", "H")
    first = reference["order"][0]
    second = min((i for i in range(576) if i != first), key=x.__getitem__)
    for arm, row in group.items():
        assert row["branch"] == "single" and row["x"] is None and row["action"] == arm == row["arm"]
        assert row["maps_sha"] == parent["merger_sha"] and row["k"] == 192
        assert ("a_hex" in row) == (arm == gp.GRID) and ("gram_sha" in row) == (arm == gp.GRAM)
        if arm == gp.CHECK:
            same(row, reference, EVIDENCE)
            assert row["steps"] == 0
            continue
        if arm == gp.GRAM:
            assert row["gram_sha"] == parent["gram_sha"]
        order = np.asarray(row["order"], np.int64)
        assert order.shape == (192,) and order[:2].tolist() == [first, second]
        assert row["selected"] == sorted(set(order)) and len(row["selected"]) == 192
        assert len(row["trace_sha"]) == 64 and bytes.fromhex(row["trace_sha"]).hex() == row["trace_sha"]
        metrics = row["metrics"]
        assert metrics["updates"] == FROZEN.get(arm, 191) == row["steps"]-1
        assert 0 <= metrics["changed_steps"] <= metrics["updates"]-1
        assert metrics["changed_steps"] <= metrics["reassignments"] <= 574*metrics["changed_steps"]
        assert metrics["first_ties"] == np.count_nonzero(x == x[first])
        assert all(0 <= metrics[key] <= 191 for key in ("distance_ties", "tie_steps", "zero_steps"))
        assert 0 <= metrics["increases"] <= 190 and 0 <= metrics["last_error"] <= x[first]-x[second]
        check_terminal(x, order, metrics)
        if arm in FROZEN:
            assert np.array_equal(order, _fixed(x, order[:2], arm)) and metrics["increases"] == 0
    for online, fixed in ((gp.GRID, gp.GRID_FROZEN), (gp.BLIND, gp.BLIND_FROZEN)):
        assert group[online]["order"][:3] == group[fixed]["order"][:3]
    for a, b in combinations((*basis.values(), *group.values()), 2):
        eq_or_fail(a, b)


def summarize(group, basis):
    refs = dict(a192=basis["A192"], parent=basis[PARENT])
    refs.update({arm.removeprefix("r82_"): group[arm] for arm in gp.ARMS})
    selected = {key: set(r["selected"]) for key, r in refs.items()}
    for arm in gp.ARMS:
        row = group[arm]
        keep = set(row["selected"])
        out = dict(images=1, steps=row["steps"], **row["metrics"])
        for key, indices in selected.items():
            out["overlap_"+key] = len(keep & indices)
            out["same_"+key] = int(keep == indices)
        yield arm, out


def audit(root, frozen):
    from arm_checks import same
    from control import put, sha
    from online_equivalence import witnesses
    from paired import label
    from runio import rows
    from study import select_paths
    from verify_run import readlines, state_for

    cfg = frozen["config"]
    assert cfg["extension"] == "grid_predict" and cfg["k"] == 192 and not cfg["write_cache"]
    assert cfg["arms"] == (gp.ALL if cfg["audit"] else gp.ARMS)
    assert {"R01", "R19"} <= set(cfg["requires"])
    data = {r["id"]: r for r in rows(cfg["samples"])}
    n = len(data)
    assert n == {"smoke": 6, "regression": 72, "A": 12221}[cfg["samples"][0]]
    assert cfg["audit"] == (n != 12221) == (not cfg.get("cache_run")) == (not cfg.get("reuse_index"))
    if not cfg["audit"]:
        index = cfg["reuse_index"]
        assert index["tag"] == "D01x" and "D01x" in frozen["cpu"]
        assert cfg["cache_run"] == index["source"] == state_for("R01")[0].name
    controls = witnesses(frozen, data, {"R01": ["A192", "merger-only"], "R19": [PARENT]})
    earlier = {}
    if cfg["repeat_parent"]:
        assert cfg["repeat_parent"] in cfg["requires"]
        for file in select_paths([cfg["repeat_parent"]]):
            for row in readlines(file):
                if row["arm"] in cfg["arms"]:
                    key = row["id"], row["arm"]
                    assert key not in earlier and key[0] in data
                    earlier[key] = row
    repeated = len(earlier)
    assert repeated == len(cfg["arms"])*{6: 0, 72: 6, 12221: 72}[n]
    totals = defaultdict(Counter)
    low = 0
    for file in sorted(root.glob("attempt-001/*/predictions.jsonl")):
        stream = iter(readlines(file))
        for first in stream:
            sid = first["id"]
            item, basis = data[sid], controls.pop(sid)
            group = {}
            for i, arm in enumerate(cfg["arms"]):
                row = first if not i else next(stream)
                assert (row["id"], row["arm"], row["sha256"]) == (sid, arm, item["sha256"])
                assert row["role"] == item["role"] and (not cfg["audit"] or row["readout_arm"] == arm)
                if (sid, arm) in earlier:
                    old = earlier.pop((sid, arm))
                    same(row, old, (set(row) | set(old))-{"readout_arm"})
                group[arm] = row
            verify(group, basis)
            role, branch = item["role"], basis[PARENT]["branch"]
            low += int(branch == "L")
            size = label(item) if role == "A" else "calibration"
            for arm, values in summarize(group, basis):
                c = totals[item["dataset"], item["product"], role, size, branch, arm]
                c.update(values)
                c["peak_abs"] = max(c["peak_abs"], values["max_abs"])
    assert not earlier and not controls and sum(c["images"] for c in totals.values()) == n*len(gp.ARMS)
    if not cfg["audit"]:
        assert low == 9299
    columns = ("dataset", "product", "role", "size", "parent_branch", "arm")
    out = root/"arm_checks.json"
    put(out, dict(images=n, low=low, high=n-low, repeated=repeated,
                  summary=[dict(zip(columns, key, strict=True), **c) for key, c in sorted(totals.items())]))
    return dict(arm_rows=n*len(cfg["arms"]), repeated=repeated, low=low, arm_checks=sha(out),
                r01_checks=n, terminal_checks=n*len(gp.ARMS),
                independent_oracles=n*len(gp.ARMS) if cfg["audit"] else 0)
