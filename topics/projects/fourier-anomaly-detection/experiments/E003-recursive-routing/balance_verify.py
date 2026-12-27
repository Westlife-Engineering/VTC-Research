"""R68 independent in-memory prefix checks and registered R01/R19/R27 comparisons."""
from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
import json

import numpy as np

from balance import ARMS, SIGNED, ABSOLUTE, SIGNED_FROZEN, ABSOLUTE_FROZEN, X, TEN, K


PARENT, ONE = "c18_p_j", "r27_full1"
GEOMETRY = ("mean_sq", "selected_energy", "all_energy", "gram_mean_sq", "selected_centered_energy",
            "all_centered_energy", "one_mean_sq", "one_selected_energy")
TOTALS = (*GEOMETRY, "negative", "zero", "positive", "first_score", "last_dot", "first_ties", "tied_steps")
HASHES = ("merger_sha", "bank_sha", "full_nn", "one_e_sha", "e_sha", "center_sha",
          "direction_sha", "gram_sha", "dots_sha", "order_sha")
FIELDS = (*HASHES, *TOTALS, "action", "branch", "steps", "x", "source", "rule", "update",
          "neighbors", "neighbors_sha", "references", "first")
ATOL = 2.e-5


def _hash(x):
    return sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def _proof(row):
    body = {k: row[k] for k in FIELDS}
    return sha256(json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def verify_matrix(e, center, v, gram):
    """Audit FP32 centering, every diagonal and two fixed columns using FP64 dot products."""
    assert e.shape == v.shape and center.shape == (e.shape[1],) and gram.shape == (len(e), len(e))
    assert e.dtype == center.dtype == v.dtype == gram.dtype == np.float32
    assert np.isfinite(gram).all() and np.isfinite(e).all()
    assert np.max(np.abs(e.mean(0, dtype=np.float64)-center)) <= 2.e-6
    assert np.max(np.abs((e-center)-v)) <= np.finfo(np.float32).tiny
    diagonal = np.einsum("ij,ij->i", v, v, dtype=np.float64)
    assert np.max(np.abs(diagonal-gram.diagonal())) <= ATOL
    for j in (0, len(v)-1):
        col = np.einsum("ij,j->i", v, v[j], dtype=np.float64)
        assert np.max(np.abs(col-gram[:, j])) <= ATOL


def prefix(a, b, order, arm, *, diagnostics=None):
    """Rebuild every prefix at once, using a ranking mask and the original FP32 Gram."""
    k = len(order)
    assert arm in ARMS and 1 <= k <= len(a) and order.dtype == np.int64
    assert len(set(order.tolist())) == k and order.min() >= 0 and order.max() < len(a)
    assert order[0] == np.argmax(a)
    if diagnostics is not None:
        diagnostics.update(first_ties=int(np.count_nonzero(a == a[order[0]]))-1, tied_steps=0)
    if k == 1:
        return np.empty(0, dtype=np.float64)
    if arm in (SIGNED_FROZEN, ABSOLUTE_FROZEN):
        dots = np.broadcast_to(b[:, order[0]], (k-1, len(a))).astype(np.float64)
    else:
        # Include the initial +0.0 so even signed zeros have the same evidence bytes.
        columns = np.zeros((k, len(a)), dtype=np.float64)
        columns[1:] = b.T[order[:-1]]
        dots = np.add.accumulate(columns, axis=0)[1:]
    rank = np.full(len(a), k)
    rank[order] = np.arange(k)
    used = rank[None, :] < np.arange(1, k)[:, None]
    utility = np.abs(dots) if arm in (ABSOLUTE, ABSOLUTE_FROZEN) else -dots
    utility[used] = -np.inf
    assert np.array_equal(utility.argmax(1), order[1:])
    if diagnostics is not None:
        ties = (utility == utility.max(axis=1, keepdims=True)).sum(axis=1)
        diagnostics["tied_steps"] = int(np.count_nonzero(ties > 1))
    return dots[np.arange(k-1), order[1:]]


def _moments(features, order):
    # Weighted sums on all rows provide a second calculation without gathering a selected submatrix.
    e = features["e"]
    weights = np.zeros(len(e), dtype=np.float64)
    weights[order] = 1./len(order)
    center = e.mean(0, dtype=np.float64)
    delta = np.einsum("i,ij->j", weights-1./len(e), e, dtype=np.float64)
    energy = np.einsum("i,ij,ij->", weights, e, e, dtype=np.float64)
    return np.dot(delta, delta), energy, energy-np.dot(center, center+2*delta)


def confirm(a, active, one, order, dots, info):
    arm = info["action"]
    check = prefix(a, active["b"], order, arm, diagnostics=info)
    assert np.array_equal(dots, check) and _hash(order) == info["order_sha"] and _hash(check) == info["dots_sha"]
    assert info["first"] == order[0] and info["first_score"] == float(a[order[0]])
    assert (info["negative"], info["zero"], info["positive"]) == tuple(
        int(x.sum()) for x in (check < 0, check == 0, check > 0))
    assert info["last_dot"] == check[-1] and info["gram_sha"] == _hash(active["b"])
    gap, energy, centered = _moments(active, order)
    refgap, refenergy = (gap, energy) if one is active else _moments(one, order)[:2]
    assert abs(gap-info["mean_sq"]) < 1.e-11 and abs(energy-info["selected_energy"]) < 1.e-11
    assert abs(refgap-info["one_mean_sq"]) < 1.e-11 and abs(refenergy-info["one_selected_energy"]) < 1.e-11
    assert abs(gap-info["gram_mean_sq"]) <= ATOL
    assert abs(centered-info["selected_centered_energy"]) <= ATOL
    assert abs(info["all_energy"]-np.dot(active["mean"], active["mean"])-info["all_centered_energy"]) <= ATOL
    return _proof(info)


def validate_run_rows(group, control, a, nn, bank):
    from arm_checks import eq_or_fail, same, EVIDENCE, VISUAL
    parent, one = control[PARENT], control[ONE]
    reference = control["A192"]
    assert set(group) == set(ARMS) and set(control) == {PARENT, ONE, "A192", "merger-only"}
    assert a.dtype == np.float32 and a.shape == (576,) and 0 <= a.min() <= a.max() <= 2
    assert nn.dtype == np.int64 and nn.shape == (576, 10)
    assert np.all(np.diff(np.sort(nn, axis=1), axis=1) > 0)
    merger, ten_sha, one_sha = _hash(a), _hash(nn), _hash(nn[:, 0])
    assert merger == parent["merger_sha"] == one["merger_sha"] == control["merger-only"]["maps_sha"]
    assert reference["order"] == np.argsort(-a, kind="stable")[:K].tolist()
    same(parent, one, (*VISUAL, "maps_sha", "gram_sha", "signals", "branch", "gate_arm"))
    assert parent["branch"] in ("L", "H")
    if parent["branch"] == "L":
        assert one["full_nn"] == ten_sha
    else:
        same(one, parent, EVIDENCE)
    primary = group[SIGNED]
    for arm, row in group.items():
        assert row["action"] == row["arm"] == arm and row["branch"] == "single" and row["x"] is None
        assert not {"signals", "gate_arm", "parent_branch"}.intersection(row)
        assert row["k"] == K and len(row["order"]) == len(row["selected"]) == K
        assert row["selected"] == sorted(set(row["order"])) and 0 <= min(row["order"]) <= max(row["order"]) < 576
        assert row["first"] == row["order"][0] == reference["order"][0] and row["first_score"] == float(a.max())
        assert row["first_ties"] == np.count_nonzero(a == a.max())-1 and 0 <= row["tied_steps"] < K
        assert row["order_sha"] == _hash(np.array(row["order"], dtype=np.int64))
        assert row["merger_sha"] == merger and row["full_nn"] == ten_sha and row["bank_sha"] == bank
        assert row["references"] in (12, 32) and 0 <= nn.min() <= nn.max() < 576*row["references"]
        expected = ("x", 0, None) if arm == X else ("ten", 10, ten_sha) if arm == TEN else ("one", 1, one_sha)
        assert (row["source"], row["neighbors"], row["neighbors_sha"]) == expected
        assert row["rule"] == ("absolute" if arm in (ABSOLUTE, ABSOLUTE_FROZEN) else "signed")
        assert row["update"] == (arm not in (SIGNED_FROZEN, ABSOLUTE_FROZEN))
        assert row["steps"] == (K if row["update"] else 2)
        assert row["negative"]+row["zero"]+row["positive"] == K-1
        assert all(np.isfinite(row[k]) for k in TOTALS)
        assert all(row[k] >= 0 for k in GEOMETRY if k != "gram_mean_sq")
        assert abs(row["gram_mean_sq"]-row["mean_sq"]) <= ATOL
        assert row["mean_sq"] <= row["selected_centered_energy"]+ATOL
        assert row["one_e_sha"] == primary["e_sha"]
        for key in HASHES:
            assert len(row[key]) == 64 and bytes.fromhex(row[key]).hex() == row[key]
        if row["source"] == "one":
            same(row, primary, ("e_sha", "center_sha", "direction_sha", "gram_sha",
                                "all_energy", "all_centered_energy"))
            assert row["one_mean_sq"] == row["mean_sq"] and row["one_selected_energy"] == row["selected_energy"]
        assert row["proof_sha"] == _proof(row)
        for other in (*control.values(), *group.values()):
            eq_or_fail(row, other)
        for other in group.values():
            if row["selected"] == other["selected"]:
                same(row, other, ("one_mean_sq", "one_selected_energy"))
    for active, frozen in ((SIGNED, SIGNED_FROZEN), (ABSOLUTE, ABSOLUTE_FROZEN)):
        assert group[active]["order"][:2] == group[frozen]["order"][:2]


def cached(item, index, reference):
    from control import sha
    from frontend import cache_path, MODEL_REVISION
    from safetensors import safe_open
    sid = item["id"]
    record = index[sid]
    assert record["id"] == sid and record["image"] == item["sha256"]
    assert record["signature"] == {k: reference[k] for k in
        ("visual_hash", "position_hash_full", "ids_hash", "mask_hash", "n", "text_rows", "grid")}
    path = cache_path(sid)
    assert sha(path) == record["file"]
    with safe_open(path, framework="pt", device="cpu") as f:
        meta = f.metadata()
        assert meta["id"] == sid and meta["model"] == MODEL_REVISION
        return f.get_tensor("a").numpy(), f.get_tensor("nn").numpy(), meta["bank"]


def audit(root, frozen):
    from control import put, sha
    from online_equivalence import witnesses
    from paired import label
    from runio import rows
    from study import select_paths
    from verify_run import readlines, state_for
    from worker import get_cache

    cfg = frozen["config"]
    assert cfg["extension"] == "balance" and cfg["arms"] == ARMS and cfg["k"] == K
    data = {s["id"]: s for s in rows(cfg["samples"])}
    assert len(data) == {"smoke": 6, "regression": 72, "A": 12221}[cfg["samples"][0]]
    assert cfg["audit"] == (len(data) != 12221) and not cfg["write_cache"]
    r01 = state_for("R01")[0].name
    assert cfg["cache_run"] == (None if cfg["audit"] else r01)
    controls = witnesses(frozen, data, {"R01": ["A192", "merger-only"], "R19": [PARENT], "R27": [ONE]})
    index = get_cache(r01)
    earlier = {}
    if cfg["repeat_parent"]:
        assert cfg["repeat_parent"] in cfg["requires"]
        for path in select_paths([cfg["repeat_parent"]]):
            for r in readlines(path):
                key = r["id"], r["arm"]
                assert key not in earlier and key[0] in data and key[1] in ARMS
                earlier[key] = r
    repeated = len(earlier)
    assert repeated == len(ARMS)*{6: 0, 72: 6, 12221: 72}[len(data)]
    totals = defaultdict(Counter)
    low = 0
    for path in sorted(root.glob("attempt-001/*/predictions.jsonl")):
        stream = iter(readlines(path))
        for first in stream:
            sid = first["id"]
            item, control = data[sid], controls.pop(sid)
            group = {}
            for i, arm in enumerate(ARMS):
                r = next(stream) if i else first
                assert (r["id"], r["sha256"], r["arm"]) == (sid, item["sha256"], arm)
                assert r["references"] == (12 if (item["dataset"], item["product"]) == ("MVTec", "toothbrush") else 32)
                if cfg["audit"]:
                    assert r["readout_arm"] == arm
                if (sid, arm) in earlier:
                    prev = earlier.pop((sid, arm))
                    assert all(r[k] == prev[k] for k in r.keys() | prev.keys() if k != "readout_arm")
                group[arm] = r
            validate_run_rows(group, control, *cached(item, index, control["A192"]))
            role, branch = item["role"], control[PARENT]["branch"]
            low += int(branch == "L")
            bucket = (item["dataset"], item["product"], role, label(item) if role == "A" else role, branch)
            for arm, r in group.items():
                counts = totals[(*bucket, arm)]
                counts.update(images=1, **{k: r[k] for k in TOTALS})
                for key, ref in (("signed", group[SIGNED]), ("parent", control[PARENT]), ("a192", control["A192"])):
                    lost = len(set(ref["selected"])-set(r["selected"]))
                    counts.update({key+"_displaced": lost, key+"_changed": int(lost > 0),
                                   key+"_score_delta": r["score"]-ref["score"]})
    assert not earlier and not controls and sum(v["images"] for v in totals.values()) == len(data)*len(ARMS)
    if not cfg["audit"]:
        assert low == 9299
    columns = ("dataset", "product", "role", "size", "parent_branch", "arm")
    dest = root / "arm_checks.json"
    put(dest, dict(images=len(data), repeated=repeated, low=low, high=len(data)-low,
                   summary=[dict(zip(columns, key, strict=True), **v) for key, v in sorted(totals.items())]))
    return dict(arm_checks=sha(dest), arm_rows=len(data)*len(ARMS), repeated=repeated,
                r01_checks=len(data), full_nn_r27=low, prefix_checks=len(data)*len(ARMS))
