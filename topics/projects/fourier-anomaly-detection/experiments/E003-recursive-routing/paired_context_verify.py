"""Independent FP32 J and partner replay, then off-worker R01 and R19 evidence checks."""
from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import fsum
from struct import pack

import numpy as np

from paired_context import (PARENT, ALL, ARMS, CHECK, SIM, BLIND, FAR, NEAR, FREE,
                            METRICS, TRACE)


GATE = ("gate_arm", "branch", "steps", "x", "maps_sha", "merger_sha", "gram_sha", "signals",
        "action", "tracks", "residual_used", "dual", "local_used")


def mother(a, gram):
    """Check all 192 steps against J. The partner order alone cannot certify a prefix."""
    distance = np.full(576, 2, dtype=np.float32)
    order = [int(a.argmax())]
    for _ in range(191):
        last = order[-1]
        row = np.float32(1) - np.clip(gram[last], np.float32(-1), np.float32(1))
        distance[last] = -1
        np.minimum(distance, row, out=distance)
        order.append(int(np.minimum(a, distance).argmax()))
    assert len(set(order)) == 192
    return order


def _d2(i, j):
    return (i//24-j//24)**2 + (i%24-j%24)**2


def _digest(x):
    return sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def _indices(order):
    return sha256(pack("<"+"q"*len(order), *order)).hexdigest()


def _proof(name, visual, merger, gram, order, trace):
    message = [name, visual, merger, gram, order, trace]
    return sha256(json.dumps(message, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _context(a, visual, original, sim):
    """Rebuild the controls that depend only on A, visual identity and sim's choices."""
    head = original[:96]
    members = sorted(range(576), key=lambda i: (float(a[i]), i))
    bins = {i: pos//24 for pos, i in enumerate(members)}
    target = [bins[i] for i in sim]
    remaining = set(range(576)) - set(head)
    draws = {}
    for b in set(target):
        cells = [i for i in members[24*b:24*b+24] if i in remaining]
        seed = int(sha256(f"42/r59/{visual}/bin/{b}".encode()).hexdigest(), 16)
        draws[b] = iter(np.random.Generator(np.random.PCG64(seed)).permutation(cells).tolist())
    blind = [next(draws[b]) for b in target]
    near = []
    for anchor, b in zip(head, target, strict=True):
        group = [i for i in members[24*b:24*b+24] if i in remaining]
        chosen = min(group, key=lambda i: (_d2(i, anchor), i))
        remaining.remove(chosen)
        near.append(chosen)
    return bins, target, blind, near


def _trace(name, original, partners, sim, a, bins, target, fallback, cos_sum):
    head = original[:96]
    pairs = list(zip(head, partners, strict=True))
    hist = Counter(bins[i] for i in partners)
    overlap = len(set(partners) & set(original[96:]))
    return dict(pairs=len(pairs), cos_sum=cos_sum, d2_sum=sum(_d2(i, j) for i, j in pairs),
                lower=sum(int(a[j] < a[i]) for i, j in pairs),
                a_sum=fsum(float(a[i]) for i in partners), anchor_a_sum=fsum(float(a[i]) for i in head),
                j_overlap=overlap, sim_overlap=len(set(partners) & set(sim)),
                fallback=fallback if name == SIM else 0, sim_fallback=fallback,
                same_input=int(set(partners) == set(original[96:])), same_order=int(partners == original[96:]),
                hist=[hist[b] for b in range(24)], parent_order_sha=_indices(original), sim_bins_sha=_indices(target))


def confirm(order, a, gram, visual, results):
    """Worker-only independent oracle over the exact in-memory Gram. Do not substitute a CPU GEMM."""
    original = mother(a, gram)
    assert original == list(order) and set(results) == set(ALL)
    head = original[:96]
    # Rank entire rows once. This separately checks masked extrema and exact FP32 ties.
    descending = np.argsort(-gram[head], axis=1, kind="stable").tolist()
    ascending = np.argsort(gram[head], axis=1, kind="stable").tolist()
    sim, free = [], []
    used, other = set(head), set(head)
    fallback = 0
    for i, row in zip(head, descending, strict=True):
        j = next((x for x in row if x not in used and a[x] < a[i]), None)
        if j is None:
            j = next(x for x in original if x not in used)
            fallback += 1
        used.add(j)
        sim.append(j)
        y = next(x for x in row if x not in other)
        other.add(y)
        free.append(y)
    bins, target, blind, near = _context(a, visual, original, sim)
    far = []
    taken = set(head)
    for row, b in zip(ascending, target, strict=True):
        j = next(x for x in row if x not in taken and bins[x] == b)
        taken.add(j)
        far.append(j)
    expected = {CHECK: original[96:], SIM: sim, FREE: free, BLIND: blind, NEAR: near, FAR: far}
    proofs = {}
    merger_sha, gram_sha = _digest(a), _digest(gram)
    for arm, partners in expected.items():
        actual, trace = results[arm]
        assert actual.tolist() == head + partners and len(set(head + partners)) == 192
        score = fsum(float(gram[i, j]) for i, j in zip(head, partners, strict=True))
        summary = _trace(arm, original, partners, sim, a, bins, target, fallback, score)
        assert summary == trace
        proofs[arm] = _proof(arm, visual, merger_sha, gram_sha, head + partners, summary)
    return proofs


def verify(group, base, a):
    """Check trace integrity and all non-Gram choices again against the external witnesses."""
    from arm_checks import same, eq_or_fail, EVIDENCE
    assert set(group) in (set(ALL), set(ARMS))
    low = base["branch"] == "L"
    assert base["branch"] in ("H", "L") and base["gate_arm"] == "e17_p_no_mean"
    assert base["action"] == ("X_RO_2_FO" if low else "j12_joint")
    assert base["tracks"] == {base["action"]: 192} and base["steps"] == base["k"] == 192
    assert base["residual_used"] == low and not base["dual"] and not base["local_used"] and base["x"] is None
    for name, row in group.items():
        assert row["arm"] == name and row["parent_arm"] == base["arm"] == PARENT
        assert row["intervention"] == (None if low or name == CHECK else name)
        same(row, base, (*GATE, "n", "text_rows"))
        assert len(row["order"]) == len(row["selected"]) == 192
        assert sorted(set(row["order"])) == row["selected"] and 0 <= min(row["selected"]) <= max(row["selected"]) < 576
        for other in (base, *group.values()):
            eq_or_fail(row, other)
        if low or name == CHECK:
            same(row, base, EVIDENCE)
        if low:
            assert set((*TRACE, "proof_sha")).isdisjoint(row)
    if low:
        return
    assert a.shape == (576,) and a.dtype == np.float32 and _digest(a) == base["merger_sha"]
    original = base["order"]
    head = original[:96]
    assert head[0] == a.argmax() and sorted(set(original)) == base["selected"]
    sim = group[SIM]["order"][96:]
    bins, target, blind, near = _context(a, base["visual_hash"], original, sim)
    available = np.ones(576, dtype=bool)
    available[head] = False
    fallback = 0
    for anchor, j in zip(head, sim, strict=True):
        assert available[j]
        if a[j] >= a[anchor]:
            assert not np.any(available & (a < a[anchor]))
            assert j == next(x for x in original if available[x])
            fallback += 1
        available[j] = False
    assert group[BLIND]["order"] == head + blind and group[NEAR]["order"] == head + near
    assert fallback + group[SIM]["lower"] == 96
    for name, row in group.items():
        partners = row["order"][96:]
        assert row["order"][:96] == head
        if name in (FAR, BLIND, NEAR):
            assert [bins[j] for j in partners] == target and row["hist"] == group[SIM]["hist"]
        assert np.isfinite(row["cos_sum"])
        trace = _trace(name, original, partners, sim, a, bins, target, fallback, row["cos_sum"])
        assert trace == {k: row[k] for k in TRACE}
        assert row["same_input"] == int(row["selected"] == base["selected"])
        assert row["proof_sha"] == _proof(name, base["visual_hash"], base["merger_sha"],
                                           base["gram_sha"], row["order"], trace)


def cache_a(item, base, index):
    """Authenticate high-side maps only. Low-side rows have a direct full R19 witness."""
    from safetensors import safe_open
    from frontend import cache_path
    from control import sha
    sid = item["id"]
    path = cache_path(sid)
    record = index[sid]
    assert record["id"] == sid and record["image"] == item["sha256"] == base["sha256"]
    assert record["signature"] == {k: base[k] for k in (
        "visual_hash", "position_hash_full", "ids_hash", "mask_hash", "n", "text_rows", "grid")}
    assert sha(path) == record["file"]
    with safe_open(path, framework="pt", device="cpu") as f:
        assert f.metadata()["id"] == sid
        maps = np.stack([f.get_tensor(k).numpy() for k in ("a", "layer8", "layer16", "layer24")])
    assert maps.shape == (4, 576) and maps.dtype == np.float32 and _digest(maps) == base["maps_sha"]
    return maps[0]


def audit(root, frozen):
    from control import put, sha
    from online_equivalence import witnesses
    from paired import label
    from runio import rows
    from study import info, select_paths
    from verify_run import readlines
    from worker import get_cache

    cfg = frozen["config"]
    assert cfg["extension"] == "paired_context" and cfg["k"] == 192 and not cfg["write_cache"]
    assert cfg["arms"] == (ALL if cfg["audit"] else ARMS)
    data = {r["id"]: r for r in rows(cfg["samples"])}
    assert len(data) == {"smoke": 6, "regression": 72, "A": 12221}[cfg["samples"][0]]
    assert cfg["audit"] == (len(data) != 12221)
    r01 = info("R01")[0]
    assert r01.name in frozen["parent_run_ids"] and cfg["cache_run"] == (None if cfg["audit"] else r01.name)
    parents = witnesses(frozen, data, {"R19": [PARENT]})
    cache = get_cache(r01.name)
    prior = {}
    if cfg["repeat_parent"]:
        assert cfg["repeat_parent"] in cfg["requires"]
        for path in select_paths([cfg["repeat_parent"]]):
            for row in readlines(path):
                if row["arm"] in cfg["arms"]:
                    key = row["id"], row["arm"]
                    assert key not in prior and key[0] in data
                    prior[key] = row
    repeated = len(prior)
    assert repeated == len(cfg["arms"])*{6: 0, 72: 6, 12221: 72}[len(data)]
    totals = defaultdict(Counter)
    high = 0
    for path in sorted(root.glob("attempt-001/*/predictions.jsonl")):
        stream = iter(readlines(path))
        for first in stream:
            sid = first["id"]
            item, base = data[sid], parents.pop(sid)[PARENT]
            group = {}
            for i, name in enumerate(cfg["arms"]):
                row = next(stream) if i else first
                assert row["id"] == sid and row["arm"] == name and row["sha256"] == item["sha256"]
                if cfg["audit"]:
                    assert row["readout_arm"] == name
                if (sid, name) in prior:
                    old = prior.pop((sid, name))
                    assert all(old[k] == row[k] for k in old.keys() | row.keys() if k != "readout_arm")
                group[name] = row
            h = base["branch"] == "H"
            verify(group, base, cache_a(item, base, cache) if h else None)
            high += int(h)
            role = item["role"]
            bucket = item["dataset"], item["product"], role, label(item) if role == "A" else role, base["branch"]
            for name, row in group.items():
                totals[(*bucket, name)].update(images=1, **({k: row[k] for k in METRICS} if h else {}))
    assert not parents and not prior
    assert sum(x["images"] for x in totals.values()) == len(data)*len(cfg["arms"])
    assert sum(x["pairs"] for x in totals.values()) == high*96*len(cfg["arms"])
    if not cfg["audit"]:
        assert high == 2922
    path = root / "arm_checks.json"
    keys = ("dataset", "product", "role", "size", "branch", "arm")
    put(path, dict(images=len(data), repeated=repeated, high=high, low=len(data)-high,
                   summary=[dict(zip(keys, key, strict=True), **v) for key, v in sorted(totals.items())]))
    return dict(arm_rows=len(data)*len(cfg["arms"]), repeated=repeated, arm_checks=sha(path),
                independently_ranked=high, low_identical=len(data)-high)
