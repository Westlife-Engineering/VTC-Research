"""D100. Ordered pairs of normal images vote about the same query patch."""
from collections import Counter
from hashlib import sha256
import os
from typing import NamedTuple

import numpy as np


FIELDS = ("vote16", "vote8", "split16", "shift16", "mean16", "nearest16", "vote16_n8")
PARENTS = ("D01", "D09", "Q09", "R00a1", "R01", "D95", "D96")
PATCHES = 576*4


def _sha(x):
    return sha256(memoryview(np.ascontiguousarray(x)).cast("B")).hexdigest()


def envelope(d):
    """D09[normal query k, donor i, patch] -> H[k,i]. Leave the diagonal masked."""
    n = len(d)
    assert d.dtype == np.float32 and d.shape == (n, n, PATCHES) and n >= 2
    ii = np.arange(n)
    assert np.isposinf(d[ii, ii]).all() and d.min() >= 0
    h = d.max(-1)
    assert h[~np.eye(n, dtype=bool)].max() <= 2
    return h


def rulers(h):
    """Sort the n-1 normal maxima for each *column* of H."""
    n = len(h)
    assert h.shape == (n, n) and n >= 2 and h.dtype == np.float32
    assert np.isposinf(h.diagonal()).all()
    t = np.sort(h.T, axis=1)[:, :-1].copy()
    assert 0 <= t.min() <= t.max() <= 2
    return t


def votes(d, t):
    """Strict votes. A donor gets no credit for equalling a normal maximum."""
    n = len(d)
    assert d.shape == (n, PATCHES) and t.shape == (n, n-1)
    assert d.dtype == t.dtype == np.float32 and 0 <= d.min() <= d.max() <= 2
    out = np.empty(d.shape, dtype=np.int16)
    for i in range(n):
        out[i] = t[i].searchsorted(d[i], side="left")
    return out


def displaced(delta):
    """Gather offsets for a positive toroidal roll on cells, preserving each 2x2 group."""
    assert delta.ndim == 2 and delta.shape[1] == 2 and delta.dtype.kind == "i"
    assert 0 <= delta.min() <= delta.max() < 24
    y, x = np.divmod(np.arange(576), 24)
    return ((y-delta[:, :1]) % 24)*24 + (x-delta[:, 1:]) % 24


class Plan(NamedTuple):
    t8: np.ndarray
    t16: np.ndarray
    prefix: np.ndarray
    small: np.ndarray
    gather: np.ndarray


def plan(h8, h16, prefix, delta):
    n = len(h16)
    assert len(h8) == len(delta) == n and 8 <= n <= 32
    idx = np.asarray(prefix)
    assert idx.dtype.kind in "iu" and idx.shape == (8,) and np.all(idx[1:] > idx[:-1])
    assert 0 <= idx[0] and idx[-1] < n
    return Plan(rulers(h8), rulers(h16), idx, rulers(h16[np.ix_(idx, idx)]), displaced(delta))


def score(d8, d16, model):
    """One query. Input FP32 distances, each [n,2304] in merger-cell, corner order."""
    v = votes(d16, model.t16)
    same = v.sum(0).max()
    split = v.max(1).sum()
    shifted = np.take_along_axis(v.reshape(-1, 576, 4), model.gather[..., None], axis=1)
    shift = shifted.sum(0).max()
    assert 0 <= max(same, shift) <= split <= len(v)*(len(v)-1)
    m = d16.mean(0, dtype=np.float64).max()
    nearest = d16.min(0).max()
    assert nearest <= m
    v8 = votes(d8, model.t8).sum(0).max()
    reduced = votes(d16[model.prefix], model.small).sum(0).max()
    return dict(zip(FIELDS, map(float, (same, v8, split, shift, m, nearest, reduced)), strict=True))


def distances(sim):
    """Use the stored pre-clamp similarities and the original FP32 arithmetic."""
    assert sim.dtype == np.float32 and sim.shape == (len(sim), 576+3*PATCHES)
    mid = sim[:, 576:576+2*PATCHES]
    assert np.abs(mid).max() <= 1.001
    d = np.float32(1) - np.clip(mid, -1., 1.)
    return d[:, :PATCHES], d[:, PATCHES:]


def _parents(st, state):
    from verify_run import state_for
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    base = {"support", "A", "calibration"}
    assert base <= state["samples"].keys() <= base | {"latency_A"}
    assert all(st.sha(st.manifest(k)) == state["samples"][k] for k in base)
    roots, cfg = {}, {}
    for tag in PARENTS:
        if tag in ("Q09", "R00a1", "R01"):
            root, f, status = state_for(tag)
            assert status["status"] == "verified"
            st.registered(root, tag, status["receipt"], "review.json")
        else:
            root, f, status, _ = st.info(tag)
        assert root.name in state["parents"] and status["receipt"] == state["receipts"][tag]
        assert all(state["samples"][k] == v for k, v in f["samples"].items() if k in base)
        roots[tag], cfg[tag] = root, f
    for tag in ("D01", "D09"):
        assert cfg[tag]["receipts"]["R00a1"] == state["receipts"]["R00a1"]
        assert cfg["Q09"]["cpu"][tag] == dict(run_id=roots[tag].name, receipt=state["receipts"][tag])
    assert cfg["D01"]["config"]["seed"] == 42
    assert cfg["Q09"]["config"]["prompt_source"] == roots["R01"].name
    assert cfg["D95"]["receipts"]["R01"] == state["receipts"]["R01"]
    for k in ("D95", "Q09", "R00a1", "R01"):
        assert cfg["D96"]["receipts"][k] == state["receipts"][k]
    return roots


def _models(st, groups, index, previous):
    orders = st.get(st.path_for("D01", "out/orders.json"))
    summary = st.get(st.path_for("D09", "out/summary.json"))
    assert summary["certificate"] == st.sha(st.R/"bank/certified.json")
    taps = summary["products"]
    assert len(groups) == 27 and groups.keys() == orders.keys() == taps.keys() == previous.keys()
    rng = np.random.Generator(np.random.PCG64(42))
    models, report = {}, {}
    for key in sorted(groups):
        st.check_stop()
        n, order, info = len(groups[key]), orders[key], taps[key]
        ids = [r["id"] for r in groups[key]]
        assert n == info["n"] == order["n"] == (12 if key == "MVTec/toothbrush" else 32)
        assert st.digest(ids) == order["ordered_id_hash"] == previous[key]["ids"]
        assert info["normal"] == previous[key]["normal"]
        for j, r in enumerate(groups[key]):
            q = index[r["id"]]
            assert (q["role"], q["key"], q["n"], q["support_index"], q["image"]) == (
                "support", key, n, j, r["sha256"])
            assert q["maxima"] is None
        seq = order["methods"]["random"]["order"]
        entropy = int(st.digest([42, ids]), 16)
        assert seq == np.random.Generator(np.random.PCG64(entropy)).permutation(n).tolist()
        prefix = sorted(seq[:8])
        h = {}
        for layer in (8, 16):
            file = st.path_for("D09", f"out/{key}/tap{layer}.npy")
            assert st.sha(file) == info["taps"][str(layer)]["sha"]
            h[layer] = envelope(np.load(file, allow_pickle=False))
            assert len(h[layer]) == n
        delta = rng.integers(0, 24, size=(n, 2))
        model = models[key] = plan(h[8], h[16], prefix, delta)
        report[key] = dict(n=n, ids=st.digest(ids), prefix=prefix, shifts=delta.tolist(),
                           h8=_sha(h[8]), h16=_sha(h[16]), small=_sha(model.small),
                           tap_sha={str(t): info["taps"][str(t)]["sha"] for t in h})
    return models, report


def _stream(rows, source, models, cache, stop, expand, digest):
    def address(i):
        rec = source.index[rows[i]["id"]]
        return rec["shard"], rec["maxima"]["offset"]

    out = {k: np.full(len(rows), np.nan) for k in FIELDS}
    witness = {k: np.empty(len(rows), np.float64) for k in ("d8", "d16")}
    offsets = Counter()
    for step, i in enumerate(sorted(range(len(rows)), key=address)):
        if step % 128 == 0:
            stop()
        r = rows[i]
        k, sid = r["dataset"]+"/"+r["product"], r["id"]
        rec, parent = source.index[sid], cache[sid]
        assert (rec["id"], rec["key"], rec["role"], rec["image"]) == (sid, k, r["role"], r["sha256"])
        assert rec["support_index"] is None and rec["physical"] == 0 and rec["n"] == len(models[k].t16)
        assert (parent["id"], parent["image"], parent["file"]) == (sid, rec["image"], rec["cached"])
        assert digest(parent["signature"]) == rec["signature"] and parent["signature"]["visual_hash"] == rec["visual"]
        shard, pos = address(i)
        assert pos == offsets[shard]
        sim = source.read(r, full=True)["maxima"]
        offsets[shard] += rec["maxima"]["length"]
        full = expand(sim)
        assert _sha(full) == rec["maps"]
        d8, d16 = distances(sim)
        for j, (name, d) in enumerate((("d8", d8), ("d16", d16)), 1):
            field = d.min(0).reshape(576, 4).max(1)
            assert np.array_equal(field, full[j])
            witness[name][i] = np.partition(field, -2)[-2:].mean(dtype=np.float64)
        values = score(d8, d16, models[k])
        assert values["nearest16"] == full[2].max()
        for name in FIELDS:
            out[name][i] = values[name]
    assert all(np.isfinite(v).all() for v in out.values())
    return out, {k: _sha(v) for k, v in witness.items()}, sum(offsets.values())


def build(state, rows, data):
    """Return uncalibrated scores and provenance. No language output is an input to score()."""
    import study as st
    import runio
    import map_store as maps
    roots = _parents(st, state)
    ids = [r["id"] for r in rows]
    counts = Counter(r["role"] for r in rows)
    assert counts == {"A": 2381, "calibration": 9840}
    assert ids == list(data["ids"]) and len(set(ids)) == len(ids)
    previous = st.get(st.path_for("D96", "out/audit.json"))["fields"]
    assert st.digest(ids) == previous["ids"]
    p = roots["R01"]/"cache_index.json"
    assert previous["cache_index"] == st.sha(p) == st.get(p.parent/"review.json")["details"]["cache_index"]
    cache = st.get(p)
    assert cache.keys() == set(ids)
    refs = runio.rows(["support"])
    with maps.Evidence("Q09") as source:
        assert source.root == roots["Q09"] and st.sha(source.root/"maps.json") == previous["map_index"]
        assert len(refs) == 844 and len(source.index) == 13065
        assert source.index.keys() == set(ids) | {r["id"] for r in refs}
        models, products = _models(st, runio.grouped(refs), source.index, previous["products"])
        out, witness, size = _stream(rows, source, models, cache, st.check_stop, maps.expand, st.digest)
    assert size == previous["maxima_bytes"]
    assert all(previous["scores"][k] == sig for k, sig in witness.items())
    audit = dict(ids=st.digest(ids), roles=dict(counts), fields=list(FIELDS), products=products,
                 scores={k: _sha(v) for k, v in out.items()}, maxima_bytes=size, seed=42,
                 map_index=previous["map_index"], cache_index=previous["cache_index"], d96=witness,
                 receipts={tag: state["receipts"][tag] for tag in PARENTS})
    return out, audit
