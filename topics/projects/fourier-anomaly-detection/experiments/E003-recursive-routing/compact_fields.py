"""D101f. Single-pass materialization of certified whole-bank distance fields."""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import os
import sys

import numpy as np


PARENTS = ("D95", "D96", "D08", "Q09", "D09", "R00a1", "R01")
SAMPLES = ("support", "A", "calibration")
CHANNELS = ("merger", "layer8", "layer16", "layer24")
FILES = ("x.npy", "support.npy", "audit.json", "summary.json")


def config(name="D101f"):
    return dict(name=name, kind="analysis", program="compact_fields.py", decision="COMPACT_FIELDS.md",
                parents=list(PARENTS), pred=[], samples=list(SAMPLES), outputs=list(FILES),
                code=["test_compact_fields.py", "early_fields.py", "gate_replay.py",
                      "action_matrix.py", "map_store.py", "paired.py"],
                channels=list(CHANNELS), reserve_bytes=300_000_000)


def _hash(x):
    return sha256(memoryview(np.ascontiguousarray(x)).cast("B")).hexdigest()


def _axis(rows, digest):
    ids = [r["id"] for r in rows]
    assert len(set(ids)) == len(ids)
    identity = [[r[k] for k in ("id", "role", "dataset", "product", "group_id", "sha256")] for r in rows]
    return dict(ids=digest(ids), identity=digest(identity), roles=dict(Counter(r["role"] for r in rows)))


def _axes(rows, data, refs, digest):
    q, s = _axis(rows, digest), _axis(refs, digest)
    assert q["roles"] == {"A": 2381, "calibration": 9840} and s["roles"] == {"support": 844}
    assert [r["id"] for r in rows] == list(data["ids"])
    assert not set(data["ids"]).intersection(r["id"] for r in refs)
    assert list(data["cue_names"])[:2] == ["PKB_p", "PKB_m"]
    assert data["cues"].dtype == np.float64 and data["cues"].shape == (len(rows), 3)
    return dict(query=q, support=s, pkb=_hash(data["cues"][:, :2]))


def _indices(rows):
    result = defaultdict(list)
    for i, r in enumerate(rows):
        result[r["dataset"], r["product"]].append(i)
    return dict(result)


def _grouped(x, refs):
    out = {}
    for key, ii in _indices(refs).items():
        # Preserve the manifest order even if a product recurs in disjoint runs.
        a = x[ii[0]:ii[-1]+1] if ii[-1]-ii[0]+1 == len(ii) else x[ii]
        a.flags.writeable = False
        out[key] = a
    return out


def _open(path, count):
    x = np.load(path, allow_pickle=False, mmap_mode="r")
    assert x.shape == (count, 4, 576) and x.dtype == np.dtype("<f4")
    assert x.flags.c_contiguous and not x.flags.writeable and path.stat().st_size == x.offset+x.nbytes
    assert 0 <= x.min() <= x.max() <= 2
    return x


def _stream(x, rows, evidence, cache, groups, query, stop):
    def address(i):
        r = evidence.index[rows[i]["id"]]
        return r["shard"], r["maxima"]["offset"]

    offsets = Counter()
    for step, i in enumerate(sorted(range(len(rows)), key=address)):
        if step % 128 == 0:
            stop()
        row = rows[i]
        sid = row["id"]
        rec = evidence.index[sid]
        shard, pos = address(i)
        assert offsets[shard] == pos
        n = len(groups[row["dataset"], row["product"]])
        x[i] = query(row, rec, cache[sid], n, evidence)
        offsets[shard] += rec["maxima"]["length"]
    return sum(offsets.values())


def _check_scores(x, support, rows, data, prior, path):
    import early_fields as ef
    # Check the persisted FP32 arrays, not just the in-memory values before writing.
    by_product = _indices(rows)
    assert by_product.keys() == support.keys()
    scores = {k: np.full(len(x), np.nan) for k in ef.FIELDS}
    for key, bank in support.items():
        params = ef.fit(bank)
        normal = ef.score(bank, params)
        assert {k: _hash(v) for k, v in normal.items()} == prior["products"]["/".join(key)]["scores"]
        ii = by_product[key]
        for start in range(0, len(ii), 128):
            j = ii[start:start+128]
            for name, v in ef.score(x[j], params).items():
                scores[name][j] = v
    hashes = {k: _hash(v) for k, v in scores.items()}
    assert hashes == prior["scores"]
    with np.load(path, allow_pickle=False) as z:
        assert np.array_equal(z["ids"], data["ids"])
        names, values = list(z["scorers"]), z["readings"]
        assert values.shape == (len(x), len(names)) and values.dtype == np.float64
        assert len(names) == len(set(names))
        for name, sig in hashes.items():
            assert _hash(values[:, names.index(name)]) == sig
    assert _hash(np.column_stack([scores["PKB_p"], scores["PKB_m"]])) == _hash(data["cues"][:, :2])
    return hashes


def _create(path, count):
    return np.lib.format.open_memmap(path, mode="w+", dtype="<f4", shape=(count, 4, 576))


def main(file):
    import study as st
    import action_matrix as am
    import runio
    import early_fields as ef
    from map_store import Evidence
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    state = st.get(file)
    assert state["config"] == config(state["name"])
    assert state["samples"] == {k: st.sha(st.manifest(k)) for k in SAMPLES}
    roots = ef._parents(st, state)
    for tag in ("D09", "D96"):
        root, f, reg, _ = st.info(tag)
        assert root.name in state["parents"] and reg["receipt"] == state["receipts"][tag]
        for name in (("R00a1",) if tag == "D09" else ef.PARENTS):
            assert f["receipts"][name] == state["receipts"][name]
        assert f["samples"]["support"] == state["samples"]["support"]
    previous = st.get(st.path_for("D96", "out/audit.json"))
    prior = previous["fields"]
    assert all(previous["samples"][k] == state["samples"][k] for k in SAMPLES)
    assert prior["receipts"] == {k: state["receipts"][k] for k in ef.PARENTS}
    assert prior["policy"] == ef.POLICY_SHA
    d09 = st.get(st.path_for("D09", "out/summary.json"))
    assert d09["certificate"] == st.sha(st.R/"bank/certified.json") and d09["matched"] == 844*4*576
    rows, data = am.reload("D95")
    refs = runio.rows(["support"])
    axes = _axes(rows, data, refs, st.digest)
    assert axes["query"]["ids"] == prior["ids"] and axes["query"]["roles"] == prior["roles"]
    p = roots["R01"]/"cache_index.json"
    assert prior["cache_index"] == st.sha(p) == st.get(p.parent/"review.json")["details"]["cache_index"]
    cache = st.get(p)
    assert cache.keys() == set(data["ids"])
    out = file.parent/"out"
    out.mkdir()
    groups = _indices(refs)
    with Evidence("Q09") as e:
        assert e.root == roots["Q09"] and prior["map_index"] == st.sha(e.root/"maps.json")
        assert set(e.index) == set(cache) | {r["id"] for r in refs}
        _, _, hashes = ef._support(st, roots["R00a1"], e.index, runio.grouped(refs))
        assert hashes == prior["products"] and hashes.keys() == d09["products"].keys()
        s = _create(out/"support.npy", len(refs))
        for key, idx in groups.items():
            name = "/".join(key)
            rec, folder = d09["products"][name], st.R/"bank"/name
            assert rec["n"] == len(idx) and rec["source"] == st.sha(folder/"verified.json")
            assert rec["normal"] == hashes[name]["normal"] == st.sha(folder/"normal.npy")
            s[idx] = np.load(folder/"normal.npy", allow_pickle=False)
        s.flush()
        del s
        x = _create(out/"x.npy", len(rows))
        size = _stream(x, rows, e, cache, groups, ef._query, st.check_stop)
        assert size == prior["maxima_bytes"]
        x.flush()
        del x
        x = _open(out/"x.npy", len(rows))
        assert all(_hash(x[i]) == e.index[r["id"]]["maps"] for i, r in enumerate(rows))
    s = _open(out/"support.npy", len(refs))
    banks = _grouped(s, refs)
    for key, bank in banks.items():
        assert _hash(bank) == _hash(np.load(st.R/"bank"/"/".join(key)/"normal.npy", allow_pickle=False))
    scores = _check_scores(x, banks, rows, data, prior, st.path_for("D96", "out/scores.npz"))
    files = {p.name: st.sha(p) for p in (out/"x.npy", out/"support.npy")}
    audit = dict(config=state["config"], samples=state["samples"], code=state["code"],
                 parents=state["parents"], receipts=state["receipts"], axes=axes, files=files,
                 rows=len(rows), support=len(refs), products=len(banks), fields=scores,
                 map_index=prior["map_index"], cache_index=prior["cache_index"], maxima_bytes=size)
    st.put(out/"audit.json", audit, new=True)
    st.put(out/"summary.json", dict(channels=list(CHANNELS), rows=len(rows), support=len(s),
           products=len(banks), bytes=x.nbytes+s.nbytes, d96_values=(len(rows)+len(s))*len(scores),
           audit=st.sha(out/"audit.json")), new=True)
    print("verified fields", x.shape, s.shape, "raw bytes", x.nbytes+s.nbytes, flush=True)


def _bind(state, tag, meta, audit):
    assert meta["config"] == config(tag)
    for key in ("config", "samples", "code", "parents", "receipts"):
        assert meta[key] == audit[key]
    for key in ("compact_fields.py", "action_matrix.py", "paired.py"):
        assert meta["code"][key] == state["code"][key]
    for name in PARENTS:
        if name in state["receipts"]:
            assert meta["receipts"][name] == state["receipts"][name]
    assert all(state["samples"][k] == meta["samples"][k] for k in SAMPLES)


def load(state, rows, data, tag="D101f"):
    """Read only the compact arrays, pinned by the calling study's receipt."""
    import study as st
    import runio
    root, meta, record, _ = st.info(tag)
    assert root.name in state["parents"] and state["receipts"][tag] == record["receipt"]
    audit = st.get(st.path_for(tag, "out/audit.json"))
    _bind(state, tag, meta, audit)
    for k in SAMPLES:
        assert meta["samples"][k] == st.sha(st.manifest(k))
    refs = runio.rows(["support"])
    assert audit["axes"] == _axes(rows, data, refs, st.digest)
    outputs = st.get(root/"receipt.json")["outputs"]
    for name in FILES[:2]:
        assert audit["files"][name] == outputs["out/"+name]["sha256"]
    x = _open(st.path_for(tag, "out/x.npy"), len(rows))
    s = _open(st.path_for(tag, "out/support.npy"), len(refs))
    return x, _grouped(s, refs)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
