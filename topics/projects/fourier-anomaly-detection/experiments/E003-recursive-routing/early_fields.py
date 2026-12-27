"""D96. Recover six pre-LM scores on the D95 row axis and on ordered LOO support."""
from collections import Counter, defaultdict
from itertools import groupby
import os

import numpy as np

from gate_replay import old, POLICY_SHA, sha_array
from paired import product


FIELDS = ("PKB_p", "PKB_m", "d8", "d16", "d24", "d8d16")
PARENTS = ("D95", "D08", "Q09", "R00a1", "R01")


def _maps(x):
    assert x.dtype == np.float32 and x.ndim == 3 and x.shape[1:] == (4, 576)
    assert len(x) and 0 <= x.min() <= x.max() <= 2
    return np.asarray(x, dtype=np.float64, order="C")


def fit(normal):
    x = _maps(normal)
    return old.fit(x), old.fit(x[:, :1])


def score(maps, fitted):
    x = _maps(maps)
    z = old.standardize(x, fitted[0]["layers"])
    m = old.standardize(x[:, :1], fitted[1]["layers"])

    def risk(standard, params):
        raw, _ = old.pooled_risk(standard.mean(1))
        return old.standardize(raw, params["PKB0131"]) / old.MAD_TO_SD

    def peaks(v):
        return np.partition(v, -2, axis=-1)[..., -2:].mean(-1)

    middle = peaks(x[:, 1:])
    values = (risk(z, fitted[0]), risk(m, fitted[1]), *middle.T, peaks(z[:, 1:3].mean(1)))
    assert all(v.shape == (len(x),) and np.isfinite(v).all() for v in values)
    return {k: np.ascontiguousarray(v) for k, v in zip(FIELDS, values, strict=True)}


def _parents(st, state):
    from verify_run import state_for
    samples = state["samples"]
    required = {"support", "A", "calibration"}
    assert required <= set(samples) <= required | {"latency_A"}
    assert set(PARENTS) <= state["receipts"].keys()
    roots, cfg = {}, {}
    for tag in PARENTS:
        if tag in ("D08", "D95"):
            root, f, status, _ = st.info(tag)
            assert f["receipts"]["R01"] == state["receipts"]["R01"]
        else:
            # The signed R01 index suffices. Do not replay its predictions or load its prompts.
            root, f, status = state_for(tag)
            assert status["status"] == "verified" and status["receipt"] == st.sha(root/"review.json")
            st.registered(root, tag, status["receipt"], "review.json")
        assert root.name in state["parents"] and status["receipt"] == state["receipts"][tag]
        roles = required if tag == "Q09" else ({"support"} if tag == "R00a1" else required-{"support"})
        assert f["samples"] == {k: samples[k] for k in roles}
        roots[tag], cfg[tag] = root, f
    assert cfg["D08"]["receipts"]["G06"] == cfg["D95"]["receipts"]["G06"]
    assert cfg["Q09"]["config"]["prompt_source"] == roots["R01"].name
    cert = st.R/"bank/certified.json"
    assert st.sha(cert) == cfg["R01"]["assets"][str(cert)] == cfg["Q09"]["assets"][str(cert)]
    return roots


def _identity(r, q, n):
    assert (q["id"], q["image"], q["key"], q["role"], q["n"]) == (
        r["id"], r["sha256"], "/".join(product(r)), r["role"], n)
    assert q["physical"] == 0 and not q["subsets"] and not q["merger_check"]


def _support(st, root, index, groups):
    proof = st.get(root/"review.json")["details"]
    cert = st.R/"bank/certified.json"
    assert st.sha(cert) == st.sha(st.R/"runs"/proof["cpu"]/"review.json")
    assert st.sha(root/"products.json") == proof["banks"]
    stamps, locked = st.get(root/"products.json"), st.get(cert)["products"]
    assert stamps.keys() == groups.keys() == locked.keys() and len(groups) == 27
    fitted, support, hashes = {}, {}, {}
    for name, records in groups.items():
        folder, stamp = st.R/"bank"/name, stamps[name]
        assert st.sha(folder/"normal.npy") == stamp["normal"] == locked[name]
        assert st.sha(folder/"verified.json") == stamp["stamp"]
        n = len(records)
        assert n == stamp["images"] == (12 if records[0]["product"] == "toothbrush" else 32)
        refs = st.get(folder/"verified.json")["refs"]
        for i, (r, ref) in enumerate(zip(records, refs, strict=True)):
            q = index[r["id"]]
            _identity(r, q, n)
            assert q["support_index"] == i and q["maxima"] is None and q["maps"] is None
            assert (q["id"], q["image"], q["visual"]) == (ref["id"], ref["image"], ref["visual_hash"])
        x = np.load(folder/"normal.npy", allow_pickle=False)
        assert len(x) == n
        key = product(records[0])
        fitted[key] = fit(x)
        support[key] = score(x, fitted[key])
        hashes[name] = dict(n=n, ids=st.digest([r["id"] for r in records]), normal=locked[name],
                            scores={k: sha_array(v) for k, v in support[key].items()})
    return fitted, support, hashes


def _query(r, q, cached, n, source):
    from control import digest
    from map_store import expand
    _identity(r, q, n)
    assert r["role"] in ("A", "calibration") and q["support_index"] is None
    assert (cached["id"], cached["image"], cached["file"]) == (q["id"], q["image"], q["cached"])
    sig = cached["signature"]
    assert digest(sig) == q["signature"] and sig["visual_hash"] == q["visual"]
    assert (sig["grid"], sig["n"], sig["text_rows"]) == ([24, 24], 576, 37)
    sim = source.read(r, full=True)["maxima"]
    assert len(sim) == n and np.abs(sim).max() <= 1.001
    x = expand(sim)
    assert sha_array(x) == q["maps"]
    assert sha_array(np.clip(sim[0, 2880:5184].reshape(576, 4).max(1), -1., 1.)) == q["template"]
    return x


def _collect(rows, source, cache, fitted, support, stop):
    # Consecutive product runs in physical file order, scattered once to D95 order.
    def address(i):
        q = source.index[rows[i]["id"]]
        return q["shard"], q["maxima"]["offset"]

    scores = {k: np.full(len(rows), np.nan) for k in FIELDS}
    order = sorted(range(len(rows)), key=address)
    offsets = Counter()
    for key, batch in groupby(order, lambda i: product(rows[i])):
        stop()
        ids = list(batch)
        x = np.empty((len(ids), 4, 576), dtype=np.float32)
        n = len(support[key]["PKB_p"])
        for j, i in enumerate(ids):
            r = rows[i]
            q = source.index[r["id"]]
            shard, pos = address(i)
            assert pos == offsets[shard]
            x[j] = _query(r, q, cache[r["id"]], n, source)
            offsets[shard] += q["maxima"]["length"]
        for name, values in score(x, fitted[key]).items():
            scores[name][ids] = values
    assert all(np.isfinite(v).all() for v in scores.values())
    return scores, sum(offsets.values())


def _witness(rows, data, scores, summary):
    # No route parameters are derived from D08. Recover the prior cut and tie counts only.
    assert list(data["cue_names"])[:2] == list(FIELDS[:2])
    assert data["cues"].dtype == np.float64 and len(data["cues"]) == len(rows)
    for j, name in enumerate(FIELDS[:2]):
        assert np.array_equal(scores[name], data["cues"][:, j]), name
    groups = defaultdict(list)
    for i, rec in enumerate(rows):
        groups[product(rec), rec["role"]].append(i)
    seen = set()
    for r in summary["thresholds"]:
        a = r["arm"]
        if a not in FIELDS[:2]:
            continue
        key = r["dataset"], r["product"]
        assert (key, a) not in seen
        seen.add((key, a))
        cal = scores[a][groups[key, "calibration"]]
        query = scores[a][groups[key, "A"]]
        assert len(cal) == r["n_cal"] > 0 and len(query)
        cut = np.sort(cal)[len(cal)-len(cal)//20-1]
        assert cut == r["cut"]["point"] and (cal == cut).sum() == r["equal_cal"]
        assert (cal > cut).sum() == r["over_cal"] and (query == cut).sum() == r["tied_A"]
    assert seen == {(product(r), a) for r in rows for a in FIELDS[:2]}
    return len(seen)


def build(state, rows, data):
    import study as st
    import runio
    from map_store import Evidence
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    roots = _parents(st, state)
    ids = [r["id"] for r in rows]
    assert ids == list(data["ids"]) and len(set(ids)) == len(ids) == 12221
    counts = Counter(r["role"] for r in rows)
    assert counts == {"A": 2381, "calibration": 9840}
    p = roots["R01"]/"cache_index.json"
    assert st.sha(p) == st.get(p.parent/"review.json")["details"]["cache_index"]
    cache = st.get(p)
    assert set(ids) == cache.keys()
    refs = runio.rows(["support"])
    with Evidence("Q09") as source:
        assert roots["Q09"] == source.root and len(source.index) == 13065
        assert source.index.keys() == set(ids) | {r["id"] for r in refs}
        fitted, support, hashes = _support(st, roots["R00a1"], source.index, runio.grouped(refs))
        scores, size = _collect(rows, source, cache, fitted, support, st.check_stop)
    d08 = st.path_for("D08", "out/summary.json")
    checks = _witness(rows, data, scores, st.get(d08))
    audit = dict(products=hashes, roles=dict(counts), support=len(refs), ids=st.digest(ids),
                 scores={k: sha_array(v) for k, v in scores.items()}, policy=POLICY_SHA,
                 pkb_values=2*len(rows), d08_checks=checks, maxima_bytes=size, cache_index=st.sha(p),
                 map_index=st.sha(roots["Q09"]/"maps.json"), d08=st.sha(d08),
                 receipts={k: state["receipts"][k] for k in PARENTS})
    return scores, support, audit
