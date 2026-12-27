"""R94 same-card factorial timing on accepted A requests. No quality rescoring."""
from collections import Counter
import csv
import math
import os
from pathlib import Path
import sys

import numpy as np

from clock_effects import pools
import overlap_verify as ov
import paired


CELLS = ["r94_00", "r94_10", "r94_01", "r94_11"]
PARENT = "r69_mad"
PAIRS = ([[a, PARENT] for a in CELLS] + [[a, CELLS[0]] for a in CELLS[1:]]
         + [[CELLS[3], CELLS[1]], [CELLS[3], CELLS[2]], [CELLS[1], CELLS[2]]])
FILES = ["summary.json", "effects.csv", "pairs.csv", "arms.csv", "audit.json"]
QUANTILES = ("p50", "p95")


def config(tag="TA05"):
    assert tag.startswith("TA05") and tag.isalnum()
    return dict(name="D"+tag+"f", kind="analysis", program="overlap_effects.py",
                decision="records/R94.md", parents=[tag, "S"+tag], timing=[tag], pred=[],
                samples=["latency_A"], outputs=FILES, reserve_bytes=30_000_000,
                code=["paired.py", "clock_effects.py", "cadence.py", "health.py",
                      "overlap_verify.py", "test_overlap_effects.py", "OVERLAP_EFFECTS.md",
                      "STATS.md", "records/TA00.md"],
                cells=CELLS, pairs=PAIRS, seed=42, resamples=2000)


def contrasts(cells):
    a, b, c, d = cells
    return dict(upload=((b-a)+(d-c))/2, search=((c-a)+(d-b))/2,
                interaction=(d-b)-(c-a))


def _stats(x, prefix=""):
    """Original, bootstrap interval, delete-one extrema, descriptive pass points."""
    v, fwd, rev = x
    ci = paired.interval(v)
    deleted = v[paired.BASE:]
    assert ci["valid"] == paired.REPS and len(deleted) and np.isfinite(v).all()
    ci.update(delete_min=float(deleted.min()), delete_max=float(deleted.max()),
              forward=float(fwd), reverse=float(rev))
    return {prefix+k: value for k, value in ci.items()}


def _unstable(v):
    return [limit for limit in (.90, .95, 1.05)
            if np.any((v[paired.BASE:] <= limit) != (v[0] <= limit))]


def _primary(q):
    """Joint rule on the mixed pool only. No multiplicity or promotion inference."""
    base, _, _, joint = CELLS
    r50, r95 = (q[joint, p][0]/q[PARENT, p][0] for p in QUANTILES)
    d50, d95 = (q[joint, p][0]-q[base, p][0] for p in QUANTILES)
    result = (r50 <= .95) & (r95 <= 1.05) & (d50 < 0)
    return dict(candidate=joint, reference=PARENT, wrapper=base,
                p50_ratio=float(r50[0]), p95_ratio=float(r95[0]),
                p50_vs_00_ms=float(d50[0]), p95_vs_00_ms=float(d95[0]),
                median_ok=bool(r50[0] <= .95), tail_ok=bool(r95[0] <= 1.05),
                net_median_saved=bool(d50[0] < 0), net_tail_saved=bool(d95[0] < 0),
                point_pass=bool(result[0]),
                delete_flips=int(np.sum(result[paired.BASE:] != result[0])))


def _arm(part, w, records, baseline, run):
    ds, a = baseline["dataset"], baseline["arm"]
    ms = np.asarray([r["ms"] for r in records], dtype=float)
    transfers = [r["bank_bytes"] for r in records]
    assert len(ms) == 2*len(part) and np.isfinite(ms).all() and ms.min() > 0
    assert len({r["all_products_bytes"] for r in records}) == 1
    vals = paired.quantiles(ms, w)
    singles = np.percentile(ms.reshape(-1, 2), [50, 95], axis=0)
    tail = {r["group_id"] for r, high in zip(part, ms.reshape(-1, 2).max(1), strict=True)
            if high >= vals["p95"][0]}
    counts = dict(dataset=ds, arm=a, images=len(part), groups=len(w)-paired.BASE,
                  observations=len(ms), p95_tail_groups=len(tail),
                  peak_bytes=max(r["peak_bytes"] for r in records),
                  transfer_peak_bytes=max(transfers), transfer_mean_bytes=sum(transfers)/len(ms),
                  resident_bytes=records[0]["all_products_bytes"])
    assert baseline == dict(**counts, **{p: paired.interval(v) for p, v in vals.items()}), (ds, a)
    if ds == "mixed":
        ref = run["timings"][a]
        assert run["peak"][a] == counts["peak_bytes"] and run["resident"][a] == counts["resident_bytes"]
        assert math.isclose(ref["p50"], vals["p50"][0], rel_tol=0, abs_tol=1e-10)
        assert ref["observed"] == len(ms) and (ref["ms_min"], ref["ms_max"]) == (ms.min(), ms.max())
        assert (ref["transfer_min"], ref["transfer_max"], ref["transfer_mean"]) == (
            min(transfers), max(transfers), counts["transfer_mean_bytes"])
    assert np.allclose([vals[p][0] for p in QUANTILES], np.percentile(ms, [50, 95]), rtol=0, atol=1e-10)
    return counts, {p: (vals[p], *singles[i]) for i, p in enumerate(QUANTILES)}


def analyze(rows, data, score, run, stop=lambda: None):
    """Use the same image-group draws for all arms, both passes and the mixed pool."""
    d = score["design"]
    paired.design(d)
    arms = d.get("timed_arms", d["arms"])
    assert len(set(arms)) == len(arms) and set(arms) == set(run["timings"]) <= set(d["arms"])
    assert all(pair in d["pairs"] for pair in PAIRS) and set([PARENT, *CELLS]) <= set(arms)
    assert (score["split"], score["seed"], score["resamples"]) == ("A", paired.SEED, paired.REPS)
    assert (paired.SEED, paired.REPS, paired.BASE) == (42, 2000, 2001)
    ids = [r["id"] for r in rows]
    assert ids == sorted(data) and run["quality_matches"] == run["paired"] == len(ids)*len(arms)
    expected = {(j, a) for j in (0, 1) for a in arms}
    assert all(set(data[i]) == expected for i in ids)
    observed = {(r["dataset"], r["arm"]): r for r in score["timing"]}
    ratios = {(r["dataset"], r["candidate"], r["reference"]): r for r in score["ratios"]}
    all_pairs = [(a, b) for a, b in d["pairs"] if a in arms and b in arms]
    assert len(observed) == len(score["timing"]) == 3*len(arms)
    assert len(ratios) == len(score["ratios"]) == 3*len(all_pairs)
    effects, pairs, points = [], [], []
    primary = None
    for ds, part, w in pools(rows):
        stop()
        q = {}
        scope = dict(dataset=ds, images=len(part), observations=2*len(part), groups=len(w)-paired.BASE)
        for a in arms:
            records = [data[r["id"]][j, a] for r in part for j in (0, 1)]
            counts, values = _arm(part, w, records, observed[ds, a], run)
            for p, value in values.items():
                q[a, p] = value
                points.append(dict(**counts, quantile=p, **_stats(value, "ms_")))
        for p in QUANTILES:
            # A single draw gives four arm quantiles. Combine within the draw.
            values = [contrasts([q[a, p][i] for a in CELLS]) for i in range(3)]
            for name in values[0]:
                x = [v[name] for v in values]
                effects.append(dict(**scope, quantile=p, effect=name, **_stats(x, "ms_")))
            for a, b in all_pairs:
                left, right = q[a, p], q[b, p]
                ratio = [x/y for x, y in zip(left, right, strict=True)]
                ref = ratios[ds, a, b]
                assert paired.interval(ratio[0]) == ref[p], (ds, p, a, b)
                unstable = _unstable(ratio[0])
                assert unstable == ref["delete_unstable"][p], (ds, p, a, b)
                if [a, b] in PAIRS:
                    diff = [x-y for x, y in zip(left, right, strict=True)]
                    pairs.append(dict(**scope, quantile=p, candidate=a, reference=b,
                                      **_stats(diff, "ms_"), **_stats(ratio, "ratio_"),
                                      delete_unstable="|".join(f"{x:.2f}" for x in unstable)))
        if ds == "mixed":
            primary = _primary(q)
    assert primary is not None and len(pairs) == 6*len(PAIRS) and len(effects) == 18
    return dict(primary=primary, effects=effects, pairs=pairs, arms=points)


def check_requests(rows, data, arms, setup):
    """Require identical algorithm, inputs and readout on every same-request path."""
    assert CELLS == ov.ARMS and PARENT == ov.PARENT
    for row in rows:
        sid = row["id"]
        anchor = data[sid][0, PARENT]
        for j in (0, 1):
            for a in arms:
                r = data[sid][j, a]
                assert (r["arm"], r["pass_id"], r["id"], r["role"]) == (a, j, sid, "A")
                assert (r["uuid"], r["pid"]) == (setup["uuid"], setup["pid"])
                assert r["sha256"] == row["sha256"] and r["ms"] == (r["end_ns"]-r["start_ns"])/1e6
                if a in CELLS or a == PARENT:
                    ov._same(r, anchor, ov.COMMON | {"all_products_bytes"})


def run(path):
    import study as st
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    path = Path(path)
    state = st.get(path)
    cfg = state["config"]
    tag, score_tag = cfg["parents"]
    assert cfg == config(tag)
    root, frozen, status, files = st.info(tag)
    scoring, scored, receipt, _ = st.info(score_tag)
    assert state["parents"] == [root.name, scoring.name]
    assert state["receipts"] == {tag: status["receipt"], score_tag: receipt["receipt"]}
    assert scored["receipts"][tag] == status["receipt"] and root.name in scored["parents"]
    t, s = frozen["config"], scored["config"]
    assert t["stage"] == "latency" and t["pool"] == "latency_A" and t["cache"] == "pinned_host"
    assert t["max_workers"] == 1 and t["warmup"] == 10 and t["passes"] == 2
    assert t["quality"][PARENT] == "R69"
    quality, = {t["quality"][a] for a in CELLS}
    qr,qf,qs = st.state_for(quality)
    assert qf["config"]["round"]=="R94" and qf["config"]["level"]=="complete"
    assert qs["status"]=="verified" and qs["receipt"]==scored["receipts"][quality]==st.sha(qr/"review.json")
    assert qr.name in frozen["parent_run_ids"]
    assert s["kind"] == "score-only" and s["program"] == "paired.py" and s["timing"] == [tag]
    assert set(t["quality"].values()) <= set(s["pred"])
    assert scored["code"]["paired.py"] == state["code"]["paired.py"] == st.sha(st.E/"paired.py")
    lock = st.manifest("latency_A")
    assert st.sha(lock) == state["samples"]["latency_A"] == frozen["samples"]["latency_A"] == scored["samples"]["latency_A"]
    score_path = st.path_for(score_tag, "out/summary.json")
    audit_path = st.path_for(score_tag, "out/audit.json")
    run_path = root/"summary.json"
    assert st.sha(run_path) == st.get(root/"review.json")["details"]["time_summary"]
    work = root/"attempt-001/shard-00"
    done = st.get(work/"done.json")
    assert files == [str(work/"timings.jsonl")]
    sources = [score_path, audit_path, run_path, lock, work/"done.json"]
    for p in (work/"timings.jsonl", work/"setup.json"):
        assert st.sha(p) == done["files"][str(p)]["sha256"]
        sources.append(p)
    evidence = [paired.digest(p) for p in sources]
    audit = st.get(audit_path)
    assert evidence[0] in audit["outputs"] and all(evidence[i] in audit["inputs"] for i in (3, 5))
    setup = st.get(work/"setup.json")
    assert "RTX 3090" in setup["device"] and setup["scopes"]["batch"] == 1
    summary, timing = st.get(score_path), st.get(run_path)
    assert timing["resident"] == setup["resident_bytes"]
    ids = {r["id"]: r for r in paired.records([lock])}
    rows, arms, data = paired.timing_data(ids, summary["design"], lock, files)
    assert Counter(r["dataset"] for r in rows) == {"MVTec": 100, "VisA": 100}
    assert arms == sorted(t["arms"]) and done["arms"] == t["arms"]
    assert done["images"] == 200 and done["rows"] == 400*len(arms) and done["warm"] == 10*len(arms)
    st.check_stop()
    check_requests(rows, data, arms, setup)
    result = analyze(rows, data, summary, timing, st.check_stop)
    st.check_stop()
    out = path.parent/"out"
    out.mkdir()
    for name in ("effects", "pairs", "arms"):
        records = result[name]
        with (out/(name+".csv")).open("x", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, list(records[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
    st.put(out/"summary.json", dict(timing=tag, score=score_tag, cells=CELLS, parent=PARENT,
                                   seed=42, resamples=2000, unit="ms", filter="all", split="A",
                                   images=len(ids), observations_per_arm=2*len(ids), uuid=setup["uuid"],
                                   quality_matches=timing["quality_matches"],
                                   verified_ratio_rows=len(summary["ratios"]), **result))
    assert evidence == [paired.digest(p) for p in sources]
    st.put(out/"audit.json", dict(receipts=state["receipts"], inputs=evidence,
                                 outputs=[paired.digest(out/f) for f in FILES if f != "audit.json"]))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
