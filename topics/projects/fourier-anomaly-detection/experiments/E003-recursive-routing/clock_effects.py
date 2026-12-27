"""Post-acceptance TC03 factorial and pass diagnostics. All effects in milliseconds."""
from collections import Counter, defaultdict
from pathlib import Path
import os
import sys

import numpy as np

import cadence
import health
import paired


CELLS = ["u09_full", "e17_p_no_mean", "m15_p_lf_j", "c18_p_j"]
FILES = ["summary.json", "effects.csv", "orders.csv", "health.csv", "audit.json"]
PASSES = ("both", "forward", "reverse")


def config(tag, score):
    """Return a study.py config. Registration belongs to the caller."""
    assert tag.startswith("TC03") and score != tag
    return dict(name="ETC03", kind="analysis", program="clock_effects.py", decision="CLOCK_EFFECTS.md",
                parents=[tag, score], pred=[], timing=[tag], score=score, samples=["latency_A"],
                code=["paired.py", "health.py", "cadence.py", "tables.py", "test_clock_effects.py",
                      "records/TC00.md", "records/T-cadence.md", "records/T02.md"],
                reserve_bytes=30_000_000, outputs=FILES, cells=CELLS, seed=42, resamples=2000)


def pools(rows):
    """Preserve paired.latency's RNG consumption and pooled delete-one rows."""
    strata = paired.bucket(rows, lambda r: r["dataset"])
    assert sorted(strata) == ["MVTec", "VisA"]
    rng = np.random.default_rng(paired.SEED)
    parts, weights = [], []
    for ds in sorted(strata):
        part = strata[ds]
        w, _, _ = paired.weights(part, rng, timing=True)
        parts.extend(part)
        weights.append(w)
        yield ds, part, w
    a, b = weights
    n = paired.BASE
    pooled = np.vstack([np.hstack([a[:n], b[:n]]),
                        np.hstack([a[n:], np.repeat(b[:1], len(a)-n, axis=0)]),
                        np.hstack([np.repeat(a[:1], len(b)-n, axis=0), b[n:]])])
    yield "mixed", parts, pooled


def single_pass(ms, w):
    """Linear percentiles, one observation per image multiplicity in this pass."""
    order = np.argsort(ms)
    cum = w[:, order].cumsum(axis=1)
    x = ms[order]
    n = cum[:, -1]
    result = {}
    for p in (50, 95):
        rank = np.maximum(n-1, 0) * (p/100)
        left = (cum > np.floor(rank)[:, None]).argmax(1)
        right = (cum > np.ceil(rank)[:, None]).argmax(1)
        value = x[left] + (rank - np.floor(rank)) * (x[right] - x[left])
        result[f"p{p}"] = np.where(n > 0, value, np.nan)
    return result


def contrasts(cells):
    a, b, c, d = cells
    return dict(remove_mean_UB=b-a, remove_mean_J=d-c, replace_UB_with_J_PKB=c-a,
                replace_UB_with_J_no_mean=d-b, joint=d-a,
                mean_removal=((b-a)+(d-c))/2, high_action=((c-a)+(d-b))/2,
                interaction=(d-c)-(b-a))


def columns(values):
    """Rows correspond to pooled observations, forward and reverse quantiles."""
    both, forward, reverse = values
    out = {}
    for key, v in zip((*PASSES, "reverse_minus_forward"), (both, forward, reverse, reverse-forward)):
        out.update({key+"_"+k: val for k, val in paired.interval(v).items()})
    out["opposite_sign"] = bool(forward[0]*reverse[0] < 0)
    return out


def analyze(rows, data, summary):
    """Recompute every scored pooled interval before publishing any diagnostics."""
    design = summary["design"]
    arms = design["arms"]
    assert design["timed_arms"] == arms and design["factorials"]["mean_action"] == CELLS
    assert set(CELLS) <= set(arms) and (summary["resamples"], summary["seed"]) == (paired.REPS, paired.SEED)
    measured = {(r["dataset"], r["arm"]): r for r in summary["timing"]}
    ratios = {(r["dataset"], r["candidate"], r["reference"]): r for r in summary["ratios"]}
    assert len(measured) == len(summary["timing"]) == 3 * len(arms)
    assert len(ratios) == len(summary["ratios"]) == 3 * len(design["pairs"])
    effects, orders = [], []
    for ds, part, w in pools(rows):
        q = {}
        for arm in arms:
            ms = np.array([[data[r["id"]][j, arm]["ms"] for j in (0, 1)] for r in part], float)
            points = [paired.quantiles(ms.ravel(), w), single_pass(ms[:, 0], w), single_pass(ms[:, 1], w)]
            baseline = measured[ds, arm]
            assert baseline["images"] == len(part) and baseline["groups"] == len(w)-paired.BASE
            for p in ("p50", "p95"):
                v = np.stack([x[p] for x in points])
                assert paired.interval(v[0]) == baseline[p], (ds, arm, p)
                q[arm, p] = v
                orders.append(dict(dataset=ds, quantile=p, candidate=arm, reference="", **columns(v)))
        for p in ("p50", "p95"):
            for name, v in contrasts([q[a, p] for a in CELLS]).items():
                effects.append(dict(dataset=ds, quantile=p, effect=name, **columns(v)))
            for a, b in design["pairs"]:
                left, right = q[a, p], q[b, p]
                assert paired.interval(left[0]/right[0]) == ratios[ds, a, b][p], (ds, a, b, p)
                orders.append(dict(dataset=ds, quantile=p, candidate=a, reference=b, **columns(left-right)))
    return effects, orders


def _stats(values):
    out = {}
    for k, v in values.items():
        out[k+"_min"], out[k+"_median"], out[k+"_max"] = min(v), float(np.median(v)), max(v)
    return out


def boundaries(records, readings, datasets, arms):
    """Measure the actual gaps and NVML bookends without adjusting observed times."""
    assert len(readings) == 2*len(records)+2
    panels = defaultdict(lambda: defaultdict(list))
    counts = Counter()
    totals = Counter()
    start, end = {}, {}
    prev = None
    for i, row in enumerate(records):
        a, j = row["arm"], row["pass_id"]
        assert row["request"] == i and (row["before"], row["after"]) == (2*i+1, 2*i+2)
        assert j in (-1, 0, 1) and a in arms
        prior, before, after = readings[2*i:2*i+3]
        left, right = row["start_ns"], row["end_ns"]
        gap = before["mono_ns"] - prior["mono_ns"]
        assert before["mono_ns"] <= left < right <= after["mono_ns"] and gap >= cadence.IDLE_NS
        assert row["ms"] == (right-left)/1e6
        section = "warm" if j == -1 else "measured"
        start.setdefault(section, left)
        end[section] = right
        totals[section] += right-left
        counts[a, j] += 1
        values = dict(gap_ms=gap/1e6, request_ms=row["ms"], bank_h2d_bytes=row["bank_bytes"])
        for k in ("host_scan_min", "host_query_bytes", "saved_bytes", "suffix_bytes"):
            if k in row:
                values[k] = row[k]
        for k in ("suffix_uploaded", "fallback", "early_exit"):
            if k in row:
                values[k] = int(row[k])
        if prev is not None:
            assert left-prev >= gap
            values["between_requests_ms"] = (left-prev)/1e6
        prev = right
        for edge, sample in (("pre", before), ("post", after)):
            values[edge+"_sm_mhz"] = sample["sm"]
            values[edge+"_temp_c"] = sample["temperature"]
            values[edge+"_power_w"] = sample["power_mw"]/1000
        if j == -1:
            assert row["id"] not in datasets and "measured" not in start
            targets = [("warm", "warm")]
        else:
            ds = datasets[row["id"]]
            targets = [(group, phase) for group in (ds, "mixed") for phase in ("both", PASSES[j+1])]
        for group, phase in targets:
            panel = panels[group, phase, a]
            for k, v in values.items():
                panel[k].append(v)
    assert all(counts[a, j] == (10 if j == -1 else len(datasets)) for a in arms for j in (-1, 0, 1))
    rows = [dict(dataset=d, direction=j, arm=a, requests=len(v["request_ms"]),
                 between_requests=len(v.get("between_requests_ms", [])), **_stats(v),
                 **{k+"_sum": sum(v[k]) for k in ("host_scan_min", "host_query_bytes", "bank_h2d_bytes",
                    "saved_bytes", "suffix_bytes", "suffix_uploaded", "fallback", "early_exit") if k in v})
            for (d, j, a), v in sorted(panels.items())]
    span = dict(health_span_ms=(readings[-1]["mono_ns"]-readings[0]["mono_ns"])/1e6,
                prescribed_idle_ms=len(records)*cadence.IDLE_NS/1e6,
                all_request_ms=sum(totals.values())/1e6)
    for key in ("warm", "measured"):
        span[key] = dict(first_start_ns=start[key], last_end_ns=end[key],
                         span_ms=(end[key]-start[key])/1e6, request_ms=totals[key]/1e6)
    return rows, span


def main(file):
    from study import get, put, info, path_for, manifest, sha, E, check_stop
    from tables import output
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    state = get(file)
    cfg = state["config"]
    tag, score = cfg["parents"]
    assert cfg == config(tag, score)
    root, frozen, status, files = info(tag)
    scoring, scored, receipt, _ = info(score)
    assert state["parents"] == [root.name, scoring.name]
    assert state["receipts"] == {tag: status["receipt"], score: receipt["receipt"]}
    assert scored["receipts"][tag] == status["receipt"] and root.name in scored["parents"]
    t, s = frozen["config"], scored["config"]
    assert t["stage"] == "latency" and t["pool"] == "latency_A" and t["round"] == "TC03"
    assert [t["quality"][a] for a in CELLS] == ["U09", "R19", "R19", "R19"]
    assert cadence.prepare(t) == cadence.IDLE_NS and t["max_workers"] == 1
    assert s["program"] == "paired.py" and s["timing"] == [tag] and s["kind"] == "score-only"
    assert set(s["pred"]) == set(t["quality"].values()) and s["parents"] == s["pred"] + [tag]
    assert scored["code"]["paired.py"] == sha(E/"paired.py")
    assert all(sha(E/x) == frozen["code"][x] for x in ("health.py", "cadence.py"))
    lock = manifest("latency_A")
    assert sha(lock) == state["samples"]["latency_A"] == frozen["samples"]["latency_A"] == scored["samples"]["latency_A"]
    score_path = path_for(score, "out/summary.json")
    summary = get(score_path)
    assert summary["split"] == "A" and summary["design"]["arms"] == t["arms"]
    run_path = root/"summary.json"
    assert sha(run_path) == get(root/"review.json")["details"]["time_summary"]
    run = get(run_path)
    assert run["quality_matches"] == 200 * len(t["arms"])
    directory = root/"attempt-001/shard-00"
    done = get(directory/"done.json")
    assert files == [str(directory/"timings.jsonl")]
    sources = [score_path, run_path, lock, directory/"done.json"]
    for name in ("health.jsonl", "warm.jsonl", "timings.jsonl", "setup.json"):
        p = directory/name
        assert sha(p) == done["files"][str(p)]["sha256"]
        sources.append(p)
    evidence = [paired.digest(p) for p in sources]
    setup = get(directory/"setup.json")
    readings = list(paired.records([directory/"health.jsonl"]))
    records = list(paired.records([directory/"warm.jsonl", *files]))
    assert health.verify(readings, setup["uuid"], setup["pid"], expected_requests=len(records)) == run["health"]
    assert cadence.verify(readings, t) == run["cadence"]
    ids = {r["id"]: r for r in paired.records([lock])}
    rows, arms, data = paired.timing_data(ids, summary["design"], lock, files)
    assert len(ids) == 200 and set(arms) == set(t["arms"])
    check_stop()
    diagnostic, span = boundaries(records, readings, {i: r["dataset"] for i, r in ids.items()}, arms)
    effects, orders = analyze(rows, data, summary)
    check_stop()
    out = file.parent/"out"
    out.mkdir()
    for name, values in (("effects", effects), ("orders", orders), ("health", diagnostic)):
        output(out, name, values)
    put(out/"summary.json", dict(timing=tag, score=score, unit="ms", seed=paired.SEED, resamples=paired.REPS,
                                cells=CELLS, arms=t["arms"], matched=run["quality_matches"],
                                cadence=run["cadence"], health=run["health"], boundaries=span,
                                setup={k: setup[k] for k in ("scopes", "bank_s", "model_s")},
                                effects=effects, order_rows=len(orders), health_rows=len(diagnostic)))
    assert evidence == [paired.digest(p) for p in sources]
    put(out/"audit.json", dict(receipts=state["receipts"], inputs=evidence,
                               outputs=[paired.digest(out/f) for f in FILES if f != "audit.json"]))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
