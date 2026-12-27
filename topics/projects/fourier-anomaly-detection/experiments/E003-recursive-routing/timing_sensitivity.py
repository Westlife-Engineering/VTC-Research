"""CPU-only paired-event sensitivity for an accepted E003 latency_A experiment."""
from collections import Counter
import csv
import math
import os
from pathlib import Path
import sys

import numpy as np

import cadence
from clock_effects import pools, single_pass
import health
import paired
from timing_schedule import sequence


POLICY = "paired-events-v1"
MASK = 232
MODES = ("all", "pass_clean", "image_clean")
DIRECTIONS = ("both", "forward", "reverse")
FILES = ["summary.json", "pairs.csv", "warnings.csv", "arms.csv", "events.csv", "audit.json"]
EVENTS = ("seq", "edge", "request", "id", "dataset", "arm", "pass_id", "utc", "mono_ns",
          "relative_ms", "temperature", "sm", "power_mw", "reasons", "masked", "ms")


def config(tag, name, pairs, decision):
    pairs = [list(p) for p in pairs]
    assert tag != name and pairs
    paired.design(dict(arms=sorted({a for p in pairs for a in p}), pairs=pairs))
    return dict(name=name, kind="analysis", program="timing_sensitivity.py", decision=decision,
                parents=[tag], pred=[], timing=[tag], samples=["latency_A", "latency_warm"],
                code=["paired.py", "health.py", "clock_effects.py", "cadence.py", "timing_schedule.py",
                      "test_timing_sensitivity.py", "TIMING_SENSITIVITY.md"],
                reserve_bytes=100_000_000, outputs=FILES, seed=42, resamples=2000, pairs=pairs,
                health_policy=POLICY, mask=MASK, filters=list(MODES))


def flags(records, readings, plan, items, uuid, pid):
    """Bind only the two immediate edges to a request. Global edges stay unassigned."""
    assert health.REJECT == MASK and len(readings) == 2*len(records)+2
    first = readings[0]["mono_ns"]
    annotation, events = {}, []
    def event(sample, edge, row=None):
        i = sample["seq"]
        assert readings[i] is sample and (sample["uuid"], sample["pid"]) == (uuid, pid)
        bits = sample["reasons"] & MASK
        if bits:
            r = row or {}
            events.append(dict(seq=i, edge=edge, request=r.get("request"), id=r.get("id"),
                               dataset=items[r["id"]]["dataset"] if row else None, arm=r.get("arm"),
                               pass_id=r.get("pass_id"), ms=r.get("ms"), masked=bits,
                               relative_ms=(sample["mono_ns"]-first)/1e6,
                               **{k: sample[k] for k in ("utc","mono_ns","temperature","sm","power_mw","reasons")}))
        return bool(bits)
    event(readings[0], "start")
    for i, (r, (j, sid, arm)) in enumerate(zip(records, plan, strict=True)):
        assert (r["request"], r["id"], r["pass_id"], r["arm"]) == (i, sid, j, arm)
        assert (r["uuid"], r["pid"]) == (uuid, pid)
        assert (r["sha256"], r["role"]) == (items[sid]["sha256"], items[sid]["role"])
        assert (r["before"], r["after"]) == (2*i+1, 2*i+2)
        pre, post = readings[2*i+1:2*i+3]
        assert pre["mono_ns"] <= r["start_ns"] < r["end_ns"] <= post["mono_ns"]
        assert 0 < r["ms"] == (r["end_ns"]-r["start_ns"])/1e6
        a, b = event(pre, "pre", r), event(post, "post", r)
        key = sid, j, arm
        assert key not in annotation
        annotation[key] = dict(flag=a or b, pre=a, post=b, request=i, ms=r["ms"],
                               pre_cap=bool(pre["reasons"] & 4), post_cap=bool(post["reasons"] & 4),
                               pre_w=pre["power_mw"]/1000, post_w=post["power_mw"]/1000,
                               pre_c=pre["temperature"], post_c=post["temperature"],
                               pre_mhz=pre["sm"], post_mhz=post["sm"])
    event(readings[-1], "end")
    return annotation, events


def percentile(x, p=50):
    return float(np.percentile(x, p)) if len(x) else None


def arm_rows(ds, ids, arm, annotation, *, warm=False):
    """Match a warned request to the opposite clean pass of the very same arm and image."""
    phases = {"warm": (-1,)} if warm else {"both": (0,1), "forward": (0,), "reverse": (1,)}
    for direction, passes in phases.items():
        observations = [(i, j, annotation[i,j,arm]) for i in ids for j in passes]
        for condition in ("all", "flag", "clean"):
            subset = [(i,j,v) for i,j,v in observations if condition == "all" or v["flag"] == (condition == "flag")]
            values = [v for i,j,v in subset]
            ms = [v["ms"] for v in values]
            # One signed contrast per discordant image, indexed by the warned pass.
            matches = [(v["ms"], annotation[i,1-j,arm]["ms"]) for i,j,v in subset
                       if not warm and v["flag"] and not annotation[i,1-j,arm]["flag"]]
            diff = [a-b for a,b in matches]
            diagnostics = {}
            for field in ("pre_c", "post_c", "pre_mhz", "post_mhz", "pre_w", "post_w"):
                x = [v[field] for v in values]
                diagnostics.update({field+"_min": min(x, default=None), field+"_median": percentile(x),
                                    field+"_max": max(x, default=None)})
            yield dict(dataset=ds, arm=arm, direction=direction, condition=condition,
                       requests=len(values), images=len({i for i,j,v in subset}),
                       denominator=len(observations), fraction=len(values)/len(observations) if observations else None,
                       sw_cap=sum(v["pre_cap"] or v["post_cap"] for v in values),
                       pre_sw_cap=sum(v["pre_cap"] for v in values), post_sw_cap=sum(v["post_cap"] for v in values),
                       flagged=sum(v["flag"] for v in values), pre=sum(v["pre"] for v in values),
                       post=sum(v["post"] for v in values), pre_post=sum(v["pre"] and v["post"] for v in values),
                       p50_ms=percentile(ms), p95_ms=percentile(ms,95), matched=len(matches),
                       matched_flag_p50_ms=percentile([a for a,b in matches]),
                       matched_clean_p50_ms=percentile([b for a,b in matches]),
                       matched_delta_p50_ms=percentile(diff), matched_delta_p95_ms=percentile(diff,95),
                       matched_ratio_p50=percentile([a/b for a,b in matches]),
                       matched_slower=sum(x>0 for x in diff), matched_faster=sum(x<0 for x in diff),
                       matched_equal=sum(x==0 for x in diff), **diagnostics)


def masks(left, right):
    """Flat order is image-major, then pass. Never inspect a third arm."""
    assert left.ndim == 1 and left.shape == right.shape and len(left)%2 == 0
    assert left.dtype == right.dtype == bool
    clean = ~(left | right)
    return dict(all=np.ones_like(clean), pass_clean=clean,
                image_clean=np.repeat(clean.reshape(-1,2).all(1), 2))


def quantiles(ms, weights, keep):
    """Use the same full-roster cluster draws after filtering both sides identically."""
    assert len(ms) == len(keep) == 2*weights.shape[1]
    if keep.all():
        return paired.quantiles(ms, weights)
    cols = np.flatnonzero(keep)
    if not len(cols):
        return {p: np.full(len(weights), np.nan) for p in ("p50","p95")}
    return single_pass(ms[cols], weights[:,cols//2])


def asymmetry(ds, a, b, ms, flags_, order):
    left, right = flags_[a], flags_[b]
    sides = {"neither": ~left & ~right, "candidate_only": left & ~right,
             "reference_only": ~left & right, "both": left & right}
    earlier = order[a] < order[b]
    assert np.all(earlier[0::2] != earlier[1::2])
    for j, direction in enumerate(DIRECTIONS):
        phase = np.ones_like(left) if not j else np.arange(len(left))%2 == j-1
        for side, affected in sides.items():
            pick = affected & phase
            x, y = ms[a][pick], ms[b][pick]
            yield dict(dataset=ds, candidate=a, reference=b, direction=direction, side=side,
                       fraction=len(x)/int(phase.sum()),
                       denominator=int(phase.sum()), observations=len(x), candidate_first=int(earlier[pick].sum()),
                       reference_first=int((~earlier[pick]).sum()), candidate_slower=int((x>y).sum()),
                       candidate_faster=int((x<y).sum()), equal=int((x==y).sum()),
                       candidate_p50_ms=percentile(x), reference_p50_ms=percentile(y),
                       paired_delta_p50_ms=percentile(x-y), paired_ratio_p50=percentile(x/y))


def analyze(rows, data, annotation, baseline, stop=lambda: None):
    design = baseline["design"]
    arms, pairs = design["arms"], design["pairs"]
    timed = {(r["dataset"],r["arm"]): r for r in baseline["timing"]}
    ratios = {(r["dataset"],r["candidate"],r["reference"]): r for r in baseline["ratios"]}
    assert len(timed) == len(baseline["timing"]) == 3*len(arms)
    assert len(ratios) == len(baseline["ratios"]) == 3*len(pairs)
    comparisons, warnings, details = [], [], []
    for ds, part, w in pools(rows):
        ids = [r["id"] for r in part]
        ms, alarms, order, cache = {}, {}, {}, {}
        def sample(a, keep):
            key = a, keep.tobytes()
            if key not in cache:
                cache[key] = quantiles(ms[a], w, keep)
            return cache[key]
        for a in arms:
            seq = [annotation[i,j,a] for i in ids for j in (0,1)]
            assert all(x["ms"] == data[i][j,a]["ms"] and x["request"] == data[i][j,a]["request"]
                       for x, (i,j) in zip(seq, ((i,j) for i in ids for j in (0,1)), strict=True))
            ms[a] = np.asarray([x["ms"] for x in seq], float)
            alarms[a] = np.asarray([x["flag"] for x in seq], bool)
            order[a] = np.asarray([x["request"] for x in seq])
            details.extend(arm_rows(ds, ids, a, annotation))
            q = sample(a, np.ones(len(seq), bool))
            ref = timed[ds,a]
            assert (ref["images"],ref["groups"],ref["observations"]) == (len(part),len(w)-paired.BASE,len(seq))
            for p in q:
                assert paired.interval(q[p]) == ref[p], (ds,a,p)
        for a, b in pairs:
            stop()
            warnings.extend(asymmetry(ds, a, b, ms, alarms, order))
            complete = None
            for mode, keep in masks(alarms[a], alarms[b]).items():
                x, y = sample(a, keep), sample(b, keep)
                indices = np.flatnonzero(keep)
                groups = {part[i//2]["group_id"] for i in indices}
                lengths = keep.reshape(-1,2).sum(1)
                values = dict(dataset=ds, candidate=a, reference=b, filter=mode,
                              total=len(keep), observations=len(indices), removed=len(keep)-len(indices),
                              forward=int(keep[0::2].sum()), reverse=int(keep[1::2].sum()),
                              images=int((lengths>0).sum()), groups=len(groups),
                              both_passes=int((lengths==2).sum()), one_pass=int((lengths==1).sum()))
                if mode == "all":
                    complete = {p: x[p]/y[p] for p in x}
                for p in x:
                    ratio = x[p]/y[p]
                    if mode == "all":
                        assert paired.interval(ratio) == ratios[ds,a,b][p], (ds,a,b,p)
                    for field, value in (("candidate",x[p]), ("reference",y[p]), ("ratio",ratio),
                                         ("ratio_minus_all", ratio-complete[p])):
                        ci = paired.interval(value)
                        assert (ci["point"] is None) == (not len(indices))
                        values.update({f"{field}_{p}_{k}": v for k,v in ci.items()})
                for side, arm, result in (("candidate",a,x), ("reference",b,y)):
                    limit = result["p95"][0]
                    values[side+"_p95_tail_groups"] = len({part[i//2]["group_id"] for i in indices
                                                           if ms[arm][i] >= limit})
                comparisons.append(values)
    return comparisons, warnings, details


def save(file, records, columns=None):
    with file.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, columns or list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def main(file):
    from study import get, put, info, manifest, sha, E, check_stop
    from control import digest
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    state = get(file)
    cfg = state["config"]
    tag, = cfg["parents"]
    assert cfg == config(tag, cfg["name"], cfg["pairs"], cfg["decision"])
    assert (paired.REPS, paired.SEED) == (2000,42)
    root, frozen, status, files = info(tag)
    assert state["parents"] == [root.name] and state["receipts"] == {tag: status["receipt"]}
    t = frozen["config"]
    assert t["health_policy"] == POLICY and t["stage"] == "latency" and t["pool"] == "latency_A"
    assert t["max_workers"] == 1 and t["cache"] == "pinned_host" and t["warmup"] == 10 and t["passes"] == 2
    assert not any(t.get(k) for k in ("cache_run", "write_cache", "audit"))
    assert t["samples"] == ["latency_warm","latency_A"] and not (root/"interference.jsonl").exists()
    assert all(sha(E/x) == frozen["code"][x] for x in ("health.py","cadence.py","timing_schedule.py"))
    arms = t["arms"]
    design = dict(arms=arms, timed_arms=arms, pairs=cfg["pairs"])
    paired.design(design)
    lock, warm = map(manifest, cfg["samples"])
    for path, key in zip((lock,warm),cfg["samples"],strict=True):
        assert sha(path) == state["samples"][key] == frozen["samples"][key]
    run_path = root/"summary.json"
    assert sha(run_path) == get(root/"review.json")["details"]["time_summary"]
    run = get(run_path)
    work = root/"attempt-001/shard-00"
    assert files == [str(work/"timings.jsonl")]
    done = get(work/"done.json")
    sources = [run_path, lock, warm, work/"done.json"]
    for name in ("setup.json", "warm.jsonl", "timings.jsonl", "health.jsonl", "health.json"):
        p = work/name
        assert sha(p) == done["files"][str(p)]["sha256"]
        sources.append(p)
    evidence = [paired.digest(p) for p in sources]
    setup = get(work/"setup.json")
    assert "RTX 3090" in setup["device"] and setup["scopes"]["batch"] == 1
    manifest_rows, preheat = (list(paired.records([p])) for p in (lock,warm))
    ids = {r["id"]:r for r in manifest_rows}
    items = {r["id"]:r for r in manifest_rows+preheat}
    assert run["quality_matches"] == run["paired"] == len(ids)*len(arms)
    plan = [(j,sid,a) for j,sid,cycle in sequence(arms, preheat, manifest_rows, "latency_A") for a in cycle]
    assert done["plan"] == setup["plan"] == digest(plan) and done["arms"] == arms
    assert done["images"] == 200 and done["rows"] == 400*len(arms) and done["warm"] == 10*len(arms)
    warm_records = list(paired.records([work/"warm.jsonl"]))
    assert len(warm_records) == done["warm"]
    records = warm_records+list(paired.records(files))
    readings = list(paired.records([work/"health.jsonl"]))
    verified = health.verify(readings, setup["uuid"], setup["pid"], expected_requests=len(plan), policy=POLICY)
    assert verified["status"] == "accepted" and verified["policy"] == POLICY
    assert verified == run["health"] == get(work/"health.json")
    assert cadence.verify(readings,t) == run["cadence"]
    annotation, events = flags(records, readings, plan, items, setup["uuid"], setup["pid"])
    assert len(events) == verified["flags"]
    rows, names, data = paired.timing_data(ids, design, lock, files)
    assert set(names) == set(arms) and len(rows) == 200
    check_stop()
    times, ratios = paired.latency(ids, design, lock, files)
    for row in times:
        if row["dataset"] == "mixed":
            ref = run["timings"][row["arm"]]
            assert ref["observed"] == row["observations"] == 400
            assert math.isclose(ref["p50"], row["p50"]["point"], rel_tol=0, abs_tol=1e-10)
    baseline = dict(design=design, timing=times, ratios=ratios)
    results, warnings, details = analyze(rows, data, annotation, baseline, check_stop)
    for a in arms:
        details.extend(arm_rows("warm", [r["id"] for r in preheat], a, annotation, warm=True))
    check_stop()
    out = file.parent/"out"
    out.mkdir()
    save(out/"pairs.csv", results)
    save(out/"warnings.csv", warnings)
    save(out/"arms.csv", details)
    save(out/"events.csv", events, EVENTS)
    put(out/"summary.json", dict(**baseline, tag=tag, source=root.name, seed=42, resamples=2000,
                                 filters=list(MODES), mask=MASK, unit="ms", health=verified, cadence=run["cadence"],
                                 quality_matches=run["quality_matches"], scope=setup["scopes"],
                                 warned_requests=sum(v["flag"] for (_,j,_),v in annotation.items() if j>=0),
                                 warned_warm=sum(v["flag"] for (_,j,_),v in annotation.items() if j<0),
                                 event_counts=dict(Counter(e["edge"] for e in events)),
                                 pair_rows=len(results), arm_rows=len(details), warning_rows=len(warnings)))
    assert evidence == [paired.digest(p) for p in sources]
    put(out/"audit.json", dict(receipts=state["receipts"], inputs=evidence,
                               outputs=[paired.digest(out/f) for f in FILES if f != "audit.json"]))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
