"""D126j. Common-mask timing contrasts on the accepted paired A roster."""
from __future__ import annotations

import csv
from pathlib import Path
import sys

import numpy as np

from clock_effects import pools
import mask_plan as plan
import paired as p
from paired import check
import timing_sensitivity as event_study


TABLES = ("pairs", "sensitivity", "relative", "decision", "arms")
Q = ("p50", "p95")


def config(name="D126j", clock="TA10", event="DTA10e"):
    return dict(name=name, kind="analysis", program="mask_effects.py", decision=plan.DOC,
                parents=[clock, event], timing=[clock], pred=[], samples=["latency_A"],
                code=["mask_plan.py", "timing_sensitivity.py", "paired.py", "clock_effects.py",
                      "health.py", "cadence.py", "timing_schedule.py", "timing_verify.py", "timing_paths.py",
                      "reference_tables.py", "tables.py", "test_mask_effects.py", "test_timing_sensitivity.py",
                      "MASK_EFFECTS.md", "TIMING_SENSITIVITY.md", plan.CLOCK],
                arms=plan.ARMS, pairs=plan.PAIRS, seed=42, resamples=2000, reserve_bytes=100_000_000,
                outputs=["summary.json", *(t+".csv" for t in TABLES)])


# Scoring uses the exact science, code and event definition sealed before TA10.
CLOCK_FILES = (plan.DOC, plan.CLOCK, "mask_plan.py", "mask_effects.py", "test_mask_effects.py",
               "MASK_EFFECTS.md", "timing_sensitivity.py", "timing_verify.py")


def check_versions(state, frozen, meta):
    for name in ("paired.py", "clock_effects.py", "timing_sensitivity.py"):
        check(state["code"][name] == meta["code"][name], "event code drift: "+name)
    for name in CLOCK_FILES:
        check(state["code"][name] == frozen["code"][name], "timing precommit drift: "+name)
    check(frozen["decision_hash"] == state["code"][plan.CLOCK], "timing decision drift")


def verify_outputs(rows, data, arms, match):
    """Compare both passes and every present implementation of the same underlying algorithm."""
    matched = 0
    for sample in rows:
        sid = sample["id"]
        family = {}
        for arm in arms:
            label = plan.base(arm)
            ref = family.setdefault(label, data[sid][0, label if label in arms else arm])
            for j in (0, 1):
                v = data[sid][j, arm]
                check((v["id"], v["arm"], v["pass_id"], v["role"], v["sha256"]) ==
                      (sid, arm, j, "A", sample["sha256"]), "request identity")
                check(v["grid"] == [24, 24] and v["n"] == 576 and v["text_rows"] == 37, "shape")
                check(v["ms"] == (v["end_ns"]-v["start_ns"])/1e6, "clock units")
                check(v["score"] == v["yes"]-v["no"] and np.isfinite(v["score"]), "raw readout")
                # timing_verify.match compares the score, positions, grid and route.
                # Aliases and distinct mask receipts are validated in mask_checks.
                match(v, ref)
                check((v["bank_bytes"], v["all_products_bytes"]) ==
                      (ref["bank_bytes"], ref["all_products_bytes"]), "different reference payload")
                matched += int(arm != label and label in arms)
    return matched


def flags(events, data):
    """Only the two immediately adjacent samples in the accepted event study can flag a request."""
    warnings = set()
    for r in events:
        edge = r["edge"]
        if edge in ("start", "end") or int(r["pass_id"]) == -1:
            continue
        i, j, a = r["id"], int(r["pass_id"]), r["arm"]
        v = data[i][j, a]
        check(edge in ("pre", "post") and int(r["masked"]) == int(r["reasons"]) & event_study.MASK != 0,
              "unbound warning")
        check(int(r["seq"]) == v["before" if edge == "pre" else "after"]
              and int(r["request"]) == v["request"] and float(r["ms"]) == v["ms"], "wrong event edge")
        warnings.add((i, j, a))
    return warnings


def _ci(name, values):
    return {name+"_"+k: v for k, v in p.interval(values).items()}


def _check_event(row, expected):
    for k in ("observations", "groups", "images", "forward", "reverse"):
        check(row[k] == int(expected[k]), "event denominator "+k)
    for side in ("candidate", "reference", "ratio"):
        for q in Q:
            for field in ("point", "lo", "hi", "valid"):
                k = f"{side}_{q}_{field}"
                v = expected[k]
                check(row[k] == (None if v in (None, "") else float(v)), "event quantile "+k)


def _comparison(ds, a, b, direction, mode, part, w, ms, keep, x, y):
    idx = np.flatnonzero(keep)
    n = keep.reshape(-1, 2).sum(1)
    row = dict(dataset=ds, candidate=a, reference=b, direction=direction, filter=mode,
               observations=len(idx), images=int((n > 0).sum()), groups=len({part[i//2]["group_id"] for i in idx}),
               forward=int(keep[0::2].sum()), reverse=int(keep[1::2].sum()))
    for q in Q:
        for k, v in (("candidate", x[q]), ("reference", y[q]), ("ratio", x[q]/y[q]), ("delta", x[q]-y[q])):
            row.update(_ci(k+"_"+q, v))
    paired = event_study.quantiles(ms[a]-ms[b], w, keep)["p50"]
    row.update(_ci("matched_p50", paired))
    return row


def _relative(ds, direction, quantiles):
    # Same resample across all four cells. Filtered pairs need not have common observations.
    for ref in plan.NATIVE:
        if ref == plan.OVERLAP:
            continue
        src = (plan.OVERLAP, ref, plan.opt(plan.OVERLAP), plan.opt(ref))
        if not all(k in quantiles for k in src):
            continue
        row = dict(dataset=ds, direction=direction, candidate=src[0], reference=ref)
        for q in Q:
            a, b, c, d = (quantiles[k][q] for k in src)
            row.update(_ci("gap_change_"+q, (c-d)-(a-b)))
            row.update(_ci("ratio_change_"+q, c/d-a/b))
        yield row


def analyze(rows, data, warnings, baseline, comparisons, stop=lambda: None):
    """Paired draws keep both passes. Filter only after drawing the whole fixed roster."""
    arms, pairs = (baseline["design"][k] for k in ("arms", "pairs"))
    timed = {(r["dataset"], r["arm"]): r for r in baseline["timing"]}
    ratios = {(r["dataset"], r["candidate"], r["reference"]): r for r in baseline["ratios"]}
    expected = {(r["dataset"], r["candidate"], r["reference"], r["filter"]): r for r in comparisons}
    check(len(expected) == len(comparisons) == 9*len(pairs), "wrong event rows")
    out = dict(pairs=[], sensitivity=[], relative=[], arms=[])
    for ds, part, w in pools(rows):
        order = [(r["id"], j) for r in part for j in (0, 1)]
        ms = {a: np.array([data[i][j, a]["ms"] for i, j in order], float) for a in arms}
        flags_ = {a: np.array([(i, j, a) in warnings for i, j in order]) for a in arms}
        cache = {}
        def sample(arm, keep):
            key = arm, keep.tobytes()
            if key not in cache:
                cache[key] = event_study.quantiles(ms[arm], w, keep)
            return cache[key]
        for n, direction in enumerate(event_study.DIRECTIONS):
            phase = np.ones(len(order), bool) if not n else np.arange(len(order)) % 2 == n-1
            q = {a: sample(a, phase) for a in arms}
            out["relative"].extend(_relative(ds, direction, q))
            if direction == "both":
                for a in arms:
                    ref = timed.pop((ds, a))
                    check(all(p.interval(q[a][v]) == ref[v] for v in Q), "paired timing drift")
                    peak = max(data[i][j, a]["peak_bytes"] for i, j in order)
                    check(ref["peak_bytes"] == peak and ref["observations"] == len(order), "arm accounting")
                    row = {k: v for k, v in ref.items() if k not in Q}
                    for v in Q:
                        row.update(_ci(v, q[a][v]))
                    out["arms"].append(row)
            for a, b in pairs:
                stop()
                filters = event_study.masks(flags_[a], flags_[b]) if not n else {"all": phase}
                for mode, keep in filters.items():
                    x, y = sample(a, keep), sample(b, keep)
                    row = _comparison(ds, a, b, direction, mode, part, w, ms, keep, x, y)
                    if not n:
                        _check_event(row, expected.pop((ds, a, b, mode)))
                        if mode == "all":
                            ref = ratios.pop((ds, a, b))
                            check(all(p.interval(x[v]/y[v]) == ref[v] for v in Q), "paired ratio drift")
                    out["pairs" if mode == "all" else "sensitivity"].append(row)
    check(not (timed or ratios or expected), "extra rows")
    return out


def decisions(rows, data, contrasts):
    """Check the inclusive 20 ms boundary in integer nanoseconds (two times the median)."""
    def twice_median(arm):
        values = sorted(v["end_ns"]-v["start_ns"] for item in rows for j in (0, 1)
                        for v in (data[item["id"]][j, arm],))
        m = len(rows)
        return values[m-1]+values[m]
    for ref in plan.PROBES:
        arm = plan.opt(ref)
        row, = (r for r in contrasts if (r["dataset"], r["filter"], r["direction"], r["candidate"], r["reference"])
                == ("mixed", "all", "both", arm, ref))
        saving = twice_median(ref)-twice_median(arm)
        check(row["observations"] == 2*len(rows) and abs(row["delta_p50_point"]+saving/2e6) < 1e-9,
              "median boundary")
        check(row["ratio_p50_valid"] == p.REPS, "incomplete main ratio")
        gain = saving >= 40_000_000
        faster = row["ratio_p50_hi"] < 1
        yield dict(candidate=arm, reference=ref, images=len(rows), observations=row["observations"],
                   saved_ms=saving/2e6, at_least_20=gain, ratio_p50=row["ratio_p50_point"],
                   ratio_p50_hi=row["ratio_p50_hi"], below_one=faster, supported=gain and faster)


def main(path):
    import study as st
    from timing_verify import match
    state = st.get(path)
    cfg = state["config"]
    clock, event = cfg["parents"]
    check(cfg == config(state["name"], clock, event) and (p.SEED, p.REPS) == (42, 2000), "wrong study")
    root, frozen, timed, files = st.info(clock)
    aux, meta, scored, _ = st.info(event)
    check(state["parents"] == [root.name, aux.name] and
          state["receipts"] == {clock: timed["receipt"], event: scored["receipt"]}, "receipt drift")
    t = frozen["config"]
    check(t["stage"] == "latency" and t["pool"] == "latency_A" and t["arms"] == plan.ARMS
          and t["health_policy"] == event_study.POLICY, "wrong timing plan")
    check(meta["config"] == event_study.config(clock, event, plan.PAIRS, plan.CLOCK)
          and meta["receipts"] == {clock: timed["receipt"]} and meta["parents"] == [root.name], "event plan")
    check_versions(state, frozen, meta)
    lock = st.manifest("latency_A")
    check(st.sha(lock) == state["samples"]["latency_A"] == meta["samples"]["latency_A"] ==
          frozen["samples"]["latency_A"], "roster drift")
    baseline = st.get(st.path_for(event, "out/summary.json"))
    design = dict(arms=plan.ARMS, timed_arms=plan.ARMS, pairs=plan.PAIRS)
    check(baseline["source"] == root.name and baseline["tag"] == clock and baseline["design"] == design
          and baseline["health"]["status"] == "accepted" and baseline["quality_matches"] == 200*len(plan.ARMS)
          and baseline["mask"] == event_study.MASK and baseline["unit"] == "ms", "event evidence")
    audit = st.get(st.path_for(event, "out/audit.json"))
    check(len(files) == 1 and Path(files[0]).name == "timings.jsonl" and
          p.digest(files[0]) in audit["inputs"] and audit["receipts"] == meta["receipts"], "event source")
    ids = {r["id"]: r for r in p.records([lock])}
    rows, arms, data = p.timing_data(ids, design, lock, files)
    check(arms == sorted(plan.ARMS) and len(rows) == 200, "incomplete roster")
    matches = verify_outputs(rows, data, plan.ARMS, match)
    with st.path_for(event, "out/events.csv").open() as f:
        warnings = flags(csv.DictReader(f), data)
    check(len(warnings) == baseline["warned_requests"], "unmatched warnings")
    with st.path_for(event, "out/pairs.csv").open() as f:
        results = analyze(rows, data, warnings, baseline, list(csv.DictReader(f)), st.check_stop)
    results["decision"] = list(decisions(rows, data, results["pairs"]))
    out = path.parent/"out"
    out.mkdir()
    for key in TABLES:
        event_study.save(out/(key+".csv"), results[key])
    st.put(out/"summary.json", dict(source=root.name, event=aux.name, receipts=state["receipts"],
           split="latency_A", samples=state["samples"], seed=p.SEED, resamples=p.REPS,
           requests=2*len(rows)*len(arms), native_matches=matches, quality_matches=baseline["quality_matches"],
           warned_requests=len(warnings), common=all(r["supported"] for r in results["decision"]),
           counts={k: len(v) for k, v in results.items()}), new=True)


def export(tag="D126j"):
    from reference_tables import Export
    ex = Export(tag)
    summary = ex.source(tag, "summary.json")
    check(summary["split"] == "latency_A", "wrong report")
    for key in TABLES:
        rows = ex.source(tag, key+".csv")
        check(len(rows) == summary["counts"][key], "table drift")
        ex.add(key, rows)
    ex.end()


if __name__ == "__main__":
    if sys.argv[1] == "export":
        from control import lock
        with lock("timing", shared=True):
            export(*sys.argv[2:])
    else:
        main(Path(sys.argv[1]))
