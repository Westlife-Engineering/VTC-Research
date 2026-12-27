"""D138t. Independent paired timing analysis of full TA11 requests on A."""
import csv
import math
from pathlib import Path
import sys

import mask_effects as old
import packed_plan as plan
import paired as p
from paired import check
import timing_sensitivity as events


TABLES = ("decision", "pairs", "sensitivity", "arms", "precedence")
CLOCK_FILES = (plan.DOC, plan.CLOCK, "packed_plan.py", "packed_times.py", "test_packed_times.py",
               "PACKED_TIMES.md", "mask_effects.py", "clock_effects.py", "timing_sensitivity.py",
               "mask_export.py", "mask_plan.py", "paired.py", "health.py", "timing_verify.py")
SHARED = ("paired.py", "clock_effects.py", "timing_sensitivity.py", "health.py",
          "cadence.py", "timing_schedule.py", plan.CLOCK)


def config(name="D138t", clock="TA11", event="DTA11e"):
    code = sorted((set(CLOCK_FILES) | set(SHARED) | {"timing_paths.py", "reference_tables.py",
                   "review_tables.py", "tables.py"}) - {plan.DOC, "packed_times.py"})
    return dict(name=name, kind="analysis", program="packed_times.py", decision=plan.DOC,
                parents=[clock, event], timing=[clock], pred=[], samples=["latency_A"], code=code,
                arms=plan.ARMS, pairs=[list(pair) for pair in plan.PAIRS], seed=42, resamples=2000,
                reserve_bytes=200_000_000, outputs=["summary.json", *(k+".csv" for k in TABLES)])


def check_versions(state, frozen, meta):
    for name in CLOCK_FILES:
        check(state["code"][name] == frozen["code"][name], "timing code drift: "+name)
    for name in SHARED:
        check(state["code"][name] == meta["code"][name], "event code drift: "+name)
    check(frozen["decision_hash"] == state["code"][plan.CLOCK], "timing decision drift")


def verify_outputs(rows, data, match):
    """Check only repeats within one implementation. Each has its own quality source."""
    repeats = 0
    for sample in rows:
        sid = sample["id"]
        for arm in plan.ARMS:
            first = data[sid][0, arm]
            for j in (0, 1):
                v = data[sid][j, arm]
                check((v["id"], v["arm"], v["pass_id"], v["role"], v["sha256"]) ==
                      (sid, arm, j, "A", sample["sha256"]), "request identity")
                check(v["grid"] == [24, 24] and v["n"] == 576 and v["text_rows"] == 37
                      and v["mask_record"] is not None, "shape or mask receipt")
                check(type(v["end_ns"]) is type(v["start_ns"]) is int and
                      0 < v["ms"] == (v["end_ns"]-v["start_ns"])/1e6, "clock units")
                check(math.isfinite(v["score"]) and v["score"] == v["yes"]-v["no"], "raw readout")
                if j:
                    match(v, first)
                    repeats += 1
    return repeats


def by_position(rows, data):
    """Describe matched savings by within-image position. No gate or causal adjustment."""
    from statistics import median
    timed = sorted((v for record in data.values() for v in record.values()), key=lambda v: v["start_ns"])
    check(len(timed) == len(rows)*2*len(plan.ARMS) and all(
          x["end_ns"] <= y["start_ns"] for x,y in zip(timed, timed[1:])), "precedence order")
    previous = {}
    last = None
    for v in timed:
        previous[v["id"],v["pass_id"],v["arm"]] = last
        last = v["arm"]

    def same(prior, current):
        return prior is not None and (prior in plan.QUALITY) == (current in plan.QUALITY)

    for name in plan.BASE:
        a,b = plan.packed(name), plan.reuse(name)
        groups = {k: [] for k in ("packed_first_slot","reuse_first_slot","neither_first_slot")}
        for r in rows:
            sid = r["id"]
            item = data[sid]
            for j in (0,1):
                first = min(plan.ARMS,key=lambda arm: item[j,arm]["start_ns"])
                key = "packed_first_slot" if first == a else "reuse_first_slot" if first == b else "neither_first_slot"
                prev_a,prev_b = previous[sid,j,a],previous[sid,j,b]
                groups[key].append((sid,j,item[j,b]["ms"]-item[j,a]["ms"],
                                  same(prev_a,a), same(prev_b,b),prev_a is None or prev_b is None))
        for key, obs in groups.items():
            if not obs:
                continue
            save = [v[2] for v in obs]
            yield dict(candidate=a, reference=b, stratum=key, observations=len(obs),
                       images=len({v[0] for v in obs}), forward=sum(v[1]==0 for v in obs),
                       packed_after_packed=sum(v[3] for v in obs), reuse_after_reuse=sum(v[4] for v in obs),
                       previous_unknown=sum(v[5] for v in obs),
                       paired_saved_ms=median(save), packed_faster=sum(x>0 for x in save))


def decisions(rows, data, pairs):
    """Inclusive saving threshold on the difference of two marginal medians."""
    def twice_median(arm):
        ns = sorted(v["end_ns"]-v["start_ns"] for item in rows for j in (0, 1)
                    for v in (data[item["id"]][j, arm],))
        n = len(rows)
        return ns[n-1]+ns[n]

    check(len(plan.BASE) == 3 and set(plan.BASE) == {"Full", "r94_11", "ag_random_16"}, "base methods")
    for method in plan.BASE:
        a, b = plan.packed(method), plan.reuse(method)
        row, = (r for r in pairs if (r["dataset"], r["direction"], r["filter"], r["candidate"], r["reference"])
                == ("mixed", "both", "all", a, b))
        x, y = twice_median(a), twice_median(b)
        saving = y-x
        check(row["observations"] == 2*len(rows) and row["ratio_p50_valid"] == p.REPS, "primary support")
        check(abs(row["delta_p50_point"]+saving/2e6) < 1e-9 and abs(row["ratio_p50_point"]-x/y) < 1e-12,
              "primary medians")
        gain, faster = saving >= 40_000_000, row["ratio_p50_hi"] < 1.
        yield dict(candidate=a, reference=b, images=len(rows), observations=row["observations"],
                   saved_ms=saving/2e6, at_least_20=gain, ratio_p50=row["ratio_p50_point"],
                   ratio_p50_hi=row["ratio_p50_hi"], below_one=faster, supported=gain and faster,
                   ratio_p95=row["ratio_p95_point"], tail_cost=row["ratio_p95_point"] > 1.05)


def analyze(rows, data, warnings, baseline, comparisons, stop=lambda: None):
    pairs = [list(pair) for pair in plan.PAIRS]
    check(baseline["design"] == dict(arms=plan.ARMS, timed_arms=plan.ARMS, pairs=pairs), "event design")
    check(len(plan.ARMS) == 6 and len(pairs) == 9 and
          set(plan.ARMS) == {mode+"__"+a for mode in ("packed", "reuse") for a in plan.BASE}, "arm plan")
    check((len(baseline["timing"]), len(baseline["ratios"])) == (3*len(plan.ARMS), 3*len(pairs)),
          "event table sizes")
    result = old.analyze(rows, data, warnings, baseline, comparisons, stop)
    # TA10 native/reuse factorials cannot occur with only packed/reuse arms.
    check(not result.pop("relative"), "unexpected native arm")
    result["decision"] = list(decisions(rows, data, result["pairs"]))
    result["precedence"] = list(by_position(rows, data))
    return result


def main(path):
    import study as st
    from timing_verify import match
    state = st.get(path)
    cfg = state["config"]
    clock, event = cfg["parents"]
    check(cfg == config(state["name"], clock, event) and (p.SEED, p.REPS) == (42, 2000), "study plan")
    root, frozen, timed, files = st.info(clock)
    aux, meta, scored, _ = st.info(event)
    check(state["parents"] == [root.name, aux.name] and
          state["receipts"] == {clock: timed["receipt"], event: scored["receipt"]}, "receipt drift")
    t = frozen["config"]
    check(t["stage"] == "latency" and t["pool"] == "latency_A" and t["arms"] == plan.ARMS
          and t["health_policy"] == events.POLICY, "timing plan")
    check(meta["config"] == events.config(clock, event, plan.PAIRS, plan.CLOCK)
          and meta["receipts"] == {clock: timed["receipt"]} and meta["parents"] == [root.name], "event plan")
    check_versions(state, frozen, meta)
    roster = st.manifest("latency_A")
    check(st.sha(roster) == state["samples"]["latency_A"] == meta["samples"]["latency_A"] ==
          frozen["samples"]["latency_A"], "roster drift")
    base = st.get(st.path_for(event, "out/summary.json"))
    check(base["source"] == root.name and base["tag"] == clock and base["health"]["status"] == "accepted"
          and base["health"]["policy"] == events.POLICY and base["mask"] == events.MASK and base["unit"] == "ms"
          and (base["seed"], base["resamples"]) == (p.SEED, p.REPS), "event evidence")
    audit = st.get(st.path_for(event, "out/audit.json"))
    check(len(files) == 1 and Path(files[0]).name == "timings.jsonl" and
          p.digest(files[0]) in audit["inputs"] and audit["receipts"] == meta["receipts"], "event inputs")
    ids = {r["id"]: r for r in p.records([roster])}
    rows, arms, data = p.timing_data(ids, base["design"], roster, files)
    check(arms == sorted(plan.ARMS) and len(rows) == 200, "incomplete timing")
    repeats = verify_outputs(rows, data, match)
    check(repeats == base["quality_matches"] == 200*len(arms), "quality coverage")
    with st.path_for(event, "out/events.csv").open() as f:
        edges = list(csv.DictReader(f))
    warnings = old.flags(edges, data)
    check(len(edges) == base["health"]["flags"] and len(warnings) == base["warned_requests"], "event edges")
    with st.path_for(event, "out/pairs.csv").open() as f:
        results = analyze(rows, data, warnings, base, list(csv.DictReader(f)), st.check_stop)
    out = path.parent/"out"
    out.mkdir()
    for k in TABLES:
        events.save(out/(k+".csv"), results[k])
    st.put(out/"summary.json", dict(source=root.name, event=aux.name, clock=clock, event_tag=event,
           receipts=state["receipts"], samples=state["samples"], split="latency_A", seed=p.SEED, resamples=p.REPS,
           requests=2*repeats, repeat_matches=repeats, quality_matches=base["quality_matches"],
           warned_requests=len(warnings), common=all(v["supported"] for v in results["decision"]),
           counts={k: len(v) for k, v in results.items()}), new=True)


def _compare_csv(pairs, original):
    def key(r):
        return tuple(r[k] for k in ("dataset", "candidate", "reference", "filter"))
    lookup = {key(r): r for r in pairs if r["direction"] == "both"}
    check(len(lookup) == len(original) == 9*len(plan.PAIRS), "event comparison count")
    for row in original:
        ref = lookup.pop(key(row))
        values = {k: (None if v == "" else float(v)) for k, v in ref.items()
                  if k not in ("dataset", "candidate", "reference", "direction", "filter")}
        old._check_event(values, row)
    check(not lookup, "missing event comparison")


def export(tag="D138t"):
    from reference_tables import Export
    from review_tables import subset
    from study import info
    report = Export(tag)
    s = report.source(tag, "summary.json")
    event = s["event_tag"]
    ex = Export(event)
    base = ex.source(event, "summary.json")
    root, _, status, _ = info(event)
    h = base["health"]
    check(s["split"] == "latency_A" and s["event"] == root.name and s["receipts"][event] == status["receipt"]
          and s["source"] == base["source"] and s["clock"] == base["tag"], "report parents")
    check(h["status"] == "accepted" and h["policy"] == events.POLICY and
          s["warned_requests"] == base["warned_requests"], "event status")
    n = sum(r["observations"] for r in base["timing"] if r["dataset"] == "mixed")
    check(n == s["requests"] == 2*base["quality_matches"] == 2*s["quality_matches"] == 2400, "requests")
    tables = {k: report.source(tag, k+".csv") for k in TABLES}
    check({k: len(v) for k,v in tables.items()} == s["counts"], "report size")
    ex.source(tag, "summary.json")
    pairs = ex.source(tag, "pairs.csv")+ex.source(tag, "sensitivity.csv")
    raw = ex.source(event, "pairs.csv")
    check(len(raw) == base["pair_rows"], "event table size")
    _compare_csv(pairs, raw)
    for k in TABLES:
        report.add(k, tables[k])
    report.end()
    ex.add("overview", [dict(run=base["source"], device=h["uuid"], mask=base["mask"], measurements=n,
           flagged=base["warned_requests"], warm_flagged=base["warned_warm"], flag_readings=h["flags"],
           thermal_delta=h["thermal_delta"], quality_matches=base["quality_matches"])])
    subset(ex, event, "arms", lambda r: r["direction"] in ("both", "warm") and r["condition"] == "all")
    subset(ex, event, "pairs", lambda r: r["dataset"] == "mixed",
           keys=["candidate","reference","filter","observations","removed","groups","images","forward","reverse",
                 *[f"ratio_{q}_{v}" for q in old.Q for v in ("point","lo","hi","valid")],
                 *[f"ratio_minus_all_{q}_{v}" for q in old.Q for v in ("point","lo","hi")]])
    subset(ex, event, "warnings", lambda r: r["direction"] == "both" and r["dataset"] == "mixed")
    edges = ex.source(event, "events.csv")
    check(len(edges) == h["flags"], "boundary count")
    if 0 < len(edges) <= 160:
        fields = ("edge","request","arm","pass_id","utc","temperature","sm","power_mw","masked","ms")
        ex.add("boundaries", ({k: r[k] for k in fields} for r in edges))
    ex.end()


if __name__ == "__main__":
    if sys.argv[1] == "export":
        from control import lock
        with lock("timing", shared=True):
            export(*sys.argv[2:])
    else:
        main(Path(sys.argv[1]))
