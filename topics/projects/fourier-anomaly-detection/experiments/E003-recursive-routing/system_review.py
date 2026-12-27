"""Joint engineering guardrails on one complete accepted timing cohort. Descriptive A only."""
from __future__ import annotations

import sys

from control import lock
from reference_tables import Export
from paired import LIMIT, REPS

FULL, P, M = "Full","P61-160510","merger-only"
DATA = ("VisA","MVTec")


def evaluate(summary):
    arms = summary["design"]["timed_arms"]
    assert set((FULL,P,M))<=set(arms) and summary["split"]=="A"
    time = {r["arm"]:r for r in summary["timing"] if r["dataset"]=="mixed"}
    assert set(arms)==set(time)
    clocks = {(r["candidate"],r["reference"]):r for r in summary["ratios"] if r["dataset"]=="mixed"}
    pairs = {(r["dataset"],r["candidate"],r["reference"]):r for r in summary["pairs"]}
    for name in arms:
        t = time[name]
        assert t["observations"]==400 and t["images"]==200
        row = dict(arm=name,p50=t["p50"]["point"],p95=t["p95"]["point"],
                   peak_device_B=t["peak_bytes"],transfer_mean_B=t["transfer_mean_bytes"],
                   host_all_products_B=t["resident_bytes"])
        for ref,alias in ((P,"p61"),(M,"merger")):
            point, ci, stable = [], [], []
            failed = []
            for d in DATA:
                for metric in LIMIT:
                    if name==ref:
                        continue
                    c = pairs[d,name,ref]["guard"][metric]
                    point.append(c["point_pass"])
                    ci.append(c["ci_pass"])
                    stable.append(not c["flags"])
                    if not c["point_pass"]:
                        failed.append(d+"_"+metric)
            row.update({alias+"_points":int(all(point)),alias+"_misses":"|".join(failed),
                        alias+"_intervals":int(all(ci)),alias+"_no_flags":int(all(stable))})
        for ref,alias,cap in ((FULL,"full",.90),(M,"merger",1.05),(P,"p61",1.05)):
            passed, robust, deletion = [], [], []
            for metric,limit in (("p50",cap),("p95",1.05)):
                if name==ref:
                    point = hi = lo = 1.
                    unstable = False
                else:
                    r = clocks[name,ref]
                    cell = r[metric]
                    point, hi, lo = cell["point"],cell["hi"],cell["lo"]
                    assert cell["valid"]==REPS and point == row[metric]/time[ref][metric]["point"]
                    unstable = limit in r["delete_unstable"][metric]
                prefix=alias+"_"+metric
                row.update({prefix:point,prefix+"_hi":hi,prefix+"_lo":lo})
                passed.append(point<=limit)
                robust.append(hi<=limit)
                deletion.append(unstable)
            row[alias+"_time"] = int(all(passed))
            row[alias+"_time_ci"] = int(all(robust))
            row[alias+"_time_deletion_flip"] = int(any(deletion))
        improvements = []
        if name!=M:
            equal = pairs["equal",name,M]
            if equal["tiny_recall"]["point"]>=2.-1e-10:
                improvements.append("tiny")
            if equal["fpr"]["point"]<=-1.+1e-10:
                improvements.append("fpr")
            if row["merger_p50"]<=.95:
                improvements.append("p50")
        # This is a necessary-condition filter only, independent of the structural clause.
        row["metric_advantages_vs_merger"] = "|".join(improvements)
        row["quality_full_time"] = row["p61_points"]*row["full_time"]
        row["necessary"] = row["quality_full_time"]*row["merger_points"]*row["merger_time"]
        yield row


def publish(tag):
    ex = Export(tag+"_screen")
    s = ex.source("S"+tag,"summary.json")
    diagnostics = ex.source("D"+tag+"e","summary.json")
    assert diagnostics["tag"]==tag and diagnostics["seed"]==s["seed"]
    rows = list(evaluate(s))
    ex.add("joint",rows)
    ex.end()
    for k in ("p61_points","full_time","quality_full_time","necessary"):
        print(k,sum(r[k] for r in rows),[r["arm"] for r in rows if r[k]])


if __name__=="__main__":
    with lock("timing",shared=True):
        publish(sys.argv[1])
