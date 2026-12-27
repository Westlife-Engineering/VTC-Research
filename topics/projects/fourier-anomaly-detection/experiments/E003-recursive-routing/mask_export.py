"""TA10 event summaries. There is no new A quality run for this timing-only comparison."""
from __future__ import annotations

from control import lock
import mask_plan as plan
from reference_tables import Export
from review_tables import subset
from study import info


def publish(event="DTA10e",report="D126j"):
    ex=Export(event)
    base=ex.source(event,"summary.json")
    verified=ex.source(report,"summary.json")
    tag=base["tag"]
    assert tag.startswith("TA10") and event=="D"+tag+"e"
    root,_,status,_=info(event)
    assert verified["split"]=="latency_A" and verified["event"]==root.name
    assert verified["receipts"][event]==status["receipt"] and verified["source"]==base["source"]
    assert base["design"]["arms"]==plan.ARMS and base["design"]["pairs"]==plan.PAIRS
    h=base["health"]
    assert h["status"]=="accepted" and h["policy"]=="paired-events-v1"
    n=sum(r["observations"] for r in base["timing"] if r["dataset"]=="mixed")
    assert n==verified["requests"]==2*base["quality_matches"]==2*verified["quality_matches"]==7200
    assert base["warned_requests"]==verified["warned_requests"]
    # D126j has independently reproduced every original quantile and filter.
    # Assert identity again when packaging the two receipts.
    pairs=ex.source(report,"pairs.csv")+ex.source(report,"sensitivity.csv")
    keys=("dataset","candidate","reference","filter")
    def key(r):
        return tuple(r[k] for k in keys)
    bykey={key(r):r for r in pairs if r["direction"]=="both"}
    raw=ex.source(event,"pairs.csv")
    assert len(bykey)==len(raw)==base["pair_rows"]
    for r in raw:
        control=bykey.pop(key(r))
        for k in ("images","observations","groups","forward","reverse"):
            assert int(r[k])==int(control[k])
        for v in ("candidate","reference","ratio"):
            for q in ("p50","p95"):
                for k in ("point","lo","hi","valid"):
                    col=f"{v}_{q}_{k}"
                    assert r[col]==control[col] or (r[col] and control[col] and float(r[col])==float(control[col]))
    assert not bykey
    ex.add("overview",[dict(run=base["source"],device=h["uuid"],mask=base["mask"],
        measurements=n,flagged=base["warned_requests"],warm_flagged=base["warned_warm"],
        flag_readings=h["flags"],thermal_delta=h["thermal_delta"],quality_matches=base["quality_matches"])])
    subset(ex,event,"arms",lambda r:r["direction"] in ("both","warm") and r["condition"]=="all")
    subset(ex,event,"pairs",lambda r:r["dataset"]=="mixed",
           keys=["candidate","reference","filter","observations","removed","groups","images","forward","reverse",
                 *[f"ratio_{m}_{v}" for m in ("p50","p95") for v in ("point","lo","hi","valid")],
                 *[f"ratio_minus_all_{m}_{v}" for m in ("p50","p95") for v in ("point","lo","hi")]])
    subset(ex,event,"warnings",lambda r:r["direction"]=="both" and r["dataset"]=="mixed")
    events=ex.source(event,"events.csv")
    assert len(events)==h["flags"]
    if 0<len(events)<=160:
        fields=("edge","request","arm","pass_id","utc","temperature","sm","power_mw","masked","ms")
        ex.add("boundaries",({k:r[k] for k in fields} for r in events))
    ex.end()


if __name__=="__main__":
    import sys
    with lock("timing",shared=True):
        publish(*sys.argv[1:])
