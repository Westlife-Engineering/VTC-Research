"""Small checked E003 tables, following the G01 reassessment. Never publish per-image IDs."""
from __future__ import annotations

import sys

from control import lock
from reference_tables import Export


def subset(ex, tag, name, predicate=lambda r:True, keys=None, rename=None, skip=()):
    rows = ex.source(tag,name+".csv")
    selected = [r for r in rows if predicate(r)]
    if keys:
        selected = [{k:r[k] for k in keys} for r in selected]
    elif skip:
        selected = [{k:v for k,v in r.items() if k not in skip} for r in selected]
    ex.add(rename or name,selected)


def event(tag):
    ex = Export(tag)
    meta = ex.source(tag,"summary.json")
    src = meta["tag"]
    assert tag=="D"+src+"e"
    scores = ex.source("S"+src,"summary.json")
    # The event study recomputes the original unfiltered paired analysis independently.
    for k, identity in (("timing",("dataset","arm")),("ratios",("dataset","candidate","reference"))):
        def index(obj):
            r = {tuple(q[s] for s in identity):q for q in obj[k]}
            assert len(r)==len(obj[k])
            return r
        official = index(scores)
        assert all(official[key]==row for key,row in index(meta).items())
    h = meta["health"]
    assert h["status"]=="accepted" and h["policy"]=="paired-events-v1"
    ex.add("overview",[dict(run=meta["source"],device=h["uuid"],mask=meta["mask"],
        measurements=sum(r["observations"] for r in meta["timing"] if r["dataset"]=="mixed"),
        flagged=meta["warned_requests"],warm_flagged=meta["warned_warm"],flag_readings=h["flags"],
        thermal_delta=h["thermal_delta"],quality_matches=meta["quality_matches"])])
    subset(ex,tag,"arms",lambda r:r["direction"] in ("both","warm") and r["condition"]=="all")
    # Per-dataset and order-stratified contrasts and raw event locations stay on the run host.
    subset(ex,tag,"pairs",lambda r:r["dataset"]=="mixed",
           keys=["candidate","reference","filter","observations","removed","groups","images","forward","reverse",
                 *[f"ratio_{m}_{v}" for m in ("p50","p95") for v in ("point","lo","hi","valid")],
                 *[f"ratio_minus_all_{m}_{v}" for m in ("p50","p95") for v in ("point","lo","hi")]])
    subset(ex,tag,"warnings",lambda r:r["direction"]=="both" and r["dataset"]=="mixed")
    # Do not include any image identifiers in the versioned evidence.
    events=ex.source(tag,"events.csv")
    assert len(events)==h["flags"]
    if events and len(events)<=160:
        ex.add("boundaries",({k:r[k] for k in ("edge","request","arm","pass_id","utc","temperature",
                                             "sm","power_mw","masked","ms")} for r in events))
    ex.end()


def study(tag):
    ex = Export(tag)
    ex.source(tag,"summary.json")
    if tag=="D95":
        for n in ("limits","margin"):
            subset(ex,tag,n)
        for n in ("use","opportunity","real"):
            subset(ex,tag,n,lambda r:r["product"]=="*")
        subset(ex,tag,"transitions",lambda r:r["product"]=="*" and
               (r["reference"] in ("X_RO_2_FO","A192","uniform") or
                 r["candidate"] in ("X_RO_2_FO","A192","uniform")))
        subset(ex,tag,"omission",lambda r:r["strict"]=="0" and r["pool"] in ("five","broad","duo","cross")
               and (r["kind"] in ("product","decision","mixed") or
                    (r["kind"]=="fixed_joint" and r["omitted_dataset"]==r["dataset"])))
    elif tag=="D96":
        for n in ("quality","pairs"):
            subset(ex,tag,n)
        for n in ("cost","bounds","transitions"):
            subset(ex,tag,n,lambda r:r["product"]=="*")
        subset(ex,tag,"bounds",lambda r:r["product"]!="*",rename="bounds_product")
        subset(ex,tag,"products",lambda r:r["arm"] in ("PKB_p","P61-160510","d8","d16",
                "pkb_p61","pkb_uniform","d16_uniform","d8_d16","d8_pkb"))
    elif tag=="D97":
        for n in ("coverage","pairs","random"):
            subset(ex,tag,n,lambda r:r["product"]=="ALL" and r["scope"]=="all",skip=["positions"])
        subset(ex,tag,"leave_product",lambda r:r["size"]=="tiny" and int(r["k"])==16)
        subset(ex,tag,"coverage",lambda r:r["product"]!="ALL" and r["scope"]=="all" and
               r["size"]=="tiny" and int(r["k"])==16,rename="products",skip=["positions"])
    elif tag=="D97j":
        for n in ("interaction","pairs"):
            subset(ex,tag,n,lambda r:r["product"]=="ALL" and
                   (r["size"]=="tiny" or r["event"]=="all"))
        subset(ex,tag,"counterexamples",lambda r:r["size"]=="tiny" or r["product"]=="ALL")
    elif tag=="D104j":
        for n in ("arms","pairs","interaction"):
            subset(ex,tag,n,lambda r:r["product"]=="ALL")
        subset(ex,tag,"leave_product",lambda r:r["size"]=="tiny" and
               (r.get("factorial") or r.get("candidate")=="m104_dp_mean"))
        subset(ex,tag,"interaction",lambda r:r["size"]=="tiny" and r["product"]!="ALL",rename="products")
    elif tag=="D105j":
        for n in ("arms","pairs","interaction"):
            subset(ex,tag,n,lambda r:r["product"]=="ALL")
        subset(ex,tag,"leave_product",lambda r:r["size"]=="tiny" and
               (r.get("factorial") or r.get("candidate")=="m105_pos"))
        subset(ex,tag,"interaction",lambda r:r["size"]=="tiny" and r["product"]!="ALL",rename="products")
    elif tag=="D108j":
        for n in ("cells","effects","transitions","attribution"):
            subset(ex,tag,n,lambda r:r["product"]=="ALL")
        subset(ex,tag,"leave_product",lambda r:r["term"] in
               ("W","R","L","total","half_window","half_recovery") and r["mode"]=="own")
        subset(ex,tag,"effects",lambda r:r["term"] in ("W","R","L","total")
               and r["mode"]=="own" and r["product"]!="ALL",rename="products")
    elif tag=="D107":
        for n in ("quality","pairs","bounds","random","cuts"):
            subset(ex,tag,n)
        subset(ex,tag,"omitted",lambda r:r["arm"] in ("d16_AP192_and","adjacent_AP192_and","nonadjacent_AP192_and"))
        subset(ex,tag,"products",lambda r:r["arm"]=="adjacent_AP192_and" and r["size"] in ("tiny","normal","anomaly"))
    elif tag=="D106":
        for n in ("compact","products","leave_one"):
            subset(ex,tag,n)
    elif tag=="D103":
        for n in ("compact","products","support","leave_one"):
            subset(ex,tag,n)
    elif tag=="D102o":
        subset(ex,tag,"compact")
        subset(ex,tag,"fronts",lambda r:r["mode"]=="strict")
        subset(ex,tag,"witnesses",lambda r:r["mode"]=="strict" and
               (r["first"],r["second"]) in (("d16","AP192"),("d8","d16")))
    elif tag in ("D102","D102a"):
        for n in ("quality","pairs","full_auc"):
            subset(ex,tag,n)
        for n in ("cost","flips"):
            subset(ex,tag,n,lambda r:r["product"]=="*")
        subset(ex,tag,"quota",lambda r:r["product"]=="*")
        subset(ex,tag,"cutpoints")
        for n in ("products","omitted"):
            subset(ex,tag,n,lambda r:r["arm"].startswith(("d16_AP192","d8_d16")) or
                   r["arm"] in ("d8","d16","d8d16","P61-160510","AP192"))
    elif tag=="D101":
        for n in ("quality","pairs","stability"):
            subset(ex,tag,n)
        subset(ex,tag,"changes",lambda r:r["product"]=="*")
        for n in ("ties","omitted"):
            subset(ex,tag,n,lambda r:r["arm"].startswith("d8d16") or r["arm"] in
                   ("d8","d8_adapt","d8_sub","d16","d16_adapt","d16_sub"))
    elif tag=="D100":
        for n in ("quality","pairs","ties","quota"):
            subset(ex,tag,n)
        subset(ex,tag,"changes",lambda r:r["product"]=="*")
        subset(ex,tag,"omitted",lambda r:r["arm"].startswith(("vote","shift","split")) or
               r["arm"] in ("d16","nearest16","mean16","P61-160510"))
    elif tag=="D99":
        for n in ("compact","subsets","arms"):
            subset(ex,tag,n)
    elif tag=="D98":
        for n in ("ranks","allocation"):
            subset(ex,tag,n,lambda r:r["product"]=="*")
        subset(ex,tag,"leave_one",lambda r:r["method"]=="high" and r["pair"]=="LF_UB" and r["size"]=="all")
    else:
        raise KeyError(tag)
    ex.end()


if __name__=="__main__":
    with lock("timing",shared=True):
        for item in sys.argv[1:]:
            (event if item.startswith("DT") else study)(item)
