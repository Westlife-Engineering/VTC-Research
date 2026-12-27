"""R71. Keep fitted subset properties distinct from actual low-side transfer."""
from collections import Counter,defaultdict
from itertools import combinations
import math
import sys
from control import E,get,sha
from reference_tables import Export
from study import info
from tables import project


METHODS=("random","cover","identity","direction")


def support():
    ex=Export("D71")
    s=ex.source("D71","summary.json")
    orders=ex.source("D71","orders.json")
    data=ex.source("D71","products.csv")
    assert s["rows"]==844*576 and s["threads"]==4 and s["omp_threads"]==[4]
    assert len(data)==4*27 and tuple(s["methods"])==METHODS and len(orders)==27
    assert s["orders_sha"]==ex.sources["D71/orders.json"]["sha256"]
    values={(r["dataset"],r["product"],r["method"]):r for r in data}
    assert len(values)==len(data)
    groups=defaultdict(Counter)
    sub=[]
    for name,x in orders.items():
        d,p=name.split("/",1)
        n=x["n"]
        votes=x["votes"]
        assert len(votes)==n and sum(votes)==5760*n
        m=x["methods"]
        active=list(range(n))
        assert len(x["deletions"])==n-8
        for row in x["deletions"]:
            assert active==row["active"] and row["removed"]==active[row["costs"].index(min(row["costs"]))]
            active.remove(row["removed"])
        assert active==m["direction"]["indices"]
        assert m["identity"]["indices"]==sorted(sorted(range(n),key=lambda j:-votes[j])[:8])
        for method in METHODS:
            r=values[d,p,method]
            t=m[method]
            assert len(set(t["indices"]))==8 and t["indices"]==sorted(t["order"][:8])
            assert t["metrics"]["retained"]==sum(votes[i] for i in t["indices"])
            assert all(str(v)==r[k] for k,v in t["metrics"].items())
            assert t["raw_bytes"]==int(r["raw_bytes"])==8*576*3584*2
            a=t["metrics"]
            g=groups[d,method]
            g.update(products=1,raw_bytes=t["raw_bytes"],references=n)
            g.update({k:v for k,v in a.items() if type(v) is int})
            for k in ("mean_error","mean_excess","mean_second_excess","r00_mean_excess"):
                g[k]+=a[k]*a["rows"]
        for a,b in combinations(METHODS,2):
            left,right=m[a]["metrics"],m[b]["metrics"]
            sub.append(dict(dataset=d,product=p,candidate=b,reference=a,
                        shared=len(set(m[a]["indices"])&set(m[b]["indices"])),
                        **{k:right[k]-left[k] for k in ("retained","none_ten","mean_error","mean_excess","mean_second_excess")}))
    totals=[]
    for (d,m),v in sorted(groups.items()):
        assert v["rows"]==v["references"]*576 and v["slots"]==v["rows"]*10
        for k in ("mean_error","mean_excess","mean_second_excess","r00_mean_excess"):
            v[k]/=v["rows"]
        totals.append(dict(dataset=d,method=m,**v,slot_pct=100*v["retained"]/v["slots"],
                           first_pct=100*v["first_same"]/v["rows"],none_pct=100*v["none_ten"]/v["rows"]))
    ex.add("products",data)
    ex.add("comparisons",sub)
    ex.add("fitted",totals)
    ex.add("numerics",[project(s,"products images rows threads cap neighbors max_direct_gap max_r00_pair_gap binary".split())])
    ex.end()


def online():
    ex=Export("R71")
    root,f,_,_=info("R71")
    path=root/"arm_checks.json"
    review=root/"review.json"
    counts=get(review)["details"]
    assert sha(path)==counts["arm_checks"] and not counts["interference"]
    ex.sources["R71/arm_checks.json"]=dict(source=root.name,review=sha(review),sha256=sha(path))
    d=get(path)
    assert d["repeated"]==288 and d["images"]==12221 and d["low"]==9299 and counts["arm_rows"]==48884
    fit=ex.source("D71","orders.json")
    assert d["methods"]=={k:v["methods"] for k,v in fit.items()}
    assert f["config"]["arms"]==["r71_"+m for m in METHODS]
    for kind in ("summary","products","strata"):
        table=d[kind]
        assert sum(r["images"] for r in table)==48884 and sum(r["low"] for r in table)==4*9299
        for r in table:
            if not r["low"]:continue
            assert r["slots"]==r["low"]*5760 and r["selected"]==r["low"]*192
            assert r["slots_same"]<=r["slots_present"] and 0<=r["direction_error"]<=2
            assert r["retained"]==r["slots_same"]/r["slots"]
        if kind!="strata":ex.add(kind,table)
    by_group=defaultdict(Counter)
    for r in d["summary"]:
        for k,v in r.items():
            if type(v) in (float,int):
                by_group[r["dataset"],r["role"],r["arm"]][k]+=v
    key="images low high slots cells valid slots_present slots_same slots_rank first_same loss_sum shared selected set_changed".split()
    def mean(t):
        for (dataset,role,arm),v in sorted(t.items()):
            yield dict(dataset=dataset,role=role,arm=arm,**project(v,key),
                       slot_pct=100*v["slots_same"]/v["slots"],first_pct=100*v["first_same"]/v["cells"],
                       direction=v["loss_sum"]/v["valid"],selection_pct=100*v["shared"]/v["selected"])
    ex.add("actual",mean(by_group))
    ex.end()


if __name__=="__main__":
    for mode in sys.argv[1:]:
        {"D71":support,"R71":online}[mode]()
