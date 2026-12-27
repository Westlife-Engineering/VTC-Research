"""Compact tables for predeclared comparisons against the unmodified mother only."""
from collections import Counter,defaultdict
import sys
from reference_tables import Export
from tables import project


def parents(code):
    if code=="30":
        import layer_drop as ld
        return {a:ld.MOTHERS[m,h] for a,(t,m,h) in ld.SPECS.items()}
    if code=="05":
        return {f"s{mark}_{op}":b for mark,b in (("p","P61-160510"),("m","merger-only"))
                for op in ("rd_fo","rd_lr","rd","rc","local","schedule","coverage","residual","both")}
    if code=="32":
        from spatial_gate import BASES,SPECS
        return {a:BASES[h] for a,(t,h) in SPECS.items()}
    raise KeyError(code)


def main(code):
    table=parents(code)
    k="I"+code; sc="S"+code
    e=Export(k)
    raw=e.source(k,"summary.json")
    assert raw["score"]==sc and raw["verified_endpoints"]>0
    summary=e.source(sc,"summary.json")
    detail=e.source(sc,"details.json")
    keys="dataset candidate reference size".split()
    cols="images order_change set_change mean_displaced score_change alarm ref_alarm rescued lost same_set_rescued same_set_lost fixed_alarm_flip threshold_only_flip threshold_canceled all_gain all_loss complete_and_missed".split()
    cut={(p["dataset"],p["product"]):p["thresholds"] for p in detail["products"]}
    assert len(cut)==27
    sel=lambda r: table.get(r["candidate"])==r["reference"]
    flow=[project(r,keys+cols) for r in e.source(k,"flow.csv") if sel(r)]
    assert len(flow)==8*len(table)
    e.add("direct",flow)
    values={(r["dataset"],r["arm"]):r for r in summary["quality"]}
    pairs={(r["dataset"],r["candidate"],r["reference"]):r for r in summary["pairs"]}
    main=[]
    for a,b in table.items():
        for d in ("VisA","MVTec"):
            v=values[d,a]
            r=pairs[d,a,b]
            ms=("tiny_recall","recall","fpr")
            changed=[p for (ds,p),ts in cut.items() if ds==d and ts[a]["point"]!=ts[b]["point"]]
            main.append(dict(dataset=d,candidate=a,reference=b,**{m:v["numerator"][m] for m in ms},
                       failed=[m for m in ms if not r["guard"][m]["point_pass"]],
                       interval_flags=[m for m in ms if r["guard"][m]["flags"]],
                       shifted_products=changed))
    e.add("counts",main)
    changed=[]
    for r in e.source(k,"flows_by_product.csv"):
        if sel(r) and int(r["rescued"])+int(r["lost"]):
            ts=cut[r["dataset"],r["product"]]
            a,b=r["candidate"],r["reference"]
            changed.append(dict(**project(r,keys+["product"]+cols),
                            cutoff=ts[a]["point"],parent_cutoff=ts[b]["point"]))
    if changed:e.add("flips",changed)
    arms=[project(r,keys+["previous_action","action"]+cols)
          for r in e.source(k,"flows_by_action.csv") if sel(r)]
    e.add("actions",arms)
    for r in flow:
        if r["size"]=="calibration":continue
        group=[z for z in arms if all(r[k]==z[k] for k in keys)]
        for col in cols:
            if col!="mean_displaced":assert sum(int(z[col]) for z in group)==int(r[col])
    if code=="30":
        g=e.source("G30","summary.json")
        assert g["new_forwards"]==0 and g["images"]==12221
        assert sum(v["n"] for v in g["transitions"])==12221*len(table)
        e.add("gates",g["transitions"])
    e.end()


if __name__=="__main__":
    for item in sys.argv[1:]:main(item)
