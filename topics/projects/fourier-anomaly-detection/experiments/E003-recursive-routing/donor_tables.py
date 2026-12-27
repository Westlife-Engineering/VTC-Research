"""Compact R42 per-field probabilities and branch transitions."""
from collections import Counter,defaultdict
from reference_tables import Export,flow_checks,summary


def cells(rows):
    groups=defaultdict(Counter)
    columns=list(rows[0])[6:]
    for row in rows:
        layer=row["layer"]
        for part in (layer,"all"):
            group=(row["dataset"],row["role"],row["size"],row["field"],part)
            groups[group].update({k:float(row[k]) for k in columns})
    for (d,r,s,f,t),c in sorted(groups.items()):
        n=int(c["cells"])
        images=int(c["images"])//(3 if t=="all" else 1)
        assert n==images*(3 if t=="all" else 1)*(2 if f=="peaks" else 576)
        assert abs(c["sum_cross_only"]+c["sum_common"]-c["sum_probability"])<=1.e-6*n
        stats={"p_retain":"sum_probability","p_common":"sum_common","p_cross_only":"sum_cross_only",
               "bottleneck_one":"single_corner","common_any":"same_image","pseudo_common_any":"same_shuffled",
               "retain_eight":"fixed_eight","common_eight":"fixed_eight_joint"}
        names=("supply","intersection","joint_rise","shuffled_rise","joint_eight_rise","shuffled_eight_rise")
        yield dict(dataset=d,role=r,size=s,field=f,layer=t,images=images,cells=n,
                   **{k:100*c[col]/n for k,col in stats.items()},**{k:c[k]/n for k in names})


def gates(rows):
    groups=defaultdict(Counter)
    for row in rows:
        for size in (row["size"],"all"):
            group=(row["dataset"],row["role"],size,row["arm"])
            groups[group].update({k:float(row[k]) for k in list(row)[5:]})
    for (d,r,s,arm),c in sorted(groups.items()):
        n=int(c["images"])
        assert c["changed"]==c["up"]+c["down"] and c["high"]==c["original_high"]+c["up"]-c["down"]
        yield dict(dataset=d,role=r,size=s,arm=arm,images=n,high=int(c["high"]),parent_high=int(c["original_high"]),
                   low_to_high=int(c["up"]),high_to_low=int(c["down"]),risk=c["risk"]/n,
                   risk_ref=c["risk_ref"]/n,risk_delta=c["risk_delta"]/n)


def main():
    ex=Export("G42")
    src=ex.source("G42","summary.json")
    assert src["images"]==12221 and src["support_queries"]==844 and src["anchor_checks"]==48884
    raw=ex.source("G42","cells.csv")
    result=list(cells(raw))
    assert sum(x["cells"] for x in result if x["field"]=="grid" and x["layer"]=="all")==src["total_cells"]
    ex.add("cells",result)
    ex.add("products",raw)
    ex.add("gates",gates(ex.source("G42","gates.csv")))
    ex.add("pairs",(summary(r) for r in ex.source("S42","summary.json")["pairs"] if r["dataset"]!="equal"))
    flow_checks(ex,"I42")
    ex.end()


if __name__=="__main__":main()
