"""Audited G48 geometry, match use and scored pairs with original branch-flow checks."""
from library_tables import pooled
from reference_tables import Export,flow_checks,summary


def main():
    ex=Export("G48")
    meta=ex.source("G48","summary.json")
    assert meta["images"]==12221 and meta["g42_checks"]==meta["g45_checks"]==36663
    raw=ex.source("G48","gates.csv")
    ex.add("products",raw)
    group=["dataset","role","arm","parent"]
    counts="images high original_high independent_high changed up down parent_changed parent_up parent_down fixed_high refit_changed legacy_high legacy_changed same_map independent_peaks joint_peaks".split()
    out=[]
    for name,c in pooled(raw,group,counts):
        n=c["images"]
        assert c["parent_changed"]==c["parent_up"]+c["parent_down"]
        assert c["high"]==c["independent_high"]+c["parent_up"]-c["parent_down"]
        assert 0<=c["joint_peaks"]<=c["independent_peaks"]<=2*n
        out.append(dict(**name,**{k:int(v) for k,v in c.items()},
                        peaks_pct=50*c["joint_peaks"]/n,parent_peaks_pct=50*c["independent_peaks"]/n))
    assert sum(r["images"] for r in out if r["size"]=="all")==3*(844+12221)
    ex.add("gates",out)
    cells=ex.source("G48","cells.csv")
    out=[]
    for name,c in pooled(cells,[*group,"layer","field"],list(cells[0])[8:]):
        n=int(c["cells"])
        assert n==c["images"]*(2 if name["field"]=="peaks" else 576)
        assert abs(c["parent_rise"]+c["independent_rise"]-c["joint_rise"])<1.e-6*n
        out.append(dict(**name,images=int(c["images"]),cells=n,
                        **{k:v/n for k,v in c.items() if k not in ("images","cells")}))
    ex.add("cells",out)
    ex.add("pairs",(summary(r) for r in ex.source("S48","summary.json")["pairs"] if r["dataset"]!="equal"))
    flow_checks(ex,"I48")
    ex.end()


if __name__=="__main__":main()
