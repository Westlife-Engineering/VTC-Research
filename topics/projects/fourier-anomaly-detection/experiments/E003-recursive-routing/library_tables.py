"""Compare support-consistent image selection at fixed full merger for G45."""
from collections import Counter,defaultdict
from reference_tables import Export,flow_checks,summary


def pooled(rows,group,measure):
    groups=defaultdict(Counter)
    for row in rows:
        common=tuple(row[k] for k in group)
        for s in (row["size"],"all"):
            groups[(*common,s)].update({k:float(row[k]) for k in measure})
    for key,c in sorted(groups.items()):
        yield dict(zip((*group,"size"),key,strict=True)),c


def main():
    ex=Export("G45")
    src=ex.source("G45","summary.json")
    assert src["images"]==src["legacy_checks"]==12221 and src["support_queries"]==844
    raw=ex.source("G45","gates.csv")
    ex.add("products",raw)
    group=["dataset","role","arm"]
    integers="images high original_high changed up down refit_changed refit_up refit_down legacy_changed legacy_up legacy_down same_peaks both_peaks same_middle_cells chosen used used_peaks matching_corners covered_full_corners covered_merger merger_same same_first8_map overlap_first8".split()
    out=[]
    for name,c in pooled(raw,group,[*integers,"merger_rise","middle_rise"]):
        n=int(c["images"])
        assert c["changed"]==c["up"]+c["down"] and c["high"]==c["original_high"]+c["up"]-c["down"]
        assert c["legacy_changed"]==c["legacy_up"]+c["legacy_down"]
        assert 0<=2*c["both_peaks"]<=c["same_peaks"]<=2*n
        out.append(dict(**name,**{k:int(c[k]) for k in integers},
                   middle_pct=100*c["same_middle_cells"]/(1728*n),peak_pct=100*c["same_peaks"]/(2*n),
                   both_pct=100*c["both_peaks"]/n,merger_pct=100*c["merger_same"]/(576*n),
                   used_per_image=c["used"]/n,merger_rise=c["merger_rise"]/(576*n),
                   middle_rise=c["middle_rise"]/(1728*n)))
    assert sum(x["images"] for x in out if x["size"]=="all")==6*12221
    ex.add("gates",out)
    cells=ex.source("G45","cells.csv")
    out=[]
    for name,c in pooled(cells,[*group,"layer","field"],["images","cells","same_cells","same_images","rise"]):
        n=int(c["cells"])
        assert n==c["images"]*(576 if name["field"]=="grid" else 2)
        out.append(dict(**name,images=int(c["images"]),cells=n,same=int(c["same_cells"]),
                        same_images=int(c["same_images"]),same_pct=100*c["same_cells"]/n,mean_rise=c["rise"]/n))
    ex.add("cells",out)
    ex.add("pairs",(summary(r) for r in ex.source("S45","summary.json")["pairs"] if r["dataset"]!="equal"))
    flow_checks(ex,"I45")
    ex.end()


if __name__=="__main__":main()
