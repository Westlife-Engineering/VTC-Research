"""Compact D54 counts over deletion cases. No repeated case is an independent image."""
from collections import defaultdict,Counter
from reference_tables import Export

FIELDS="images high changed up down near_cut set_changed score_changed alarms fixed_alarms flips fixed_flips threshold_only unchanged_gate_flips unchanged_score_flips threshold_reversed threshold_changed rescued lost fixed_rescued fixed_lost".split()


def compact(ex):
    meta=ex.source("D54","summary.json")
    assert (meta["donors"],meta["images"],meta["new_forwards"])==(844,12221,0)
    ex.source("D54","audit.json")
    ranges=ex.source("D54","ranges.csv")
    ex.add("ranges",ranges)
    refs={(r["dataset"],r["product"],r["size"],r["mode"]):r for r in ranges}
    donors=ex.source("D54","donors.csv")
    impacts=ex.source("D54","effects.csv")
    assert len(donors)==844*7 and len(impacts)==844*4*6
    keys=lambda r:(r["dataset"],r["product"],int(r["donor"]))
    use={(*keys(r),r["size"]):r for r in donors}
    data={(*keys(r),r["size"],r["mode"]):r for r in impacts}
    assert len(use)==len(donors) and len(data)==len(impacts)
    joined=defaultdict(Counter)
    totals=defaultdict(Counter)
    maxima=defaultdict(Counter)
    for r in impacts:
        d,p,j=keys(r)
        size,m=r["size"],r["mode"]
        a=use[d,p,j,size]
        assert a["id"]==r["id"] and int(a["images"])==int(r["images"])
        if m=="parent" or not int(r["images"]):continue
        x={k:int(r[k]) for k in FIELDS}
        assert x["changed"]==x["up"]+x["down"] and x["flips"]==x["rescued"]+x["lost"]
        assert x["fixed_flips"]==x["fixed_rescued"]+x["fixed_lost"]
        assert x["flips"]==x["fixed_flips"]+x["threshold_only"]-x["threshold_reversed"]
        assert x["unchanged_gate_flips"]<=x["unchanged_score_flips"]<=x["threshold_only"]
        if m=="search":assert x["down"]<=x["near_cut"]
        for prod in (p,"ALL"):
            key=d,prod,size,m
            c=totals[key]
            c.update(eligible=1,potential_map_change=int(int(a["map_changed"])>0),
                     any_threshold_change=int(r["threshold"]!=r["parent_threshold"]),
                     zero_changed=int(x["changed"]==0),zero_flips=int(x["flips"]==0))
            c.update(x)
            for f in ("changed","flips","fixed_flips","threshold_only"):
                maxima[key][f]=max(x[f],maxima[key][f])
        if size!="A":continue
        y=data[d,p,j,"calibration",m]
        assert r["threshold"]==y["threshold"] and r["parent_threshold"]==y["parent_threshold"]
        for prod in (p,"ALL"):
            c=joined[d,prod,m]
            c.update(deletions=1)
            for k in ("changed","set_changed","score_changed","flips","fixed_flips"):
                label=("a" if x[k] else "no_a")+("_cal" if int(y[k]) else "_no_cal")
                c[k+"_"+label]+=1
    out=[]
    for k,c in sorted(totals.items()):
        r=refs[k]
        assert all(c[v]==int(r[v]) for v in ("eligible","zero_changed","zero_flips"))
        assert c["any_threshold_change"]+int(r["same_threshold"])==c["eligible"]
        assert all(v==int(r["max_"+f]) for f,v in maxima[k].items())
        d,p,size,m=k
        out.append(dict(dataset=d,product=p,size=size,mode=m,images_once=int(r["images"]),
                        image_cases=c.pop("images"),**c))
    ex.add("cases",out)
    out=[]
    for (d,p,m),c in sorted(joined.items()):
        row=dict(dataset=d,product=p,mode=m,donors=c["deletions"])
        for k in ("changed","set_changed","score_changed","flips","fixed_flips"):
            cols={k+"_"+v:c[k+"_"+v] for v in ("no_a_no_cal","no_a_cal","a_no_cal","a_cal")}
            assert sum(cols.values())==c["deletions"]
            row.update(cols)
        out.append(row)
    ex.add("overlap",out)
    raw=ex.source("D54","alignment.csv")
    ex.add("alignment",raw)
    out=[]
    for size in ("A","calibration"):
        for mode in ("search","fit","both"):
            for outcome in ("changed","flips"):
                z=[r for r in raw if r["size"]==size and r["mode"]==mode and int(r["max_"+outcome])>0]
                result=dict(size=size,mode=mode,outcome=outcome,active_products=len(z))
                for src in ("wins","unique","peak_unique","raised"):
                    result[src]=sum(int(v[src+"_"+outcome+"_overlap"] or 0)>0 for v in z)
                out.append(result)
    ex.add("leaders",out)
    ex.end()


if __name__=="__main__":compact(Export("D54"))
