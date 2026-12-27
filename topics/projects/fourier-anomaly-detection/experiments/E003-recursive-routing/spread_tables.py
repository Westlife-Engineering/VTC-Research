"""Aggregate refit stability and full quality from separate measured studies."""
import csv
from collections import defaultdict,Counter
from itertools import product
import numpy as np
from reference_tables import Export,flow_checks
from study import R,get,sha,path_for


def stability():
    tag="D65a"
    ex=Export(tag)
    source=ex.source(tag,"summary.json")
    assert source["d54_checks"]==20256 and source["g60_checks"]==24442
    table=ex.source(tag,"products.csv")
    prior=R/"runs/20261226T142325Z-gpu41-37f13f9397684ce8abd8f27818151adc/out"
    for f in ("cuts.csv","effects.csv","overlap.csv"):
        assert sha(path_for(tag,"out/"+f))==sha(prior/f)
    cuts=ex.source(tag,"cuts.csv")
    assert len(cuts)==844*4
    by_group=defaultdict(list)
    for r in cuts:
        by_group[r["dataset"],r["bg"],r["scale"],r["product"]].append(float(r["abs_shift_in_mad"]))
    rows=[]
    for ds,b in product(("VisA","MVTec"),("rpb","uen")):
        p=sorted({r["product"] for r in table if r["dataset"]==ds})
        for name in ("mad","pair"):
            values=[by_group[ds,b,name,i] for i in p]
            levels=[np.mean(x) for x in values]
            rows.append(dict(dataset=ds,bg=b,scale=name,products=len(p),donors=sum(map(len,values)),
                    mean_equal_product=float(np.mean(levels)),mean_by_donor=float(np.mean(sum(values,[]))),
                    products_lower_than_mad=sum(int(a<np.mean(by_group[ds,b,"mad",i])) for i,a in zip(p,levels,strict=True)),
                    median_of_products=float(np.median(levels)),worst_product=max(levels)))
    ex.add("scales",rows)
    for kind in ("cuts","effects","overlap"):
        subset=[r for r in table if r["kind"]==kind]
        cols=[k for k in subset[0] if k!="kind" and any(v[k] for v in subset)]
        ex.add(kind,[{k:r[k] for k in cols} for r in subset])
        if kind!="overlap":continue
        result=defaultdict(Counter)
        fields="images donor_images mad_parent pair_parent parent_both parent_disagree mad_changed pair_changed mad_only pair_only both neither same_parent_mad_only same_parent_pair_only same_parent_both".split()
        keys="dataset size bg condition event".split()
        for r in subset:
            if not int(r["images"]):continue
            key=tuple(r[k] for k in keys)
            v={k:int(r[k]) for k in fields}
            assert v["mad_changed"]==v["mad_only"]+v["both"] and v["pair_changed"]==v["pair_only"]+v["both"]
            assert sum(v[k] for k in ("mad_only","pair_only","both","neither"))==v["donor_images"]
            result[key].update(v)
        ex.add("paired",[dict(zip(keys,k,strict=True),**v) for k,v in sorted(result.items())])
    ex.end()


def quality():
    tag="G66"
    ex=Export(tag)
    s=ex.source(tag,"summary.json")
    assert s["witness_checks"]==12221*4
    rows=ex.source(tag,"dispatch.csv")
    flows=flow_checks(ex,"I66")
    fits=ex.source(tag,"fits.json")
    assert len(fits)==27
    ex.add("cuts",[dict(product=k,bank=h,bg=b,scale=m,n=v["n"],**f)
                   for k,fam in fits.items() for h,v in fam.items() for b,sc in v["rules"].items() for m,f in sc.items()])
    totals=defaultdict(Counter)
    for r in rows:
        totals[r["dataset"],r["role"],r["arm"]].update({k:int(r[k]) for k in
           ("images","high","mad_high","equal","spread_up","spread_down","bank_up","bank_down")})
    assert len(totals)==4*12 and sum(x["images"] for x in totals.values())==12221*12
    ex.add("dispatch",[dict(dataset=d,role=g,arm=a,**v) for (d,g,a),v in sorted(totals.items())])
    ex.end()


if __name__=="__main__":
    stability()
    quality()
