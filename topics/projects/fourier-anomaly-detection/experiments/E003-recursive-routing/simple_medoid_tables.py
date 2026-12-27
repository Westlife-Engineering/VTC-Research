"""R69. Compare the same R39 distance payload, preload requirements, and gate storage."""
from collections import Counter,defaultdict
from control import E,get,sha
from physical_tables import MIDDLE,MERGER
from reference_tables import Export
from study import info


def source(ex,tag):
    root,f,_,_=info(tag)
    assert f["config"]["samples"]==["A","calibration"] and not f["config"]["cache_run"]
    p=root/"arm_checks.json"
    receipt=root/"review.json"
    meta=get(receipt)["details"]
    assert sha(p)==meta["arm_checks"] and not meta["interference"]
    ex.sources[tag+"/arm_checks.json"]=dict(source=root.name,sha256=sha(p),review=sha(receipt),
                                              generator=sha(E/"simple_medoid_tables.py"))
    return get(p),meta


def inventory(x,old):
    assert len(x)==len(old)==27 and set(x)==set(old)
    for product,d in sorted(x.items()):
        ref=old[product]
        assert d["bank_signature"]==ref["bank_signature"]
        p=d["price"]
        q=ref["price"]
        assert p==dict(q,statistic_bytes=8,resident_bytes=q["resident_bytes"]-72)
        n=p["references"]
        assert n==(12 if product=="MVTec/toothbrush" else 32)
        common=d["cold"]
        assert common["merger"]==p["merger_bytes"]==n*MERGER
        assert common["mapped_middle"]==4*common["gathered_middle"]==4*p["middle_bytes"]==n*MIDDLE
        assert common["legacy_stats"]==96+48
        assert common["local_indices"]==n*576*9 and p["middle_rows"]==n*576
        assert p["pair_count"]==n*576*3*2304
        side=sum(common[k] for k in ("normal","dist","legacy_stats"))
        yield dict(product=product,n=n,r39_single=q["resident_bytes"],single=p["resident_bytes"],single_fit=8,
                   side_arrays=side,shared_arrays=p["bank_bytes"]+side+16,
                   row_pairs=p["pair_count"],**common)


def publish():
    ex=Export("R69")
    prior,_=source(ex,"R39")
    data,meta=source(ex,"R69")
    assert data["images"]==12221 and data["matches"]==meta["arm_rows"]==24442
    assert data["repeated"]==144
    rows=list(inventory(data["products"],prior["products"]))
    assert sum(r["n"] for r in rows)==844
    groups=defaultdict(Counter)
    for row in data["summary"]:
        assert row["branch"] in ("L","H")
        c=groups[row["dataset"],row["role"],row["arm"]]
        c.update({k:v for k,v in row.items() if type(v) is int})
        c[row["branch"]]+=row["images"]
    totals=[]
    for (d,g,a),c in sorted(groups.items()):
        n=c["images"]
        assert c["L"]+c["H"]==n
        assert c["transferred"]==c["middle"]+c["merger"]
        assert c["full_transferred"]==4*c["middle"]+c["merger"]
        assert 4*c["middle"]==c["full_middle"]==c["merger"]//MERGER*MIDDLE
        assert c["row_pairs"]==c["middle"]//2560*2304
        ref=[r for r in prior["summary"] if (r["dataset"],r["role"],r["arm"])==(d,g,"r39_typical_pkb")]
        for k in ("images","transferred","merger","middle","row_pairs"):
            assert c[k]==sum(r[k] for r in ref)
        if a=="r69_mad":
            assert not c["switched_from_mad"] and c["primary"]==n
        totals.append(dict(dataset=d,role=g,arm=a,**c,h2d_avg=c["transferred"]/n,
                           full_avg=c["full_transferred"]/n,save_pct=100*(1-c["transferred"]/c["full_transferred"])))
    assert len(totals)==8 and sum(r["images"] for r in totals)==data["matches"]
    assert sum(r["primary"] for r in totals)==meta["primary_forwards"]
    for key,items in (("routes",totals),("branches",data["summary"]),("support",rows)):
        ex.add(key,items)
    ex.end()


if __name__=="__main__":publish()
