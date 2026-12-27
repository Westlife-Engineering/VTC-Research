"""R39/R40. Distinguish support payload, common Product arrays and real route transfers."""
import sys
from collections import Counter,defaultdict
from control import E,put,get,sha
from study import info
from tables import output
from physical_tables import MIDDLE,MERGER


def arrays(product,tag,arms,desc):
    n=desc["price"]["references"] if tag=="R39" else desc["n"]
    assert n==(12 if product=="MVTec/toothbrush" else 32)
    mid=n*MIDDLE//(4 if tag=="R39" else 1)
    common=n*(4*576*4+4)+96+48
    raw=n*MERGER+mid
    # All three arms of this quality study share the raw host tensors. R39 adds two
    # gates on one common fitted layer scale. R40 reads a subset of the existing fit.
    staged=raw+common+(64+16*2 if tag=="R39" else 576*8)
    for j,arm in enumerate(arms):
        window=576*8*int(tag=="R40" and j!=2)
        single=raw+window+80
        if tag=="R39":
            p=desc["price"]
            assert p["resident_bytes"]==single and p["bank_bytes"]==raw and p["middle_bytes"]==mid
        yield dict(product=product,arm=arm,n=n,middle_bytes=mid,merger_bytes=n*MERGER,
                   middle_row_pairs=mid//(1280*2)*2304,window_resident_bytes=window,fit=80,
                   single_payload=single,common_arrays=common,joint_quality_arrays=staged,
                   full_matching_middle=n*MIDDLE,full_matching_payload=n*(MERGER+MIDDLE)+window+80)


def publish(tag):
    root,f,_,_=info(tag)
    cfg=f["config"]
    assert tag in ("R39","R40") and not cfg["cache_run"] and cfg["samples"]==["A","calibration"]
    meta=get(root/"review.json")["details"]
    source=root/"arm_checks.json"
    assert sha(source)==meta["arm_checks"] and not meta["interference"]
    data=get(source)
    assert data["images"]==12221 and data["matches"]==meta["arm_rows"]==36663
    assert data["repeated"]==216 and len(data["products"])==27
    arms=cfg["arms"]
    inventory=[r for k,v in sorted(data["products"].items()) for r in arrays(k,tag,arms,v)]
    assert len(inventory)==81 and sum(x["n"] for x in inventory)==3*844
    by_region=data["summary"]
    groups=defaultdict(Counter)
    for row in by_region:
        groups[row["dataset"],row["role"],row["arm"]].update({k:v for k,v in row.items() if type(v) is int})
    totals=[]
    for (d,g,a),c in sorted(groups.items()):
        n=c["images"]
        assert c["transferred"]==c["merger"]+c["middle"]+c["window"]
        assert c["merger"]%MERGER==0
        full=c["merger"]//MERGER*MIDDLE
        if tag=="R39":
            assert c["full_middle"]==4*c["middle"]==full and 4*c["row_pairs"]==full//2560*2304
        else:
            assert c["middle"]==full and c["window"]==c["local"]*4608
        baseline=full+c["merger"]+c["window"]
        assert c.get("full_transferred",baseline)==baseline
        totals.append(dict(dataset=d,role=g,arm=a,images=n,primary=c["primary"],h2d=c["transferred"],
                           merger=c["merger"],middle=c["middle"],window=c["window"],full_h2d=baseline,
                           middle_pairs=c["middle"]//2560*2304,full_middle_pairs=full//2560*2304,
                           h2d_avg=c["transferred"]/n,full_avg=baseline/n,save_pct=100*(1-c["transferred"]/baseline)))
    assert len(totals)==12 and sum(x["images"] for x in totals)==data["matches"]
    assert sum(x["primary"] for x in totals)==meta["primary_forwards"]
    target=E/"results"/tag
    target.mkdir(exist_ok=True)
    tables={}
    for key,rows in (("routes",totals),("branches",by_region),("support",inventory)):
        output(target,key,rows)
        tables[key+".csv"]=sha(target/(key+".csv"))
    put(target/"source.json",dict(run=root.name,review=sha(root/"review.json"),checks=sha(source),
                                  generator=sha(E/"equivalence_tables.py"),tables=tables))
    print(tag,root.name,data["matches"],meta["primary_forwards"],meta["peak_bytes"],meta["gpu_hours"])


if __name__=="__main__":
    for tag in sys.argv[1:]:publish(tag)
