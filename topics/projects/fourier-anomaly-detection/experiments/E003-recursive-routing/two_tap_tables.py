"""R52. Distinguish stored tensors, transfer per route and full layer controls."""
from collections import Counter,defaultdict
from control import E,get,put,sha
from physical_tables import MIDDLE,MERGER
from study import info
from tables import output


def audit(tag,n):
    root,f,_,_=info(tag)
    cfg=f["config"]
    assert cfg["samples"]==["A","calibration"] and not (cfg.get("write_cache") or cfg.get("cache_run"))
    review=root/"review.json"
    meta=get(review)["details"]
    path=root/"arm_checks.json"
    assert sha(path)==meta["arm_checks"] and not meta["interference"]
    data=get(path)
    assert len(cfg["arms"])==n and data["matches"]==meta["arm_rows"]==12221*n
    assert data["images"]==12221 and data["repeated"]==72*n and len(data["products"])==27
    sums=defaultdict(Counter)
    for r in data["summary"]:
        sums[r["dataset"],r["role"],r["arm"]].update({k:v for k,v in r.items() if type(v) is int})
    assert len(sums)==4*n and sum(c["primary"] for c in sums.values())==meta["primary_forwards"]
    receipt=dict(run=root.name,review=sha(review),checks=sha(path))
    return cfg["arms"],data,meta,sums,receipt


def support(data,arms):
    for product,item in sorted(data["products"].items()):
        n=item["n"]
        assert n==(12 if product=="MVTec/toothbrush" else 32)
        mid=n*MIDDLE*2//3
        merger=n*MERGER
        normal=n*4*576*4
        # Shared raw normal maps, per-support distances, original full and merger-only
        # fits, CP31 window field, one common refit across all four actions.
        shared=mid+merger+normal+n*4+96+48+4608+64
        for i,a in enumerate(arms):
            local=4608 if i<2 else 0
            yield dict(product=product,arm=a,n=n,normal_cold=normal,normal_cold_layer16=normal//4,
                       merger=merger,middle=mid,fit=64,window=local,
                       standalone=mid+merger+64+local,joint_quality_arrays=shared,
                       three_layer_middle=n*MIDDLE,removed_middle=n*MIDDLE-mid,
                       middle_row_pairs=mid//2560*2304,three_layer_row_pairs=n*MIDDLE//2560*2304)


def publish():
    arms,data,meta,sums,src=audit("R52",4)
    other,full,_,comparators,src40=audit("R40",3)
    assert other[:2]==["r34_p_111","r35_j_local"] and arms[:2]==["r50_no16_ub","r50_no16_j"]
    assert {k:v["n"] for k,v in full["products"].items()}=={k:v["n"] for k,v in data["products"].items()}
    inv=list(support(data,arms))
    assert sum(r["n"] for r in inv)==4*844
    rows=[]
    for (d,g,a),c in sorted(sums.items()):
        n=c["images"]
        assert c["middle"]==2*c["removed_bytes"]==c["merger"]//MERGER*MIDDLE*2//3
        assert c["middle_pairs"]==c["middle"]//2560*2304
        assert c["window"]==4608*c["local"]
        assert c["transferred"]==c["middle"]+c["merger"]+c["window"]
        i=arms.index(a)
        if i<2:
            base=other[i]
            parent=comparators[d,g,base]
            assert n==parent["images"] and c["merger"]==parent["merger"]
            assert c["middle"]*3==parent["middle"]*2 and c["concentration"]==n-c["residual"]
            window=parent["window"]
            expected=parent["transferred"]
            assert expected==c["transferred"]+c["removed_bytes"]+window-c["window"]
        else:
            base="full_middle_no_window"
            window=0
            assert c["local"]==c["window"]==c["concentration"]==0
            expected=c["merger"]+c["merger"]//MERGER*MIDDLE
        rows.append(dict(dataset=d,role=g,arm=a,images=n,primary=c["primary"],h2d=c["transferred"],
                         merger=c["merger"],middle=c["middle"],window=c["window"],reference=base,
                         reference_window=window,reference_h2d=expected,
                         middle_pairs=c["middle_pairs"],reference_middle_pairs=c["middle_pairs"]*3//2,
                         h2d_avg=c["transferred"]/n,reference_avg=expected/n,save_pct=100*(1-c["transferred"]/expected)))
    target=E/"results"/"R52"
    target.mkdir(exist_ok=True)
    reports={}
    for k,values in [("routes",rows),("branches",data["summary"]),("support",inv)]:
        output(target,k,values)
        reports[k+".csv"]=sha(target/(k+".csv"))
    put(target/"source.json",dict(R52=src,R40=src40,generator=sha(E/"two_tap_tables.py"),tables=reports))
    print(src["run"],data["matches"],meta["primary_forwards"],meta["peak_bytes"],meta["gpu_hours"])


if __name__=="__main__":publish()
