"""Verified R43/R46/R47/R55/R57 trace summaries by split, source and action."""
from collections import Counter,defaultdict
import sys
from control import E,get,sha
from reference_tables import Export
from study import info


def aggregate(rows,keys):
    sums=defaultdict(Counter)
    for row in rows:
        bucket=tuple(row[k] for k in keys)
        sums[bucket].update({k:v for k,v in row.items() if isinstance(v,(float,int)) and k not in keys})
    for key,c in sorted(sums.items()):
        yield dict(zip(keys,key,strict=True),**c)


def publish(tag):
    root,f,s,_=info(tag)
    cfg=f["config"]
    assert cfg["samples"]==["A","calibration"] and not cfg["audit"] and cfg["k"]==192
    meta=get(root/"review.json")["details"]
    source=root/"arm_checks.json"
    assert sha(source)==meta["arm_checks"]
    data=get(source)
    n=len(cfg["arms"])
    assert data["images"]==12221 and data["repeated"]==72*n and meta["arm_rows"]==data["images"]*n
    ex=Export(tag)
    ex.sources[tag+"/arm_checks.json"]=dict(source=root.name,sha256=sha(source),review=sha(root/"review.json"),
                                                 generator=sha(E/"path_tables.py"))
    if tag=="R43":
        items=data["summary"]
        assert sum(x["images"] for x in items)==12221
        assert sum(x["m"] for x in items)==meta["swaps_per_side"]
        ex.add("products",items)
        ex.add("dose",aggregate(items,["dataset","role","size","branch"]))
    elif tag=="R47":
        products=data["products"]
        assert sum(x["high"] for x in products)==n*data["high"]==n*2922
        ex.add("products",products)
        ex.add("placements",aggregate(products,["dataset","role","arm"]))
    elif tag=="R46":
        stats=data["summary"]
        assert sum(x["low"] for x in stats)==9299 and sum(x["high"] for x in stats)==2922
        assert sum(x["images"] for x in data["first"])==9299
        ex.add("paths",stats)
        ex.add("first",data["first"])
    elif tag=="R55":
        stats=data["summary"]
        assert sum(x["low"] for x in stats)==n*9299 and sum(x["high"] for x in stats)==n*2922
        for r in stats:
            assert r["low"]*576==r["cells"]
            k=r["reference_uses"]//r["cells"]
            assert k in (1,10)
            r["mean_unique"]=r["unique"]/r["low"]
            r["overlap_pct"]=100*r["overlap"]/r["reference_uses"]
            if "manhattan" in r:r["mean_distance"]=r["manhattan"]/r["reference_uses"]
        ex.add("paths",stats)
    elif tag=="R57":
        stats=data["summary"]
        assert data["low"]==9299 and sum(x["images"] for x in stats)==16*9299
        records=[]
        for r in stats:
            total=0
            values=r.pop("first")
            for j,c in sorted(values.items(),key=lambda kv:int(kv[0])):
                assert int(j)==0 or 2<=int(j)<=192
                records.append(dict(**{k:r[k] for k in ("dataset","role","candidate","reference")},
                                    first=int(j),count=c))
                total+=c
            assert total==r["images"] and r["order_changed"]==total-values.get("0",0)
            assert r["score_changed"]<=r["set_changed"]<=r["order_changed"]
            r["mean_displaced"]=r["displaced"]/total
            r["mean_score_delta"]=r["delta"]/total
        ex.add("paths",stats)
        ex.add("first",records)
    else:raise KeyError(tag)
    ex.end()
    print(root.name,meta["gpu_hours"],meta["primary_forwards"])


if __name__=="__main__":
    for tag in sys.argv[1:]:publish(tag)
