"""V09 analysis: actuation effects on real dev normal pairings, never mixed into training."""
from collections import defaultdict
import csv

import numpy as np
from common import parent_file,save
from crossdata.records import LOCK,CATS
from scorecard import parents,read,table

COUNTS = ("fp","was","keep","new","removed")
MEANS = ("z","base","z0","delta","mad","change","ppm","rms","peak_overlap","reg_overlap")


def reduce(events,keys,average=False):
    sets = defaultdict(list)
    for r in events:
        sets[tuple(r[k] for k in keys)].append(r)
    for key,group in sets.items():
        out = dict(zip(keys,key,strict=True))
        out["n"] = len(group)
        out["scenes"] = len({r["group"] for r in group})
        out["scenes_hit"] = len({r["group"] for r in group if int(r["fp"])})
        out["scenes_was"] = len({r["group"] for r in group if int(r["was"])})
        for field in COUNTS+MEANS:
            x = [float(r[field]) for r in group]
            out[field] = sum(x) if field in COUNTS and not average else float(np.mean(x))
        yield out


def main():
    source = parents()[0]
    cfg = read(source)
    assert cfg["manifest"]==LOCK and cfg["records"]==1680
    data = list(csv.DictReader(parent_file(source,"events.csv").open()))
    assert len(data)==1680
    index = defaultdict(dict)
    for r in data:
        k = r["group"],r["light"]
        assert r["arm"] not in index[k]
        index[k][r["arm"]] = r
        assert (float(r["z"])>float(r["cut"]))==bool(int(r["fp"]))
        assert int(r["keep"])+int(r["new"])==int(r["fp"])
        assert int(r["keep"])+int(r["removed"])==int(r["was"])
    assert len(index)==140 and len({r["group"] for r in data})==27
    assert sum(int(z["base"]["fp"]) for z in index.values())==21
    for z in index.values():
        assert len(z)==12 and z["regular"]["fp"]=="0" and z["base"]["z"]==z["base"]["base"]
        assert z["regular"]["rms"]=="0.0" and z["regular"]["z"]==z["base"]["z0"]
        assert all(len({r[k] for r in z.values()})==1 for k in ("z0","was","product","cut","base"))
    counts = list(reduce(data,["arm"]))
    table("totals.csv",counts)
    table("products.csv",list(reduce(data,["product","arm"])))
    table("lights.csv",list(reduce(data,["product","light","arm"])))
    table("families.csv",list(reduce(data,["kind","arm"])))
    # Average the lights of each scene first. Also compute the mean across products.
    scene = list(reduce(data,["product","group","arm"],True))
    metrics = []
    for omit in ("none",*CATS):
        for arm in dict.fromkeys(r["arm"] for r in data):
            selected = [r for r in scene if r["product"]!=omit and r["arm"]==arm]
            byproduct = sorted({r["product"] for r in selected})
            z = dict(omit=omit,arm=arm,n=len(selected),products=len(byproduct))
            for key in COUNTS+MEANS:
                values = [r[key] for r in selected]
                avg = [np.mean([r[key] for r in selected if r["product"]==p]) for p in byproduct]
                z["scene_"+key] = np.mean(values)
                z["macro_"+key] = np.mean(avg)
                if key in COUNTS:
                    z["expected_"+key] = sum(values)
            metrics.append(z)
    table("paired.csv",metrics)
    save("summary.json",dict(source=source,manifest=LOCK,records=len(data),
         checks=len(index),base_fp=21,scenes=27,summary=counts,
         scope="Known lighting and paired normals. No abnormal or production data."))


if __name__=="__main__":
    main()
