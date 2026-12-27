"""DINO3a. Joint paired curves on eight resolutions, same encoder and bank."""
from itertools import product
import numpy as np
from common import expired,save
from contrast.score import P
from evidence.verify import groups,mask_cells
from scale.audit import record,effect,macro,pooled
from scorecard import parents,read,table,metric,dump_metrics
from smalltower.grid import OTHER,SIDES,SUPPORT,TAPS
from smalltower.score import load,maps,REDUCTIONS
from vision.analyze import reduce

SIZES=tuple(sorted(OTHER+SIDES))
METHODS=tuple((k,s,r) for k,s,r in product(TAPS,SUPPORT,REDUCTIONS)
              if k==12 or (s=="global" and r=="cell2"))


def main():
    d2=parents()[0]
    a=read(d2)["index"]
    b={read(r)["product"]:r for r in parents()[1:7]}
    index={p:{side:(a if side in SIDES else b)[p] for side in SIZES} for p in P}
    parts=[];diffs=[];metrics=[]
    for p in P:
        rows,h,g,ref=groups(p)
        ids=[r["id"] for r in rows+h]
        old=read(d2,p+".json")
        assert ids==old["ids"]
        allmaps={};scores={}
        for side in SIZES:
            expired()
            run=index[p][side]
            cfg=read(run,"design.json")
            assert cfg["ids"]==ids and cfg["refs"]==[r["id"] for r in ref]
            positive=[rows[j] for j in g["pos"]]
            masks={z:mask_cells(positive,side//z) for z in (14,28)}
            x=load(run,"half",side)
            for k,s,r in METHODS:
                key=f"{side}.half.b{k}.{s}.{r}"
                z,n=maps(x[:,TAPS.index(k),SUPPORT.index(s)],side,r)
                scores[key]=reduce(z,n).tolist()
                if side in SIDES:
                    assert scores[key]==old["scores"][key]
                pitch=28 if r=="cell2" else 14
                d,v=record(p,(side//pitch)*28,rows,g,masks[pitch],z,key,n,
                        policy=s,depth=k,readout=r,pitch=pitch)
                d["side"]=side
                parts.append(d)
                allmaps[side,k,s,r]=d,v
        save(p+".json",dict(ids=ids,scores=scores))
        for i,side in enumerate(SIZES):
            for k,s,r in METHODS:
                if k!=12:
                    continue
                for ref_side in sorted({392,672,SIZES[max(i-1,0)]}-{side}):
                    l=allmaps[ref_side,k,s,r]
                    y=allmaps[side,k,s,r]
                    diffs.append(dict(product=p,arm=y[0]["arm"],base=ref_side,side=side,policy=s,readout=r,**effect(l,y)))
    summary=[];changes=[]
    for k in dict.fromkeys(r["arm"] for r in parts):
        v=[r for r in parts if r["arm"]==k]
        d=macro(v,"arm side depth policy readout pitch k area".split())
        summary.append(d)
        metrics.append(metric("DINO3a","six-dev",k,"m14",d["m14"],"fraction","macro.csv"))
        if d["depth"]==12 and d["policy"]=="global":
            print(k,*(round(d[x],4) for x in "m14 tiny_roc05 auc_all micro fp win tiny_hit tiny_pixel".split()))
    for k,c in dict.fromkeys((r["arm"],r["base"]) for r in diffs):
        v=[r for r in diffs if (r["arm"],r["base"])==(k,c)]
        changes.append(pooled(v,"arm base side policy readout".split()))
    for name,records in (("macro",summary),("product",parts),("effect",changes),("paired",diffs)):
        table(name+".csv",records)
    dump_metrics(metrics)
    save("summary.json",dict(source=d2,n=506,products=P,index=index,sizes=SIZES,arms=METHODS,
         precision="FP16, full encoder. Normalized patch descriptions and all nearest-neighbor retrieval FP32.",
         matched="Equal 14x14 patch pitch in encoder pixels. Top-2 merged cells span smaller areas at larger sizes."))


if __name__=="__main__":
    main()
