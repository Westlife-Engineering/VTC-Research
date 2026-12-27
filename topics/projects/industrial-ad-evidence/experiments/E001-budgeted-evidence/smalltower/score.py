"""DINO2. Matched cells vs top 1% of original patches, and paired FP differences."""
import csv
from itertools import product
import numpy as np
from common import expired,save,sha,parent_file
from contrast.score import P,load as qwen,NAMES
from evidence.verify import mask_cells,groups
from scale.audit import record,effect,macro,pooled
from scorecard import parents,read,table,metric,dump_metrics
from smalltower.grid import SIDES,PREC,SUPPORT,TAPS
from vision.analyze import reduce

REDUCTIONS=("cell2","patch1pct")


def load(run,kind,side):
    cfg=read(run,"design.json")
    key=f"{kind}.{side}"
    bits=np.load(parent_file(run,key+".npy"),allow_pickle=False,mmap_mode="r")
    assert bits.shape==(len(cfg["ids"]),len(TAPS),len(SUPPORT),(side//28)**2,4)
    assert cfg["taps"]==list(TAPS) and cfg["support"]==list(SUPPORT)
    assert np.isfinite(bits).all() and np.all(bits[:,:,:-1]>=bits[:,:,1:])
    logs=csv.DictReader(parent_file(run,"checks.csv").open())
    hashes=[r for r in logs if (r["precision"],int(r["side"]))==(kind,side)]
    assert cfg["ids"]==[r["id"] for r in hashes]
    assert all(sha(x.tobytes())==r["sha"] for x,r in zip(bits,hashes,strict=True))
    return bits


def maps(d,side,how):
    if how=="cell2":
        return d.max(-1),2
    g=side//28
    raster=d.reshape(len(d),g,g,2,2).transpose(0,1,3,2,4).reshape(len(d),-1)
    assert np.array_equal(raster.max(-1),d.max((1,2)))
    return raster,(raster.shape[1]+99)//100


def main():
    m02=parents()[0]
    index={read(r)["product"]:r for r in parents()[1:7]}
    q=[];pairs=[];metrics=[]
    for p in P:
        run=index[p]
        cfg=read(run,"design.json")
        assert cfg["refs"]==[r["id"] for r in groups(p)[3]]
        scores={}
        for side in SIDES:
            expired()
            name,size,model,rows,h,g,x,_=qwen(read(m02)["index"][p][str(side)]["7B"])
            assert (name,size,model)==(p,side,"7B") and cfg["ids"]==[r["id"] for r in rows+h]
            positives=[rows[i] for i in g["pos"]]
            counts={k:mask_cells(positives,side//k) for k in (28,14)}
            # Matched top-2 cell control. Patches cover a different area,
            # so no location claim is made across the two reductions.
            ctrl={}
            for j in (16,20,23):
                ctrl[j]=record(p,side,rows,g,counts[28],x[:,NAMES.index("b"+str(j))],f"Q7.b{j}",2)
            parts={}
            for kind in PREC:
                a=load(run,kind,side)
                for layer,support,how in product(TAPS,SUPPORT,REDUCTIONS):
                    k=TAPS.index(layer);j=SUPPORT.index(support)
                    mat,peaks=maps(a[:,k,j],side,how)
                    pitch=28 if how=="cell2" else 14
                    arm=f"{side}.{kind}.b{layer}.{support}.{how}"
                    scores[arm]=reduce(mat,peaks).tolist()
                    # score() derives grid side by dividing by 28; pass
                    # the actual raster grid and restore the image side.
                    d,v=record(p,(side//pitch)*28,rows,g,counts[pitch],mat,arm,peaks,
                             depth=layer,precision=kind,policy=support,readout=how,pitch=pitch)
                    d["side"]=side
                    parts[kind,layer,support,how]=d,v
                    q.append(d)
            def add(source,right,left):
                fields={k:right[0][k] for k in ("side","precision","depth","policy","readout","arm")}
                pairs.append(dict(product=p,source=source,**fields,**effect(left,right)))
            for (kind,j,s,how),item in parts.items():
                if kind=="half":
                    add("float",item,parts["float",j,s,how])
                    if s=="local" and how=="cell2":
                        for layer in ctrl:
                            add("Q7.b"+str(layer),item,ctrl[layer])
                    if s!="global":
                        add("global",item,parts[kind,j,"global",how])
                if kind=="half" and j!=12 and s=="local":
                    add("b12",item,parts[kind,12,s,how])
        save(p+".json",dict(ids=cfg["ids"],scores=scores))
    out=[];diffs=[]
    for arm in dict.fromkeys(r["arm"] for r in q):
        s=[r for r in q if r["arm"]==arm]
        d=macro(s,"arm side depth precision policy readout pitch k area".split())
        out.append(d)
        metrics.append(metric("DINO2","six-dev",arm,"m14",d["m14"],"fraction","macro.csv"))
        if d["precision"]=="half" and (d["depth"]==12 or (d["policy"],d["readout"])==("local","cell2")):
            print(arm,*(round(d[k],4) for k in "m14 tiny_roc05 auc_all micro fp win tiny_hit tiny_pixel".split()))
    for arm,src in dict.fromkeys((r["arm"],r["source"]) for r in pairs):
        s=[r for r in pairs if (r["arm"],r["source"])==(arm,src)]
        diffs.append(pooled(s,"arm source side precision depth policy readout".split()))
    for name,s in (("macro",out),("product",q),("effects",diffs),("paired",pairs)):
        table(name+".csv",s)
    dump_metrics(metrics)
    save("summary.json",dict(m02=m02,index=index,products=P,n=506,precision=list(PREC),supports=SUPPORT,
        score="1 - max cosine per 14 pixel patch. Cell2 uses strongest of four patches and highest two cells.",
        patch1pct="Average of ceil(1% of all patch scores), 8 at 392 and 24 at 672. Same count for localization.",
        related="https://arxiv.org/html/2405.14529v1",
        limits="Matched inputs and unaugmented banks for an encoder comparison, no task-specific masking or rotation.",
        difference="Arm minus source. Q7 is M02, same 3x3 candidate support and cell2 reduction."))


if __name__=="__main__":
    main()
