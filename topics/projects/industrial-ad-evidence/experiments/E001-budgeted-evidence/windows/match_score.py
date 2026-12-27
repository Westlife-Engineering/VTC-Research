"""L10. Cross-resolution and context controls under an unchanged 560 baseline."""
import numpy as np
from common import parent_file,paired,sha,PRODUCTS,EXPAND,save
from evidence.verify import mask_cells
from scorecard import parents,read,table
from support.area import score
from support.score import bootstrap,compare,changes
from windows.early_score import load,proposals,aggregate
from vision.analyze import reduce


def main():
    source,*runs=parents()
    controls=read(source)["index"]
    rows=[]
    vectors={}
    index={}
    for run in runs:
        meta=read(run)
        product=meta["product"]
        assert not meta["precheck"] and meta["protocols"][0]["side"]==560
        assert product not in index
        index[product]=run
        p,base,h,g,x,mask,c=load(controls[product])
        assert p==product and c["references"]==meta["references"]
        counts={s:mask_cells([base[i] for i in g["pos"]],s//28) for s in (560,672)}
        vectors[p]={}
        data=np.load(parent_file(run,"maps-560.npy"),allow_pickle=False)
        pred=read(run,"predictions-560.json")
        paired(pred,base+h)
        assert data.shape==(len(base+h),400) and np.isfinite(data).all()
        assert all(sha(a.tobytes())==r["sha"] for a,r in zip(data,pred,strict=True))
        def record(arm,s,values,k):
            r,v=score(p,s,base,g,counts[s],values,arm,k)
            vectors[p][arm]=v
            rows.append(r)
        for k in (4,6):
            record(f"fixed.23@560.k{k}",560,data,k)
        expected=read(source,p+".json")
        assert c["ids"]==expected["ids"]
        for arm,arr in proposals(x,mask,c):
            if arm in ("fixed.15","fixed.23","crop.23.only","normal.23.only","delta.23.only","delta.23.mix",
                       "stale.23.only","exact.23.only"):
                assert reduce(arr,6).tolist()==expected["values"][arm]
                record(arm,672,arr,6)
    assert set(index)==set(PRODUCTS+EXPAND)
    table("products.csv",rows)
    names=list(vectors[PRODUCTS[0]])
    total=aggregate(rows,names)
    table("all.csv",total)
    comparisons=[]
    for ref in ("fixed.23@560.k4","fixed.23@560.k6","exact.23.only","stale.23.only"):
        effects={p:{k:compare(x[k],x[ref]) for k in names} for p,x in vectors.items()}
        ci=bootstrap(effects,names)
        for key in names:
            delta={k:np.concatenate([z[key][k] for z in effects.values()]) for k in vectors[PRODUCTS[0]][key]}
            comparisons.append(dict(arm=key,vs=ref,**changes(delta),**ci[key]))
    table("paired.csv",comparisons)
    save("summary.json",dict(index=index,source=source,rows=total))


if __name__=="__main__":
    main()
