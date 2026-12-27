"""L17. Is an apparent routing benefit explained by the union of alert sets?"""
import numpy as np
from common import PRODUCTS,EXPAND,save
from scorecard import parents,read,table
from evidence.verify import mask_cells,localization
from support.score import changes,compare,bootstrap
from windows.early_score import load,proposals
from windows.allocation_score import metrics
from vision.analyze import reduce


def main():
    alloc,=parents()
    source=read(alloc)["parent"]
    index=read(source)["index"]
    outputs=[]; samples={}; checks=[]
    for p in PRODUCTS+EXPAND:
        old=read(alloc,p+".json")
        _,rows,h,g,x,mask,c=load(index[p])
        assert old["ids"]==c["ids"]
        cfg=old["config"]
        v=dict(proposals(x,mask,c))
        maps=np.stack([v[k] for k in ("fixed.8","delta.23.mix","fixed.23")],axis=1)
        raw=reduce(maps,6)
        assert raw.tolist()==old["raw"]
        z=(raw-cfg["offsets"])/cfg["steps"]
        m=len(rows)
        counts=mask_cells([rows[i] for i in g["pos"]],24)
        hits=np.zeros_like(z,dtype=bool)
        for i in range(3):
            hits[g["pos"],i]=localization(maps[g["pos"],i],counts,6)["hit"]
        border=np.array(old["presets"]["border"]["actions"])
        low=raw[:,0]<=cfg["risk"][0]
        high=z[:,0]>0
        assert np.array_equal(low|high,border==0)
        fallback=np.where(low|high,1,border)
        k=np.ones_like(border)
        opts=dict(local=k,border=border,no_low=np.where(low,1,border),no_high=np.where(high,1,border),
                  no_full=np.minimum(border,1),no_stops=fallback,
                  short_local=np.where(high,0,1),short_full=np.where(high,0,2),
                  max_local=z[:,:2].argmax(-1),max_full=np.where(z[:,0]>=z[:,2],0,2))
        idx=np.arange(len(hits))
        samples[p]={}
        scores={}; dev=slice(16,m)
        for a,t in opts.items():
            score=z[idx,t]
            scores[a]=score
            if a in ("border","local"):
                assert score.tolist()==old["presets"][a]["scores"]
            result,vec=metrics(score,m,g,hits[idx,t])
            samples[p][a]=vec
            hist=np.bincount(t[dev],minlength=3)
            outputs.append(dict(product=p,arm=a,n=m-16,read8=int(hist[0]),read9=int(hist[1]),
                                read36=int(hist[2]),**result))
        for key in ("local","full"):
            a=scores["short_"+key]
            b=scores["max_"+key]
            # Equality of decisions, not of ranks or top-6 locations.
            assert np.array_equal(a>0,b>0)
            def ranks(arr):
                return np.sign(arr[g["pos"],None]-arr[g["neg"]])
            checks.append(dict(product=p,arm=key,n=m-16,changed=int(np.sum(a[dev]!=b[dev])),
                               alerts=int(np.sum((a[dev]>0)!=(b[dev]>0))),
                               reversal=int((ranks(a)*ranks(b)<0).sum()),ties=int(((ranks(a)==0)!=(ranks(b)==0)).sum())))
        save(p+".json",dict(ids=old["ids"],values={k:q.tolist() for k,q in scores.items()}))
    names=list(opts)
    total=[]
    for name in names:
        r=[s for s in outputs if s["arm"]==name]
        assert len(r)==6
        stats={k:sum(s[k] for s in r)/(6 if k in ("auc","roc05") else 1) for k in r[0] if k not in ("product","arm")}
        total.append(dict(arm=name,**stats))
        print(name,stats)
    paired=[]
    for vs in ("local","border"):
        effects={p:{k:compare(x[k],x[vs]) for k in names} for p,x in samples.items()}
        ci=bootstrap(effects,names)
        for key in names:
            delta={k:np.concatenate([d[key][k] for d in effects.values()]) for k in samples[PRODUCTS[0]][key]}
            paired.append(dict(arm=key,vs=vs,**changes(delta),**ci[key]))
    table("paired.csv",paired)
    table("checks.csv",checks)
    table("products.csv",outputs)
    table("all.csv",total)
    save("summary.json",dict(rows=total,source=alloc))


if __name__=="__main__":
    main()
