"""DINO20h. Inspect masks only after the ablation was run."""
from collections import defaultdict
import numpy as np
from accelerated.verify import exclusive
from common import parent_file,save,expired
from contrast.score import P
from evidence.verify import groups,mask_cells,localization
from scorecard import read,table,parents,roc_weights,dump_metrics,metric
from scale.score import alerts


def main():
    run=parents()[0]
    cfg=read(run)
    uuid,nobs=exclusive(run)
    assert cfg["side"]==896 and len(cfg["checks"])==4 and all(t["exact"] for t in cfg["checks"])
    arms=cfg["schedule"]
    per=[];out=defaultdict(list)
    for p in P:
        expired()
        rows,h,g,refs=groups(p)
        pos,neg=g["pos"],g["neg"]
        small=g["tiny"][pos]
        tiny=pos[small]
        meta=read(run,p+".json")
        assert [r["id"] for r in rows]==meta["ids"] and [r["id"] for r in refs]==meta["refs"]
        counts=mask_cells([rows[i] for i in pos],32)
        with np.load(parent_file(run,p+".npz"),allow_pickle=False) as data:
            assert set(arms)==set(data.files)
            for k in arms:
                y=data[k]
                assert np.isfinite(y).all() and y.shape==(len(rows),1024)
                ix=np.argsort(-y,axis=1,kind="stable")[:,:2]
                s=np.take_along_axis(y,ix,axis=1).astype(float).mean(1)
                t=max(s[:16])
                loc=localization(y[pos],counts)
                m14=alerts(s[tiny,None]>s[neg],14)
                roc=roc_weights(s,neg)[tiny]
                w=s>t
                z=dict(flag=w[16:],fp=w[neg],hit=loc["hit"][small],micro=w[tiny],
                       both=w[tiny]&loc["hit"][small],m14=m14,roc05=roc,ix=ix[16:])
                out[k].append(z)
                per.append(dict(product=p,arm=k,cut=t,n=len(rows)-16,n_pos=len(pos),n_neg=len(neg),n_tiny=len(tiny),
                     sample_cos=meta["sample"][k],negative_mean=s[neg].mean(),tiny_mean=s[tiny].mean(),
                     m14=m14.mean(),roc05=roc.mean(),tp=w[pos].sum(),fp=z["fp"].sum(),micro=z["micro"].sum(),
                     hit=z["hit"].sum(),both=z["both"].sum(),null=loc["other"][small].sum()))
    entries=[];pairs=[]
    for k in arms:
        parts=[r for r in per if r["arm"]==k]
        x=dict(arm=k,**{t:sum(r[t] for r in parts) for t in ("tp","fp","micro","hit","both","null")},
               **{t:np.mean([r[t] for r in parts]) for t in ("sample_cos","m14","roc05")})
        print(k,*(round(x[t],5) for t in "sample_cos m14 roc05 micro fp hit both".split()))
        entries.append(x)
        for b in ("S0","next","X0","diag"):
            if b==k:
                continue
            d=dict(arm=k,base=b)
            for t in ("flag","fp","micro","hit","both","m14","roc05","ix"):
                u=[r[t] for r in out[k]];v=[r[t] for r in out[b]]
                a,c=np.concatenate(u),np.concatenate(v)
                if t in ("m14","roc05"):
                    diff=np.array([i.mean()-j.mean() for i,j in zip(u,v,strict=True)])
                    d[t+"_delta"]=diff.mean()
                    d[t+"_better"]=int((diff>0).sum())
                elif t=="ix":
                    d["new_peak1"]=int((a[:,0]!=c[:,0]).sum())
                    d["new_locations"]=int((np.sort(a,axis=1)!=np.sort(c,axis=1)).any(axis=1).sum())
                else:
                    d[t+"_up"]=int((a&~c).sum())
                    d[t+"_down"]=int((~a&c).sum())
            pairs.append(d)
    table("all.csv",entries);table("products.csv",per);table("paired.csv",pairs)
    dump_metrics([metric("DINO20g","dev",e["arm"],"m14",e["m14"],"probability","all.csv") for e in entries])
    save("summary.json",dict(source=run,arms=arms,nobs=nobs,uuid=uuid,dev=506,fit=96,
        scope="Quality from complete direct global readout. No timed model comparisons."))


if __name__=="__main__":
    main()
