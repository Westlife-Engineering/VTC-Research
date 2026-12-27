"""L15. Every branch has its own fixed fit-only score scale and zero alert threshold."""
import numpy as np
from common import PRODUCTS,EXPAND,save,expired,auc
from scorecard import parents,read,table,roc_weights
from support.score import bootstrap,compare,changes
from evidence.verify import mask_cells,localization
from vision.analyze import reduce
from windows.early_score import load,proposals
from windows.allocation import FIXED,POLICIES,allocate,shuffle,scales


def metrics(z,m,g,hits):
    pos,neg=g["pos"],g["neg"]
    tiny=pos[g["tiny"][pos]]
    win=np.sign(z[g["ix"]]-z[m:])/2+.5
    s=dict(micro=z[tiny]>0,tp=z[pos]>0,fp=z[neg]>0,win=win,near=win[g["close"]],
           hit=hits[tiny],both=hits[tiny]&(z[tiny]>0))
    results={k:float(v.sum()) for k,v in s.items()}
    results["auc"]=auc(z[np.r_[pos,neg]],np.r_[np.ones(len(pos)),np.zeros(len(neg))])
    results["roc05"]=float(roc_weights(z,neg)[tiny].mean())
    return results,s


def main():
    early,=parents()
    index=read(early)["index"]
    assert set(index)==set(PRODUCTS+EXPAND)
    summaries=[]; sync={}; samples={}; null={}; breakdown=[]
    for j,p in enumerate(PRODUCTS+EXPAND):
        expired()
        _,rows,h,g,x,mask,c=load(index[p])
        m=len(rows)
        selected=dict(proposals(x,mask,c))
        b=np.stack([selected[key] for key in ("fixed.8","delta.23.mix","fixed.23")],axis=1)
        raw=reduce(b,6)
        outside=np.where(mask["heat"],-np.inf,x["8"]).max(1)
        cfg=scales(raw,outside)
        cfg["layers"]=read(early,p+".json")["scales"]
        z=(raw-cfg["offsets"])/cfg["steps"]
        assert np.isfinite(z).all() and (z[:16].max(0)==0).all()
        ids=c["ids"]
        assert ids==[r["id"] for r in rows+h] and all(r["role"]=="dev" for r in rows[16:])
        actions=allocate(raw,outside,cfg)
        counts=mask_cells([rows[i] for i in g["pos"]],24)
        hits=np.zeros_like(z,dtype=bool)
        for i in range(3):
            hits[g["pos"],i]=localization(b[g["pos"],i],counts,6)["hit"]
        samples[p]={}
        presets={}
        idx=np.arange(len(ids))
        for name,a in list(actions.items()):
            if name in POLICIES:
                actions[name+".swap"]=shuffle(a,m,5709+j)
                for seed in range(512):
                    action=shuffle(a,m,5709+j+seed*97)
                    pred=z[idx,action]
                    r,s=metrics(pred,m,g,hits[idx,action])
                    acc=null.setdefault((name,seed),{})
                    for k,v in r.items():
                        den=6 if k in ("auc","roc05") else 1
                        acc[k]=acc.get(k,0)+v/den
        for name,a in actions.items():
            pred=z[idx,a]
            r,s=metrics(pred,m,g,hits[idx,a])
            presets[name]=dict(actions=a.tolist(),scores=pred.tolist())
            samples[p][name]=s
            sizes=np.bincount(a[16:m],minlength=3)
            summaries.append(dict(product=p,arm=name,n=m-16,stop=int(sizes[0]),local=int(sizes[1]),
                                  full=int(sizes[2]),**r))
            if name in POLICIES:
                for group,ix in [("micro",g["pos"][g["tiny"][g["pos"]]]),("fp",g["neg"])]:
                    for t in [0,2]:
                        sub=ix[a[ix]==t]
                        ref=z[sub,1]>0
                        new=z[sub,t]>0
                        breakdown.append(dict(product=p,arm=name,group=group,action=FIXED[t],count=len(sub),
                                              up=int((new&~ref).sum()),down=int((ref&~new).sum())))
        sync[p]=cfg
        save(p+".json",dict(config=cfg,ids=ids,presets=presets,raw=raw.tolist(),outside=outside.tolist()))
    table("products.csv",summaries)
    table("checks.csv",breakdown)
    total=[]
    names=list(samples[PRODUCTS[0]])
    for name in names:
        r=[s for s in summaries if s["arm"]==name]
        assert len(r)==6
        result={k:sum(s[k] for s in r)/(6 if k in ("auc","roc05") else 1) for k in r[0] if k not in ("product","arm")}
        total.append(dict(arm=name,**result))
        print(name,result)
    table("all.csv",total)
    comparisons=[]
    for vs in ("local","full"):
        effects={p:{k:compare(x[k],x[vs]) for k in names} for p,x in samples.items()}
        ci=bootstrap(effects,names)
        for key in names:
            delta={k:np.concatenate([d[key][k] for d in effects.values()]) for k in samples[PRODUCTS[0]][key]}
            comparisons.append(dict(arm=key,vs=vs,**changes(delta),**ci[key]))
    table("paired.csv",comparisons)
    distribution=[]
    for name in POLICIES:
        real=next(r for r in total if r["arm"]==name)
        for k in null[(name,0)]:
            vals=[null[name,i][k] for i in range(512)]
            lo,mid,hi=np.quantile(vals,[.025,.5,.975])
            distribution.append(dict(arm=name,measure=k,actual=real[k],mean=float(np.mean(vals)),
                                     lo=float(lo),median=float(mid),hi=float(hi)))
    table("shuffle.csv",distribution)
    save("summary.json",dict(parent=early,config=sync,rows=total))
    save("null.json",[dict(arm=k,seed=i,**r) for (k,i),r in null.items()])


if __name__=="__main__":
    main()
