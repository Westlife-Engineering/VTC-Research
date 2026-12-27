"""L20. Reweight sixteen fit objects while preserving all development objects and references."""
import numpy as np
from common import PRODUCTS,EXPAND,expired,save
from scorecard import parents,read,table
from windows.early_score import load
from vision.analyze import reduce


def top6(x):
    return np.partition(x,-6,axis=-1)[:,-6:].astype(float)


def audit(p,run,old,indices):
    _,rows,_,g,x,masks,c=load(run)
    n=len(rows)
    assert c["ids"]==old["ids"]
    first=x["8"][:n]
    inside=x["delta.23"][:n]
    selected=masks["heat"][:n]
    risk=reduce(first,6)
    u=np.where(selected,-np.inf,first)
    outside=u.max(1)
    assert np.array_equal(outside,old["outside"][:n])
    keep=(risk[:,None]<=np.median(risk[indices],axis=1))&(outside[:,None]<=np.percentile(outside[indices],75,axis=1))
    keep=keep.T
    assert np.array_equal(keep[0],np.array(old["presets"]["dual"]["actions"][:n])==0)
    low,high=top6(u),top6(inside)
    def normalize(k,a):
        q=np.percentile(reduce(x[k][:n],2)[indices],[25,50,75],axis=1)
        span=q[2]-q[0]
        assert (span>0).all()
        return (a[None]-q[1,:,None,None])/span[:,None,None]
    # A top-6 union needs no more than the top 6 values of either disjoint subset.
    values=reduce(np.concatenate([normalize("8",low),normalize("23",high)],axis=-1),6)
    err=float(abs(values[0]-np.asarray(old["raw"][:n])[:,1]).max())
    assert err<1e-10
    alert=values>np.take_along_axis(values,indices,axis=1).max(1,keepdims=True)
    assert np.array_equal(alert[0],np.array(old["presets"]["local"]["scores"][:n])>0)
    assert np.all(risk[None,:]<=risk[indices].max(1)[:,None],where=keep)
    # With gates held fixed, the early branch can cross a resampled alert cutoff.
    early=risk[None,:]>risk[indices].max(1)[:,None]
    pos,neg=g["pos"],g["neg"]
    tiny=pos[g["tiny"][pos]]
    results={}
    saved=[]
    for mode,gate,late,start in (
            ("gate",keep,alert[:1],early[:1]),
            ("score",keep[:1],alert,early),
            ("both",keep,alert,early)):
        routed=np.where(gate,start,late)
        changes=routed!=late
        counts=dict(stop=np.broadcast_to(gate,routed.shape)[:,16:].sum(1),
                    alerts=changes[:,16:].sum(1))
        for label,idx in (("micro",tiny),("tp",pos),("fp",neg)):
            counts[label+"_up"]=(routed&~late)[:,idx].sum(1)
            counts[label+"_down"]=(~routed&late)[:,idx].sum(1)
            counts[label]=routed[:,idx].sum(1)
        assert counts["alerts"][0]==0
        results[mode]=counts
        if mode=="both":
            for i in range(16,n):
                saved.append(dict(id=rows[i]["id"],stop=float(gate[1:,i].mean()),changed=float(changes[1:,i].mean())))
    save(p+".json",dict(max_abs=err,rows=saved))
    return results


def describe(counts):
    items=[]
    for mode,fields in counts.items():
        for name,v in fields.items():
            q=np.quantile(v[1:],[.025,.5,.975])
            items.append(dict(mode=mode,measure=name,original=int(v[0]),mean=float(v[1:].mean()),
                              lo=float(q[0]),median=float(q[1]),hi=float(q[2]),nonzero=int((v[1:]!=0).sum())))
    return items


def main():
    low,=parents()
    source=read(read(low)["parent"])["parent"]
    index=read(source)["index"]
    rng=np.random.default_rng(2077)
    by_product=[]; total={}
    for p in PRODUCTS+EXPAND:
        expired()
        ix=np.vstack([np.arange(16),rng.integers(0,16,size=(2000,16))])
        old=read(low,p+".json")
        r=audit(p,index[p],old,ix)
        for d in describe(r):
            by_product.append(dict(product=p,**d))
        for mode,items in r.items():
            sums=total.setdefault(mode,{})
            for key,x in items.items():
                sums[key]=sums.get(key,0)+x
    rows=describe(total)
    table("all.csv",rows)
    table("products.csv",by_product)
    save("draws.json",{m:{k:x.tolist() for k,x in d.items()} for m,d in total.items()})
    save("summary.json",dict(seed=2077,draws=2000,source=low,index=index,rows=rows))


if __name__=="__main__":
    main()
