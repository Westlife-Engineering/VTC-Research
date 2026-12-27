"""DINO26d. Buy high-resolution location only for selected already-certain alarms.

The score is frozen. Each null is the exact expectation of reassigning the same
additional number of calls among that product's certain positives, at each cutoff.
"""
import numpy as np
from common import OUT,expired,parent_file,save
from contrast.score import P
from evidence.verify import groups
from scorecard import read,parents,table,metric,dump_metrics
from smalltower.pairs import gate,cutoff_law
from subpatch.transfer import fetch
from subpatch.fixed import BUDGET
from subpatch.compare import MODELS

LOW="280b12"
OUTPUTS=("median","HR","VH","VHR")
VIEW="shape50"


def describe(features,positions,theta,x):
    y,z=np.divmod(positions,20)
    sep=np.hypot(y[:,0]-y[:,1],z[:,0]-z[:,1])*1024/20
    med=features[:,:,402:404].clip(-.5,.5)
    warm=features[:,:,404:406].clip(-.5,.5)
    grad=features[:,:,406:408]
    shifts={"med":med,"heat":warm,"grad":grad}
    for k,sl in MODELS.items():
        v=features[:,:,sl]@theta[k+".weight"]+theta[k+".bias"]
        shifts[k]=v.clip(-.5,.5)
    def delta(a,b):
        return np.linalg.norm(shifts[a]-shifts[b],axis=-1).mean(-1)
    u=features[:,:,393:402]
    w=np.exp(u-u.max(2,keepdims=True))
    w=w/w.sum(2,keepdims=True)
    entropy=-(w*np.log(w.clip(1.e-100))).sum(2).mean(1)
    peak=u[:,:,4]-np.delete(u,4,axis=2).max(axis=2)
    return dict(weak=-x,strong=x,far=sep,close=-sep,
         ambiguous=entropy,sharp=-entropy,low_gap=-peak.mean(1),high_gap=peak.mean(1),
         med_heat=delta("med","heat"),med_grad=delta("med","grad"),med_HR=delta("med","HR"),
         med_VH=delta("med","VH"),HR_VH=delta("HR","VH"),med_VHR=delta("med","VHR"),
         offcenter=np.linalg.norm(med,axis=-1).mean(-1),
         edge=(np.minimum.reduce([y,z,19-y,19-z])==0).any(1).astype(float))


def choose(scores,early,margin):
    n=early.sum(-1)
    yield "none","online",np.zeros_like(early)
    yield "all","online",early.copy()
    for key,value in scores.items():
        assert value.ndim==1 and np.isfinite(value).all()
        # Stable order within ties, restricted to certain positives only.
        rank=np.argsort(np.argsort(np.where(early,-value,np.inf),axis=1,kind="stable"),axis=1)
        for frac in (25,50,75):
            k=(frac*n+50)//100
            take=early&(rank<k[:,None])
            assert np.array_equal(take.sum(1),k)
            yield key+str(frac),"batch",take
    for key,thresh in (("far",100.),("far",200.),("med_grad",.25),("med_HR",.25),
            ("med_VH",.25),("med_VHR",.25),("HR_VH",.10),("offcenter",.35),("edge",.5),
            ("low_gap",0.),("ambiguous",1.5)):
        yield key+"__"+str(thresh),"online",early&(scores[key]>thresh)
    for t in (1.,2.,4.):
        yield "margin__"+str(t),"online",early&(margin<t)


def trial(job,p):
    cfg=read(job)
    source=cfg["index"][p]
    fixed=cfg["fixed"]
    fit=cfg["fit"]
    rows,h,g,refs=groups(p)
    ids=[v["id"] for v in rows+h]
    assert read(source)["ids"]==read(fixed,p+".json")["ids"]==ids
    with np.load(parent_file(fixed,p+".npz")) as f:
        positions=fetch(f,LOW,20)
        x=f[LOW+".score"]
        s=f["mean.score"]
        tiny=f["tiny"]
        sizes=f["sizes"]
    assert np.array_equal(tiny,g["pos"][g["tiny"][g["pos"]]])
    with np.load(parent_file(source,p+".npz")) as f, np.load(parent_file(fit,p+".models.npz")) as params:
        scores=describe(f[LOW+".features"],positions,params,x)
    dev=np.arange(16,len(rows))
    q,mass=cutoff_law(s[g["neg"]])
    cuts=np.r_[max(s[:16]),q]
    needed=gate(x[dev],cuts[:,None],"r15")
    margin=x[dev]-1.5-cuts[:,None]
    early=margin>0
    alarm=s[dev]>cuts[:,None]
    assert not (needed&early).any() and not (early&~alarm).any()
    assert np.array_equal(alarm&~needed,early)
    decisions=list(choose({k:v[dev] for k,v in scores.items()},early,margin))
    keys,scope,choices=zip(*decisions,strict=True)
    extra=np.stack(choices)
    assert not (extra&~early).any() and len(set(keys))==len(keys)
    k=extra.sum(-1)
    rate=k/np.maximum(1,early.sum(1))
    all_calls=needed.sum(1)+k
    j=tiny-16
    np.savez_compressed(OUT/(p+".npz"),**scores,dev=dev,threshold=cuts,required=needed,early=early,
                        actions=extra,probability=rate)
    save(p+".json",dict(ids=ids,source=source,strategies=keys))
    # Only now score the paired outcomes.
    data=[]
    with np.load(parent_file(job,p+".areas.npz")) as file:
        areas={k:file[k] for k in file.files if k.startswith((LOW+".",VIEW+"."))}
    for method in OUTPUTS:
        expired()
        for z,budget in enumerate(BUDGET):
            low=areas[LOW+"."+method][:,z]
            high=areas[VIEW+"."+method][:,z]
            readout=np.where(needed[:,j],high,low)
            alert=alarm[:,j]
            recorded={}
            for name,fn in (("joint",lambda a:a>0),("half",lambda a:2*a>=sizes),("cover",lambda a:a/sizes)):
                effect=(fn(high).astype(float)-fn(low).astype(float))*early[:,j]
                base=(alert*fn(readout)).sum(1)
                value=base+(extra[:,:,j]*effect).sum(-1)
                null=base+rate*effect.sum(-1)
                assert np.allclose(value[0],null[0]) and np.allclose(value[1],null[1])
                recorded[name]=value[:,0]
                recorded["null_"+name]=null[:,0]
                recorded["net_"+name]=value[:,0]-null[:,0]
                recorded["m14_"+name]=value[:,1:]@mass/len(tiny)
                recorded["gain_"+name]=(value[:,1:]-null[:,1:])@mass/len(tiny)
                recorded[name+"_up"]=(extra[:,0,j]*np.maximum(effect[0],0)).sum(1)
                recorded[name+"_down"]=(extra[:,0,j]*np.maximum(-effect[0],0)).sum(1)
            for i,key in enumerate(keys):
                data.append(dict(arm=f"{method}.{budget}.{key}",product=p,method=method,area=budget,
                    policy=key,scope=scope[i],n=len(dev),tiny=len(tiny),alarms=alarm[0,j].sum(),
                    required=needed[0].sum(),early=early[0].sum(),extra=k[i,0],calls=all_calls[i,0],
                    **{a:v[i] for a,v in recorded.items()}))
    print(p,len(keys),len(data),flush=True)
    return data


def pool(rows):
    index={}
    for r in rows:
        index.setdefault(r["arm"],[]).append(r)
    result=[]
    fields=("arm","method","area","policy","scope")
    for arm,items in index.items():
        assert [r["product"] for r in items]==list(P)
        d={k:items[0][k] for k in fields}
        for key in items[0]:
            if key in (*fields,"product"):
                continue
            v=np.array([a[key] for a in items])
            d[key]=v.mean() if key.startswith(("m14_","gain_")) else v.sum()
            if key.startswith("gain_"):
                d[key+"_min5"]=(v.sum()-v.max())/5
                d[key+"_max5"]=(v.sum()-v.min())/5
                d[key+"_plus"]=(v>1.e-10).sum()
                d[key+"_minus"]=(v< -1.e-10).sum()
        result.append(d)
    return result


def main():
    job=parents()[0]
    rows=[v for p in P for v in trial(job,p)]
    macro=pool(rows)
    table("by.csv",rows)
    table("macro.csv",macro)
    focus=[v for v in macro if v["area"]==2048 and v["scope"]=="online"]
    table("online.csv",focus)
    dump_metrics([metric("DINO26d","six-dev",d["arm"],"m14_cover",d["m14_cover"],"ratio","macro.csv")
                  for d in focus])
    save("summary.json",dict(job=job,view=VIEW,methods=OUTPUTS,arms=len(macro),low=LOW,
        raw="tiny alert-gated hit, half and sum of area fractions. Net subtracts the exact within-product certain alarm null.",
        m14="Macro over products, exact distribution over max of 14 negatives, same null separately per threshold.",
        scope="Batch order sees all certain alerts, online rules require only one query. No time claims."))


if __name__=="__main__":
    main()
