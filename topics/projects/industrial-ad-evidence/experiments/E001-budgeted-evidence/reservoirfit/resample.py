"""DINO29e2. Nested splits of 72 normals disjoint by role, with exact order statistics."""
from collections import defaultdict
import numpy as np
from common import OUT,expired,parent_file,save,sha
from contrast.score import P
from reservoirfit.audit import VIEWS,fixed
from scorecard import parents,read,table,metric,dump_metrics

REPEAT=2048
N=72
RNG=292042
MAIN=("bound","mean","784b12f")
METRICS=("fp","micro","tp","false_train","ties_dev","ties_train","calls","negative_calls",
         "lost_micro","rescued_micro","new_fp","avoided_fp","switches","threshold","cut_ties")


def summary(values):
    a=np.asarray(values)
    lo,med,hi=np.quantile(a,[.05,.5,.95],method="inverted_cdf")
    return dict(avg=a.mean(),sd=a.std(),lo=lo,med=med,hi=hi)


def stats(out,name,vals):
    out.update({name+"_"+k:v for k,v in summary(vals).items()})


def score_parts(raw,mu,sigma):
    assert np.min(sigma)>0
    z=(raw[None]-mu[:,None,:])/sigma[:,None,:]
    return z[:,:,0],fixed(z)


def rank_cut(s,ix,k):
    x=np.take_along_axis(s,ix,axis=1)
    t=np.partition(x,-k,axis=1)[:,-k]
    assert ((x>t[:,None]).sum(1)<k).all() and ((x>=t[:,None]).sum(1)>=k).all()
    return t,(x==t[:,None]).sum(1)


def measurements(s,x,gate,cut_ix,k,probe,y,tiny,anchor):
    t,boundary=rank_cut(s,cut_ix,k)
    train=np.take_along_axis(s,probe,axis=1)
    dev=s[:,N:]
    a=dev>t[:,None]
    if gate=="bound":
        f=x[:,N:]
        call=(f-1.5<=t[:,None])&(t[:,None]<f+1.5)
        assert np.array_equal(np.where(call,a,f>t[:,None]),a)
    else:
        call=np.full(a.shape,gate=="mean")
    counts=dict(fp=(a&~y).sum(1),micro=(a&tiny).sum(1),tp=(a&y).sum(1),
                false_train=(train>t[:,None]).sum(1),ties_dev=(dev==t[:,None]).sum(1),
                ties_train=(train==t[:,None]).sum(1),calls=call.sum(1),negative_calls=(call&~y).sum(1),
                lost_micro=(anchor&~a&tiny).sum(1),rescued_micro=(~anchor&a&tiny).sum(1),
                new_fp=(a&~anchor&~y).sum(1),avoided_fp=(~a&anchor&~y).sum(1),
                switches=(a!=anchor).sum(1),threshold=t,cut_ties=boundary)
    assert np.array_equal(counts["micro"],(anchor&tiny).sum()-counts["lost_micro"]+counts["rescued_micro"])
    return counts,a


def experiment(raw,y,tiny,order):
    assert np.array_equal(np.sort(order,axis=1),np.tile(np.arange(N),(REPEAT,1)))
    baseline=fixed((raw-raw[:16].mean(0))/raw[:16].std(0))
    anchor={k:r[N:]>r[:16].max() for k,r in baseline.items()}
    head=order[:,:16]
    probe=order[:,64:]
    low=raw[head]
    x,scores=score_parts(raw,low.mean(1),low.std(1))
    for n in (16,32,48):
        expired()
        idx=order[:,16:16+n]
        for k in sorted({1,n//16}):
            for arm,s in scores.items():
                yield arm,"rank",n,k,*measurements(s,x,arm,idx,k,probe,y,tiny,anchor[arm])
    # The threshold group is now the first 16. The two roles have swapped.
    stat=raw[order[:,16:64]]
    orig=None
    for mu_n,sd_n in ((16,16),(32,32),(48,48),(16,48),(48,16)):
        x,scores=score_parts(raw,stat[:,:mu_n].mean(1),stat[:,:sd_n].std(1))
        for arm,s in scores.items():
            counts,a=measurements(s,x,arm,head,1,probe,y,tiny,anchor[arm])
            if arm in VIEWS.values():
                # Same scalar ranking under any positive affine transform.
                assert np.array_equal(a,raw[None,N:,list(VIEWS.values()).index(arm)]>
                                      raw[head,list(VIEWS.values()).index(arm)].max(1)[:,None])
            if arm in MAIN:
                yield arm,"moments",mu_n,sd_n,counts,a


def pooled(key,d,denoms,tails):
    arm,kind,n,k=key
    record=dict(arm=arm,axis=kind,n=n,k=k)
    for name in METRICS:
        m=d[name]
        if name in ("threshold","cut_ties"):
            continue
        stats(record,name,m.sum(0))
    fpr=d["fp"]/denoms["normal"][:,None]
    stats(record,"worst_fpr",fpr.max(0))
    stats(record,"worst_micro",(d["micro"]/denoms["tiny"][:,None]).min(0))
    record["same_train"]=d["false_train"].sum(0).mean()/48
    record["all5"]=(fpr.max(0)<=.05).mean()
    record["all10"]=(fpr.max(0)<=.1).mean()
    for cap in (4,11,16):
        ok=d["fp"].sum(0)<=cap
        record[f"fp_le_{cap}"]=ok.mean()
        record[f"fp_le_{cap}_plus160"]=(ok&(d["micro"].sum(0)>=160)).mean()
        record[f"fp_le_{cap}_plus160_tape33"]=(ok&(d["micro"].sum(0)>=160)&(d["micro"][P.index("tape")]>=33)).mean()
    for i,p in enumerate(P):
        u=dict(record)
        u={k:u[k] for k in ("arm","axis","n","k")}
        u["removed"]=p
        for m,j in (("fp","normal"),("micro","tiny")):
            stats(u,m,(d[m].sum(0)-d[m][i])/(denoms[j].sum()-denoms[j][i]))
        tails.append(u)
    return record


def main():
    prior,pool=parents()[:2]
    assert read(prior)["pool"]==pool
    assert sha(parent_file(pool,"pool.jsonl").read_bytes())==read(pool)["sha256"]
    bins=defaultdict(list)
    counts=defaultdict(list)
    by=[]; moments=[]; omitted=[]; pair=[]
    for p,seed in zip(P,np.random.SeedSequence(RNG).spawn(len(P)),strict=True):
        expired()
        with np.load(parent_file(prior,p+".npz"),allow_pickle=False) as a:
            raw=a["raw"]; y=a["positive"]; tiny=a["tiny"]
            assert len(set(a["ids"]))==len(raw)==len(y)+N
        for k,mask in (("positive",y),("normal",~y),("tiny",tiny)):
            counts[k].append(mask.sum())
        rng=np.random.default_rng(seed)
        order=rng.random((REPEAT,N)).argsort(axis=1,kind="stable")
        np.save(OUT/(p+".order.npy"),order.astype(np.uint8),allow_pickle=False)
        for n in (16,32,48):
            samples=raw[order[:,16:16+n]]
            for j,arm in enumerate(VIEWS.values()):
                v=samples[:,:,j]
                r=dict(product=p,arm=arm,n=n)
                stats(r,"mu",v.mean(1));stats(r,"sigma",v.std(1))
                r["cv"]=v.std(1).std()/v.std(1).mean()
                moments.append(r)
        for arm,axis,n,k,result,flags in experiment(raw,y,tiny,order):
            key=arm,axis,n,k
            bins[key].append(np.stack([result[name] for name in METRICS],axis=0))
            if arm in MAIN:
                o=dict(product=p,arm=arm,axis=axis,n=n,k=k,neg=(~y).sum(),tiny=tiny.sum(),pos=y.sum())
                for name,vals in result.items():
                    stats(o,name,vals)
                o["same_train"]=result["false_train"].mean()/8
                o["dev_fp"]=result["fp"].mean()/(~y).sum()
                o["both_tape"]=np.mean((result["fp"]<=2)&(result["micro"]>=33)) if p=="tape" else ""
                o["any_switch"]=((flags.mean(0)>0)&(flags.mean(0)<1)).sum()
                by.append(o)
    denoms={k:np.asarray(v) for k,v in counts.items()}
    values={k:np.stack(v,axis=0) for k,v in bins.items()}
    np.savez_compressed(OUT/"draws.npz",**{".".join(map(str,k)):m for k,m in values.items()})
    data={k:dict(zip(METRICS,v.transpose(1,0,2),strict=True)) for k,v in values.items()}
    total=[pooled(k,d,denoms,omitted) for k,d in data.items()]
    for (method,axis,n,k),d in data.items():
        if method!="bound":
            continue
        for other in ("784b12f","mean"):
            c=data[other,axis,n,k]
            row=dict(axis=axis,n=n,k=k,other=other)
            for tag in ("micro","fp","tp"):
                diff=d[tag].sum(0)-c[tag].sum(0)
                stats(row,tag,diff)
                row[tag+"_gt"]=(diff>0).mean()
            row["lower_micro_no_fewer_fp"]=((d["micro"].sum(0)<c["micro"].sum(0))&
                                             (d["fp"].sum(0)>=c["fp"].sum(0))).mean()
            pair.append(row)
    focus=[r for r in total if r["arm"]=="bound"]
    table("folds.csv",total); table("main.csv",focus); table("moments.csv",moments)
    table("by.csv",by); table("omit.csv",omitted); table("paired.csv",pair)
    table("products.csv",[r for r in by if r["arm"]=="bound" and r["axis"]=="rank"])
    dump_metrics([metric("DINO29e2","six-dev",r["axis"]+str(r["n"])+"."+str(r["k"]),
            "expected_micro",r["micro_avg"],"count","main.csv") for r in focus])
    save("summary.json",dict(prior=prior,pool=pool,n=REPEAT,seed=RNG,metrics=METRICS,products=P,
          values="draws.npz product x metric x shuffle, independent permutations per product",
          rank="First 16 normalize, next n threshold at kth largest. Final eight are same-source tests.",
          moments="First 16 threshold by maximum. Following n for mean and k for sd, nested. Final eight tests.",
          caution="All shuffles reuse the same finite normals. Empirical 5% and 95% quantiles are split sensitivity, not confidence."))


if __name__=="__main__":
    main()
