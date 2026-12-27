"""D49d. Disjoint normal selection and finite-reservoir threshold donors."""
from collections import Counter
import numpy as np
from common import OUT,expired,parent_file,save
from contrast.score import P
from prodmapping.decide import fields,array_space,shortlist
from prodmapping.summary import token
from prodmapping.review import code
from productmix.upper import load_csv
from reexpand.cutoffs import values
from scorecard import parents,read,table

SEED=490040
B=256
KEYS=("tp","micro","fp","half","cover","pure")
CHOICES=("quota.primary","quota.reverse","quota.cv","quota.cv16","menu.all.primary")
POLICIES=("T","R","Rc")


def assign(z,keys,cfg,plan):
    # Decisions and donor splits are computed without passing target rows.
    rng=np.random.default_rng(SEED)
    orders=np.array([[rng.permutation(56) for p in range(6)] for _ in range(B)])
    np.testing.assert_array_equal(np.sort(orders),np.broadcast_to(np.arange(56),orders.shape))
    mask=np.argsort(orders,axis=2)<16
    np.save(OUT/"indices.npy",orders)
    vals=fields(z)
    grid=array_space(6,10)
    quote=read(cfg["cost"],"prices.json")
    cost=np.array([quote[k] for k in keys])
    quote=cost[grid].mean(1)
    space=grid[(quote[:,0]<=13.8)&(quote[:,1]<=.05)]
    assert len(space)==cfg["grid"]["price"]
    i=np.arange(6)
    results=[]
    for u in range(-1,B):
        if u%32==0:
            expired()
        sub=np.ones((6,56),bool) if u<0 else mask[u]
        n=int(sub[0].sum())
        assert np.all(sub.sum(1)==n)
        a,b,c=[(vals[k]*sub[:,None,:,None]).sum((2,3))/(n*8) for k in ("primary","joint","pure")]
        def quota(x):
            idx=np.lexsort((i,*[mat[:,4]-mat[:,6] for mat in (c,b,x)]))
            return np.where(np.isin(i,idx[:3]),6,4)
        clean=z["normal"][i[:,None,None],np.arange(10)[None,:,None],np.nonzero(sub)[1].reshape(6,1,n)]
        def cv(v):
            return -np.log(v.std(2)/v.mean(2))
        hazard=(clean>z["cut"][:,:,None]).sum(2)[i,space].sum(1)
        feasible=hazard<=6*n/16
        candidates=np.flatnonzero(feasible if feasible.any() else hazard==hazard.min())
        winner=space[shortlist(candidates,[m[i,space].sum(1) for m in (a,b,c)])]
        primary=quota(a)
        actions=[primary,10-primary,quota(cv(clean)),quota(cv(z["fit"])),winner]
        if u<0:
            for name,v in zip(CHOICES,actions,strict=True):
                np.testing.assert_array_equal(plan["plans"][name],v)
        results.append((actions,feasible.sum()))
    return mask,dict(zip(CHOICES,np.stack([a for a,_ in results],axis=1),strict=True)),[v for a,v in results]


def distribution(margin,pool,q,y,tiny,keep):
    # Leading dimension includes one pooled replay, then B disjoint splits.
    assert margin.shape==(11,len(y)) and pool.shape==(11,56)
    assert keep.shape==(B,56) and np.all(keep.sum(1)==40)
    d=(pool[:,None,:]>=margin[:,:,None]).astype(np.int32)
    count=d@keep.T.astype(np.int32)
    gains=np.broadcast_arrays(y,tiny,~y,q[:,:,1],q[:,:,2])
    outcomes=[]
    for name in POLICIES:
        if name=="T":
            chance=np.broadcast_to((margin>0)[:,:,None],(*margin.shape,B+1))
        else:
            r=2 if name=="R" else 1
            chance=np.concatenate([np.array(values(56,30,r))[d.sum(2,keepdims=True)],
                                   np.array(values(40,30,r))[count]],axis=2)
        measured=np.einsum("ijb,kij->bik",chance,np.array(gains))
        pure=np.broadcast_to(q[:,:,1].sum(1)[None,:,None],(B+1,11,1))
        outcomes.append(np.concatenate([measured,pure],axis=2))
    return np.stack(outcomes,axis=1)


def verify(summary,dense,dynamic,slot,p,z,keep,keys,log,orig,src):
    base=read(dynamic)["fixed"]
    old=read(base,p+".json")
    info=read(src,p+".json")
    assert old["rest"]==info["normal"] and old["refs"]==info["refs"]
    assert read(dense,p+".json")["ids"]==old["ids"]
    rows=[r for r in log if r["product"]==p and r["arm"]=="main"]
    n=len(rows)
    assert info["fit"]+[r["id"] for r in rows]==old["ids"][:16+n]
    flag=np.array([int(r["alert"]) for r in rows])
    tiny=np.array([int(r["tiny"]) for r in rows],bool)
    pos=np.array([int(r["positive"]) for r in rows],bool)
    with np.load(parent_file(dense,p+".npz")) as f:
        raw=np.stack([f[k+".s"][:16+n] for k in keys])
        quality=np.stack([f[k+".quality"][:,1,1,:3] for k in keys])
    fit=raw[:,:16]
    clean=z["normal"][slot]
    np.testing.assert_array_equal(fit,z["fit"][slot])
    with np.load(parent_file(base,p+".npz")) as f:
        for j,k in enumerate(keys):
            if k+".s" in f:
                np.testing.assert_array_equal(raw[j],f[k+".s"][:16+n])
                np.testing.assert_array_equal(clean[j],f[k+".s"][-56:])
                np.testing.assert_array_equal(quality[j],f[k+".q"][:,1,:3])
    with np.load(parent_file(dynamic,p+".npz")) as f:
        take=f["maxHigh.4"]
    active=take[16:16+n]
    np.testing.assert_array_equal(active,[int(r["large"]) for r in rows])
    def combine(x,gate):
        dynamic=x[np.where(gate,6,4),np.arange(len(gate))]
        return np.concatenate([x,dynamic[None,:]])
    def standard(v):
        return (v-fit.max(1,keepdims=True))/fit.std(1,keepdims=True)
    q=combine(quality,active)
    margin=combine(standard(raw[:,16:]),active)
    pool=combine(standard(clean),take[-56:])
    np.testing.assert_array_equal(margin[-1]>0,flag)
    a=distribution(margin,pool,q,pos,tiny,keep)
    for t,name in enumerate(POLICIES):
        compare=[float(orig[name+"_"+k]) for k in KEYS[:5]]
        np.testing.assert_allclose(a[0,t,-1,:5],compare,atol=1.e-9,rtol=0)
    return a


def assess(scores,plans,prices,keys,old):
    # scores: [split,rule,product,arm,endpoint]. Plans: [split,product].
    ix=np.arange(6)
    rows=[];by=[];frequency=[];records=[]
    for name,vec in list(plans.items())+[(k,np.full((B+1,6),j)) for j,k in enumerate(keys+["main"])]:
        for i,p in enumerate(P):
            for arm,n in sorted(Counter(vec[1:,i]).items()):
                frequency.append(dict(name=name,product=p,arm=arm,count=n,p=n/B,frozen=vec[0,i]))
        weight=np.eye(11)[vec]
        for random in range(1+int(name in ("quota.primary","menu.all.primary"))):
            rule=name+(".perm" if random else "")
            w=weight.mean(1,keepdims=True).repeat(6,axis=1) if random else weight
            details=np.einsum("brijk,bij->brik",scores,w)
            total=details.sum(2)
            if not random:
                target=old[name]
                vals=[float(target[k]) for k in ("tp","micro","fp","half2048")]
                np.testing.assert_allclose(total[0,0,:4],vals,atol=1.e-9,rtol=0)
                np.testing.assert_allclose(total[0,0,4]/213,float(target["capture2048"]),atol=1.e-10,rtol=0)
            for r,cut in enumerate(POLICIES):
                a=total[:,r]
                for pool,sel in (("shared56",slice(0,1)),("disjoint40",slice(1,None))):
                    x=a[sel]
                    avg=dict(zip(KEYS,x.mean(0)))
                    rows.append(dict(pool=pool,rule=cut,name=rule,**avg,sd_half=x[:,3].std(),
                          p05_half=np.quantile(x[:,3],.05),p95_half=np.quantile(x[:,3],.95),
                          sd_fp=x[:,2].std(),gap_main=(x[:,3]-scores[sel,r,:,-1,3].sum(1)).mean(),
                          gap_98=(x[:,3]-scores[sel,r,:,4,3].sum(1)).mean()))
                    for i,p in enumerate(P):
                        by.append(dict(pool=pool,rule=cut,name=rule,product=p,
                             **dict(zip(KEYS,details[sel,r,i].mean(0)))))
                if name in CHOICES:
                    records.extend(dict(split=b,rule=cut,name=rule,code=code(vec[b]),feasible=prices[b],
                         **dict(zip(KEYS,a[b]))) for b in range(1,B+1))
    table("shift.csv",rows)
    table("shift_by.csv",by)
    table("frequency.csv",frequency)
    table("splits.csv",records)


def main():
    summary,dense,dynamic=parents()[:3]
    cfg=read(read(summary)["plan"])
    plan=read(read(summary)["plan"],"choices.json")
    keys=plan["arms"]
    index=[plan["slots"].index(token(p)) for p in P]
    z=dict(np.load(parent_file(cfg["projection"],"normal.npz")))
    mask,plans,feasible=assign(z,keys,cfg,plan)
    plans={k:a[:,index] for k,a in plans.items()}
    jobs={p:job for job in read(cfg["projection"])["jobs"] for p in read(job)["products"]}
    orig={x["product"]:x for x in load_csv(dynamic,"by") if x["arm"]==read(dynamic)["primary"]}
    old={x["name"]:x for x in load_csv(summary,"summary") if x["scenario"]=="observed"}
    log=load_csv(read(summary)["source"],"all")
    scores=np.stack([verify(summary,dense,dynamic,j,p,z,~mask[:,j],keys,log,orig[p],jobs[p])
                     for p,j in zip(P,index,strict=True)],axis=2)
    assess(scores,plans,feasible,keys,old)
    save("summary.json",dict(summary=summary,dynamic=dynamic,dense=dense,seed=SEED,repeats=B,products=P,
         chosen=16,remaining=40,fallback=int(sum(v==0 for v in feasible[1:])),unique={k:len(set(map(tuple,v[1:]))) for k,v in plans.items()},
         note="Mean over disjoint pilot/donor splits. Shared56 reuses selected images. T16 fixed. R is rank 2, Rc rank 1, of 30."))
if __name__=="__main__":
    main()
