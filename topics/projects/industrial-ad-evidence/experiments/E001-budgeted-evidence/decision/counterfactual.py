"""U23. Keep product-specific histograms of realized exit depths fixed.

Compute exact per-item marginal decisions under random assignment,
including rethresholding on independent shuffles of the 16 training
normals. Sample permutations only for the conditional spread. For
binary comparisons only: successful early exit need not recover a score.
"""
from itertools import product
from math import factorial
import numpy as np
from common import expired,save
from decision.sequence import ARMS,BLOCKS,reference,decisions
from contrast.score import P,NAMES,load
from evidence.policy import standard
from scorecard import parents,read,table,metric,dump_metrics
from vision.analyze import reduce

KEYS=("clip12_100","tri12","quad","four_wide","clip16_50","tri")
N=4096
SEED=230801


def prefixes(z,pair,steps):
    """Stop at an assigned depth even when that guard is inconclusive."""
    d=[j for j,r in steps]+[pair[1]]
    s=[reference(z,(j,j),steps[:i]) for i,(j,_) in enumerate(steps)]
    s.append(reference(z,pair,steps))
    return np.array(d),np.stack(s,axis=1)


def distribution(matrix,histogram):
    """Exact distribution of the maximum score under uniform assignments.

    For each partial vector of assigned exit counts, keep an array of
    integer multiplicities by running maximum. Identical exits are not
    distinguishable. Strict comparison against ties is handled separately.
    """
    n,levels=matrix.shape
    assert n==sum(histogram) and n<=16 and len(histogram)==levels
    unique=np.unique(matrix)
    x=np.searchsorted(unique,matrix)
    start=np.zeros(len(unique),np.int64);start[0]=1
    active={(0,)*levels:start}
    for i in range(n):
        nxt={}
        for state,c in active.items():
            for j in range(levels):
                if state[j]==histogram[j]:
                    continue
                dest=state[:j]+(state[j]+1,)+state[j+1:]
                v=nxt.setdefault(dest,np.zeros_like(c))
                k=x[i,j]
                v[k:]+=c[k:]
                v[k]+=c[:k].sum()
        active=nxt
    assert list(active)==[tuple(histogram)]
    counts=active[tuple(histogram)]
    denom=factorial(n)
    for k in histogram:
        denom//=factorial(k)
    assert counts.sum()==denom
    return unique[counts>0],counts[counts>0]


def exact(matrix,histogram,cuts,counts):
    """E[alarm] integrates over label-blind assignment and independent cut."""
    mass=histogram/histogram.sum()
    cdf=np.r_[0,np.cumsum(counts)]/counts.sum()
    return cdf[np.searchsorted(cuts,matrix,side="left")]@mass


def shuffle(rng,act,mat,n=N):
    perm=rng.permuted(np.broadcast_to(act,(n,len(act))),axis=1)
    return perm,mat[np.arange(len(act)),perm]


def bootstrap(rng,values,n=N):
    # Same resampled examples per comparison within a stratum of size len(values).
    v=np.asarray(values)
    return v[rng.integers(len(v),size=(n,len(v)))].sum(1) if len(v) else np.zeros(n)


def counts(x,ix):
    return x[...,ix].sum(-1)


def study(z,n,g,p,m,arm,rng):
    pair,steps=ARMS[arm]
    d,a=prefixes(z,pair,steps)
    t=a[:16,-1].max()
    pred,depth,reads=decisions(z,t,pair,steps)
    loc=np.searchsorted(d,depth)
    assert np.all(d[loc]==depth) and np.all(reads==loc+1)
    assert np.array_equal(a[np.arange(len(a)),loc]>t,pred)
    book=a>t
    assert np.all((book==pred[:,None])|(np.arange(len(d))<loc[:,None]))
    dev=slice(16,n)
    pos=g["pos"]-16;neg=g["neg"]-16
    tiny=pos[g["tiny"][g["pos"]]]
    large=pos[~g["tiny"][g["pos"]]]
    assert sorted(np.r_[pos,neg])==list(range(n-16))
    a=a[:n];pred=pred[dev];book=book[dev];act=loc[dev]
    first=np.argmax(book==pred[:,None],axis=1)
    normal_hist=np.bincount(loc[:16],minlength=len(d))
    dev_hist=np.bincount(act,minlength=len(d))
    uniq,mul=distribution(a[:16],normal_hist)
    base=dict(product=p,model=m,arm=arm)
    scope=dict(**base,items=len(act),micro=int(pred[tiny].sum()),tp=int(pred[pos].sum()),fp=int(pred[neg].sum()),
        depth=d[act].sum(),reads=(act+1).sum(),first_same=d[first].sum(),
        any_disagreement=np.any(book!=pred[:,None],axis=1).sum(),
        changed_from_first=(book[:,0]!=pred).sum(),
        reach_late=np.sum(act==len(d)-1),equal_late=np.sum((act==len(d)-1)&(book[:,0]==pred)),
        fits=int(mul.sum()),cuts=len(uniq),cut=t,
        min_cut=uniq[0],max_cut=uniq[-1],equal_cut=float(mul[uniq==t].sum()/mul.sum()))
    export=dict(levels=d.tolist(),scores=a.tolist(),actual=loc[:n].tolist(),cut=float(t),
        shuffled_cut=uniq.tolist(),multiplicities=mul.tolist(),dev_hist=dev_hist.tolist(),train_hist=normal_hist.tolist())
    rows=[];draws={};byexit=[];comparisons={};ran={}
    def put(key,r,blocks,lookup):
        comparisons[key]=(np.asarray(r,dtype=float),int(blocks),int(lookup))
    for i,k in enumerate(d):
        cut=a[:16,i].max()
        put(f"fixed{k}.same",book[:,i],k*len(act),(i+1)*len(act))
        put(f"fixed{k}.own",a[dev,i]>cut,k*len(act),(i+1)*len(act))
        here=act==i
        entry=dict(**base,stage=k,count=here.sum(),alarm=pred[here].sum(),normal=here[neg].sum(),
            changed=int(np.sum((book[:,0]!=pred)&here)),changed_last=int(np.sum((book[:,i-1]!=pred)&here)) if i else 0)
        for k0,ix in (("micro",tiny),("large",large),("fp",neg)):
            for what,flags in (("items",here),("alarms",here&pred),
                    ("up",here&pred&~book[:,0]),("down",here&~pred&book[:,0])):
                entry[k0+"_"+what]=flags[ix].sum()
        byexit.append(entry)
    raw=reference(z,pair,())
    put("uncapped",raw[dev]>raw[:16].max(),pair[1]*len(act),2*len(act))
    put("first_only",z[d[0]][dev]>z[d[0]][:16].max(),d[0]*len(act),len(act))
    perm,forced=shuffle(rng,act,a[dev])
    fit=shuffle(rng,loc[:16],a[:16])[1].max(1)
    assert np.isin(fit,uniq).all()
    assert np.all(d[perm].sum(1)==scope["depth"]) and np.all((perm+1).sum(1)==scope["reads"])
    for name,v,thr,mass in (("same",np.full(N,t),np.array([t]),np.ones(1,int)),("refit",fit,uniq,mul)):
        key="shuffle."+name
        q=exact(a[dev],dev_hist,thr,mass)
        ans=forced>v[:,None]
        assert np.max(np.abs(ans.mean(0)-q))<.06
        put(key,q,scope["depth"],scope["reads"])
        dif=ans!=pred
        ran[key]=dict(micro=counts(ans,tiny),tp=counts(ans,pos),fp=counts(ans,neg),changed=dif.sum(1),
                early=np.sum(perm<act,axis=1),late=np.sum(perm>act,axis=1),lost_blocks=np.maximum(d[act]-d[perm],0).sum(1))
        if name=="same":
            assert not np.any(dif&(perm>=act))
            assert np.array_equal(np.max(np.abs(book@dev_hist/len(act)-q))<1.e-12,True)
        export[key]=q.tolist()
    for key,(r,blocks,lookup) in comparisons.items():
        out=dict(**base,other=key,items=len(act),blocks=blocks,reads=lookup,changed=np.abs(r-pred).sum())
        draws[key]={}
        for k,ix in (("micro",tiny),("large",large),("fp",neg)):
            x=pred[ix].astype(float);y=r[ix]
            out[k]=y.sum()
            out[k+"_up"]=(x*(1-y)).sum()
            out[k+"_down"]=((1-x)*y).sum()
            out[k+"_delta"]=(x-y).sum()
            draws[key][k]=bootstrap(rng,x-y)
        out["tp"]=out["micro"]+out["large"]
        rows.append(out)
    return scope,rows,byexit,draws,ran,export


def main():
    u22=parents()[0]
    root=read(u22)["source"]
    table_index=read(root)["index"]
    rng=np.random.default_rng(SEED)
    scopes=[];rows=[];stages=[];boots={};assign={}
    for p in P:
        old=read(u22,p+".json")
        items={}
        for m in ("3B","7B"):
            expired()
            name,side,size,samples,h,g,x,_=load(table_index[p]["392"][m])
            assert (name,side,size)==(p,392,m) and old["ids"]==[r["id"] for r in samples+h]
            z={k:standard(reduce(x[:,NAMES.index("b"+str(k))],2)) for k in BLOCKS}
            n=len(samples)
            for arm in KEYS:
                scope,rec,step,boot,ran,export=study(z,n,g,p,m,arm,rng)
                orig=old["plans"][m][arm]
                assert export["cut"]==orig["cut"]
                assert np.array_equal(np.asarray(export["scores"])[:,-1],orig["scores"][:n])
                assert np.asarray(export["levels"])[export["actual"]].tolist()==orig["depth"][:n]
                items[m+"."+arm]=export
                scopes.append(scope);rows.extend(rec);stages.extend(step)
                for other,draw in boot.items():
                    boots.setdefault((m,arm,other),[]).append(draw)
                for other,draw in ran.items():
                    assign.setdefault((m,arm,other),[]).append(draw)
        save(p+".json",dict(ids=old["ids"][:n],items=items))
    def total(src,keys,skip=()):
        out=[]
        for key in dict.fromkeys(tuple(r[k] for k in keys) for r in src):
            use=[r for r in src if tuple(r[k] for k in keys)==key]
            assert [r["product"] for r in use]==list(P)
            a=dict(zip(keys,key))
            a.update({k:sum(r[k] for r in use) for k in use[0] if k not in keys and k not in skip and k!="product"})
            out.append(a)
        return out
    main=total(scopes,("model","arm"),("fits","cuts","cut","min_cut","max_cut","equal_cut"))
    changes=total(rows,("model","arm","other"))
    levels=total(stages,("model","arm","stage"))
    metrics=[];spreads=[]
    for r in changes:
        key=r["model"],r["arm"],r["other"]
        ds=boots[key]
        assert len(ds)==6
        for k in ("micro","large","fp"):
            summed=sum(x[k] for x in ds)
            r[k+"_lo"],r[k+"_hi"]=np.quantile(summed,[.025,.975])
            v=np.asarray([u[k+"_delta"] for u in rows if (u["model"],u["arm"],u["other"])==key])
            loo=v.sum()-v
            r[k+"_min"],r[k+"_max"]=loo.min(),loo.max()
        if key in assign:
            d=assign[key]
            snap=dict(model=key[0],arm=key[1],other=key[2])
            for k in d[0]:
                v=sum(z[k] for z in d)
                snap[k+"_low"],snap[k+"_median"],snap[k+"_high"]=np.quantile(v,[.025,.5,.975])
                snap[k+"_mean"]=v.mean()
            spreads.append(snap)
            metrics.append(metric("U23","six-dev",".".join(key),"micro_difference",r["micro_delta"],"objects","changes.csv"))
            if key[0]=="7B":
                print(*key,*(round(r[k],3) for k in "micro fp changed micro_delta fp_delta".split()))
    for name,data in (("macro",main),("changes",changes),("exit",levels),("spread",spreads),
            ("product",scopes),("product-changes",rows),("product-exit",stages)):
        table(name+".csv",data)
    dump_metrics(metrics)
    save("summary.json",dict(source=u22,n=506,products=P,seed=SEED,replicates=N,
        prefix="At assigned depth, clip its score in reverse order by earlier guards. Terminal is unchanged.",
        same="Same threshold as actual full capped policy. Fixed and shuffled keep the original normalization.",
        refit="Fit exits independently permuted among trainfit and maximum of forced prefix scores recalculated.",
        distribution="Exact expectation via exit-count DP on trainfit and empirical marginal assignment to the dev objects.",
        spread="Independent product-stratified permutations conditional on exit histograms, 2.5/50/97.5 percentiles.",
        intervals="Paired stratified bootstrap of object-level differences from realized or expected comparator, conditional on normal pools, products, and exit histogram. No method-selection adjustment.",
        sign="other counts in micro/tp/fp, up/down and delta for actual minus other. Min/max delete one product, raw totals.",
        first_same="Clairvoyant earliest prefix agreeing with final decision, not implementable."))


if __name__=="__main__":
    main()
