"""MB05b. Center by other products' complete balanced panels, paired audit and uncertainty."""
from collections import Counter
from itertools import product
import csv
import numpy as np
from common import parent_file,save
from scorecard import parents,table
from rowlink.score import load
from binding.panel import P,CS

# Enumerate all 6^6 ordered product draws, not independent rows or worker perturbations.
W=np.array([np.bincount(x,minlength=6) for x in product(range(6),repeat=6)])
assert W.shape==(46656,6)


def readcsv(run,name):
    return list(csv.DictReader(parent_file(run,name).read_text().splitlines()))


def uncertainty(a,b):
    assert a.shape==b.shape and a.shape[0]==12
    delta=(a.astype(float)-b).reshape(6,-1).mean(1)
    lo,hi=np.quantile((W@delta)/6,[.025,.975])
    return dict(n=a.size,ac=int(a.sum()),bc=int(b.sum()),gain=int((a&~b).sum()),loss=int((b&~a).sum()),
          delta=delta.mean(),q025=lo,q975=hi,up=int((delta>0).sum()),down=int((delta<0).sum()))


def center(g):
    fit=g[::2].mean(axis=1,keepdims=True)
    assert fit.shape==(6,1,16)
    means=np.stack([fit[np.arange(6)!=p].mean(axis=0) for p in range(6)])
    return np.repeat(means,2,axis=0)


def tally(g):
    # Formula independent of score.py and compose.py. Labels first used at comparison.
    u=np.array([[s] for s,t in CS])
    v=np.array([[t] for s,t in CS])
    sign=np.array([1,1,-1,-1])
    a=g[:,:,:4]*sign
    b=g[:,:,4:8]*sign
    c=g[:,:,8:12]
    d=g[:,:,12:]
    metrics=dict(top=a*u>0,bottom=b*v>0,same=c*u*v>0,different=d*u*v<0)
    for label,i,j,s,t in [('two',a,b,c,d),('four',a[:,:,:2]+a[:,:,2:],b[:,:,:2]+b[:,:,2:],
                               c[:,:,:2]+c[:,:,2:],d[:,:,:2]+d[:,:,2:])]:
        metrics[label+'-loc']=(i*u>0)&(j*v>0)
        metrics[label+'-eq']=i*j*u*v>0
        metrics[label+'-rel']=(s-t)*u*v>0
        metrics[label+'-answer']=((s*u*v>0)&(t*u*v<0))
        metrics[label+'-safe']=(i*u>.1)&(j*v>.1)
    return metrics


def counts(d,ix):
    return {k:int(v[ix].sum()) for k,v in d.items()}


def main():
    run,srun,crun=parents()[:3]
    meta,rec,data=load(run)
    assert [d["product"] for d in data]==[p for p in P for _ in range(2)]
    assert meta["start"]==1 and meta["end"]==3
    prefix=meta["model"]+"B-compress"
    ds=readcsv(crun,prefix+"-decomp.csv")
    ts=readcsv(srun,prefix+"-task.csv")
    by={arm:np.array([[p[0]-p[1] for p in z["arms"][arm]["pair"]] for z in rec]).reshape(-1,4,16)
        for arm in meta["rows"]}
    folds,intervals,byproduct,flows,words=[],[],[],[],[]
    scopes=dict(all=slice(None),pilot=slice(0,None,2),added=slice(1,None,2))
    raw={arm:tally(g) for arm,g in by.items()}
    for arm,g in by.items():
        m=raw[arm]
        for row in ds:
            if row["arm"]!=arm or row["combine"] not in ("one","colors"):
                continue
            t={"one":"two","colors":"four"}[row["combine"]]
            for key,col in (("eq","calc"),("loc","located"),("rel","direct")):
                a=m[t+'-'+key]
                assert int(row[col])==a.sum() and int(row[col+'4' if key!='loc' else 'loc4'])==a.all(axis=1).sum()
        for i,task in enumerate(("top","bottom","same","different")):
            selected=[r for r in ts if r["task"]==task and r["arm"]==arm]
            row,=selected
            assert int(row["correct"])==m[task].sum()
            seen=Counter()
            nfree=0
            for z in rec:
                for qid in range(4*i,4*i+4):
                    word=meta["vocab"][str(z["arms"][arm]["top"][qid])]
                    seen[word]+=1
                    side={"top":z["u"],"bottom":z["v"],"same":z["u"]*z["v"],
                          "different":-z["u"]*z["v"]}[task]
                    if i<2 and qid%4>1:
                        side=-side
                    nfree+=int(word==meta["questions"][qid]["answers"][int(side<0)])
            assert sum(seen.values())==192 and nfree==int(row["hit"])
            for word,count in seen.items():
                words.append(dict(arm=arm,task=task,word=repr(word),count=count))
        for name,bias in (("raw",0.),("full",center(by['full'])),("own",center(g))):
            meas=tally(g-bias)
            for scope,ids in scopes.items():
                folds.append(dict(arm=arm,bias=name,scope=scope,n=meas['top'][ids].size,**counts(meas,ids)))
        for j,prod in enumerate(P):
            byproduct.append(dict(arm=arm,product=prod,**counts(m,slice(2*j,2*j+2))))
        for a,b in (('two-eq','two-rel'),('four-eq','four-rel'),('four-loc','four-rel'),
                    ('two-loc','two-rel'),('four-loc','four-safe')):
            intervals.append(dict(arm=arm,a=a,base=arm,b=b,**uncertainty(m[a],m[b])))
        for base in ('full','both'):
            for t in ('two','four'):
                cp=raw[base]
                for key in ('eq','loc','rel'):
                    a=t+'-'+key
                    intervals.append(dict(arm=arm,a=a,base=base,b=a,**uncertainty(m[a],cp[a])))
                located,answer=t+'-loc',t+'-answer'
                have=cp[located]
                gone=have&~m[located]
                rich=cp[answer]
                flows.append(dict(arm=arm,base=base,questions=t,n=have.size,
                   loc=int(have.sum()),lost_loc=int(gone.sum()),gained_loc=int((~have&m[located]).sum()),
                   lost_loc_keep_rel=int((gone&rich&m[answer]).sum()),rel=int(rich.sum()),
                   lost_rel=int((rich&~m[answer]).sum()),
                   lost_rel_keep_loc=int((rich&~m[answer]&have&m[located]).sum()),
                   joint=int((have&rich).sum())))
    for key,tab in (("folds",folds),("flows",flows),("intervals",intervals),("words",words),
                    ("combined-products",byproduct)):
        table(prefix+'-'+key+'.csv',tab)
    save("summary.json",dict(inputs=parents(),model=meta['model'],n=len(data),all_checks=True,
         verified=[srun,crun],draws=len(W),summary=[r for r in folds if r['bias']=='raw' and r['scope']=='all']))


if __name__=="__main__":
    main()
