"""Z05. Retrospective mask-level comparison to all same-product dev negatives."""
from math import comb
import numpy as np
from common import expired,save,sha
from scorecard import parents,read,table,metric,dump_metrics
from warp.score import load,labels,project,samples,P,ARMS,D

REPS=2048
ENDPOINTS=("local","other","difference","global","alarm")


def probabilities(q,neg):
    n=len(neg)
    values=np.array([comb(i,14)/comb(n,14) for i in range(n+1)])
    return values[(q[:,None,:]>neg[None,:,:]).sum(1)]


def centered(x):
    return x-x.mean(1,keepdims=True)-x.mean(0,keepdims=True)+x.mean()


def main():
    s,geometry,*runs=parents()
    assert read(s)["inputs"]==runs and read(s)["geometry"]==geometry
    grid=read(geometry,"grid.json")
    groups=[];summary=[];products=[];metrics=[];turns=[]
    for run in runs:
        model,_,maps=load(run,geometry)
        parts={k:[] for k in ENDPOINTS}
        for p in P:
            expired()
            _,rows=samples(p)
            pos,neg,tiny=labels(rows)
            t=pos[tiny]
            src=read(s,f"{model}-{p}.json")
            assert src["ids"]==[v["id"] for v in rows]
            masks=[rows[i] for i in t]
            density=[]; scores={k:[] for k in ENDPOINTS}
            for key in ARMS:
                _,counts,_,ratio=project(masks,np.array(grid[p][key]))
                density.append(np.log(ratio))
                x=maps[p,key][:,D.index(20)].astype(float)
                val=x@(counts/counts.sum(1,keepdims=True)).T
                # rows: query, columns: mask, same mask on all controls
                q=probabilities(val[t],val[neg])
                own=q.diagonal()
                other=(q.sum(0)-own)/(len(t)-1)
                full=np.array(src["scores"]["20.area."+key])[:,None]
                image=probabilities(full[t],full[neg])[:,0]
                group=dict(local=own,other=other,difference=own-other)
                group["global"]=image
                signal=(full[t,0]>max(full[:16,0]))
                group["alarm"]=signal.astype(float)
                if key=="uniform":
                    start=signal
                    initial=own
                else:
                    for action,mask in (("new",signal&~start),("lost",~signal&start)):
                        turns.append(dict(model=model,product=p,arm=key,change=action,n=int(mask.sum()),
                                          local_up=int(((own>initial)&mask).sum()),
                                          local_down=int(((own<initial)&mask).sum()),
                                          denser=int(((ratio>1+1e-10)&mask).sum()),
                                          sparser=int(((ratio<1-1e-10)&mask).sum())))
                for k,val in group.items():
                    scores[k].append(val)
                groups.append(dict(model=model,product=p,arm=key,n=len(t),density=ratio.mean(),
                                   **{k:v.mean() for k,v in group.items()}))
            xx=centered(np.stack(density).T)
            assert np.max(abs(xx.mean(0)))<1e-12 and np.max(abs(xx.mean(1)))<1e-12
            rng=np.random.default_rng(int(sha(("Z05/42/"+p).encode())[:12],16))
            ids=rng.random((REPS,len(t))).argsort(1)
            perm=xx[ids]
            var=(xx**2).mean()
            assert var>1e-10
            for key in ENDPOINTS:
                y=centered(np.stack(scores[key]).T)
                cov=(xx*y).mean()
                null=(perm*y[None]).mean((1,2))
                parts[key].append((var,cov,null))
                products.append(dict(model=model,product=p,stat=key,n=len(t),variance=var,slope=cov/var))
        for key in ENDPOINTS:
            var,cov,null=(np.asarray(v) for v in zip(*parts[key]))
            slope=cov.sum()/var.sum()
            leave=(cov.sum()-cov)/(var.sum()-var)
            perm=null.sum(0)/var.sum()
            row=dict(model=model,stat=key,slope=slope,leave_min=leave.min(),leave_max=leave.max(),
                     positive=int(sum(cov>1e-12)),null_mean=perm.mean(),null_lo=np.quantile(perm,.025),
                     null_hi=np.quantile(perm,.975),equiv_double=slope*np.log(2))
            print(row)
            summary.append(row)
            metrics.append(metric("Z05","six-dev",model+"."+key,"within_slope",slope,"fraction","z05-slope.csv"))
    from warp.score import aggregate
    table("z05-switch.csv",turns)
    table("z05-alarms.csv",aggregate(turns,("model","arm","change"),(),("n","local_up","local_down","denser","sparser")))
    table("z05-levels.csv",groups)
    table("z05-slope.csv",summary)
    table("z05-product.csv",products)
    dump_metrics(metrics)
    save("summary.json",dict(parent=s,geometry=geometry,runs=runs,reps=REPS,depth=20,n=213,
                             effect="Within-product, arm- and object-centered association per natural log density",
                             diagnostic="No masks at inference; class-mean covariance divided by class-mean variance."))


if __name__=="__main__":
    main()
