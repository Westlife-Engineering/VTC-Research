"""DINO27e2c. Retrospective evaluation of sealed normal-only probabilities."""
import numpy as np
from common import expired,save,parent_file,sha
from contrast.score import P
from scorecard import parents,read,table,dump_metrics,metric
from productmix.upper import Board,load_csv,TARGET

CHECK="4ad31e6c5ac25d716d99f2acf0ccc6cb0795dfc656411b54cbf32ba5e6361847"


def events(job,b):
    grid={k:[] for k in b.allkeys}
    for r in load_csv(job,"all"):
        if r["arm"] in grid:
            grid[r["arm"]].append(r)
    readout={}
    for k,v in grid.items():
        a=np.array([int(r["alert"]) for r in v],bool)
        tiny=np.array([int(r["tiny"]) for r in v],bool)
        y=np.array([int(r["positive"]) for r in v],bool)
        z=np.array([float(r["cover2048"] or 0.) for r in v])
        assert np.array_equal([r["id"] for r in v],[r["id"] for r in b.items])
        readout[k]=dict(tp=a&y,fp=a&~y,micro=a&tiny,joint2048=a&(z>0.),half2048=a&(z>=.5))
    return {m:np.stack([readout[k][m] for k in b.allkeys]) for m in readout[TARGET]}


def bernoulli(prob,goal,fp):
    dist=np.ones(1)
    for p in np.clip(prob,0.,1.):
        if p>0:
            dist=np.convolve(dist,[1.-p,p])
    assert np.isclose(dist.sum(),1.) and np.isclose(dist@np.arange(len(dist)),prob.sum())
    lo,hi=np.searchsorted(dist.cumsum(),[.025,.975])
    return dict(lo=lo,hi=hi,sd=np.sqrt(np.sum(prob*np.maximum(0.,1.-prob))),
                reaches=dist[:goal+1].sum() if fp else dist[goal:].sum())


def coin(b,a,w,out):
    prob=w.T@b.member[:,::2]
    for m,mat in a.items():
        gain=(prob*(mat[:-1]&~mat[-1])).sum()
        loss=(prob*(~mat[:-1]&mat[-1])).sum()
        q=np.sum(prob*mat[:-1],axis=0)
        val=out[m]
        goal=mat[-1].sum()
        assert abs(q.sum()-val)<1.e-8 and abs(goal+gain-loss-val)<1.e-8
        yield dict(family=b.family,policy=out["policy"],metric=m,goal=goal,
                   expected=val,gain=gain,loss=loss,**bernoulli(q,goal,m=="fp"))


def stability(b,v,w):
    delete=np.asarray(v["delete"])
    for i,p in enumerate(P):
        tv=np.abs(w[i]-delete[i]).sum(1)/2
        o=dict(family=b.family,product=p,tv=tv.mean(),worst=tv.max(),changes=int((tv>1.e-6).sum()))
        for m in ("micro","tp","fp","joint2048","half2048","mean"):
            a=b.val[m][i] if m!="mean" else b.times[i,:-1]
            q=delete[i]@a
            o[m]=w[i]@a
            o[m+"_min"]=q.min()
            o[m+"_max"]=q.max()
        yield o


def main():
    source,proj,*jobs=parents()
    assert sha(parent_file(source,"choices.json").read_bytes())==CHECK
    assert read(source)["source"]==proj and jobs==read(proj)["ids"][:4]
    sealed=read(source,"choices.json")
    stats=[]; by=[]; paired=[]; effects=[]
    for job,v in zip(jobs,sealed,strict=True):
        b=Board(job)
        a=events(job,b)
        assert b.keys==v["keys"]
        for rate in (None,.01,.05):
            expired()
            b.scenario(rate)
            if rate is None:
                np.testing.assert_allclose(v["prices"],b.val["mean"].sum(0),atol=1.e-8,rtol=0)
                effects.extend(stability(b,v,np.asarray(v["policy"]["normal"])))
            for method,weights in v["policy"].items():
                w=np.array(weights)
                assert np.isclose(w.sum(1),1.).all() and w.min()>=-1.e-12
                base=dict(family=b.family,scenario=b.rate,policy=method)
                o=dict(**base,budget=b.gold["mean"],tail=b.tail,risk=np.mean((w*v["loss"]).sum(1)),
                       estimated=np.mean(w@v["prices"]),**b.summary(w))
                rows=[dict(**base,**r) for r in b.details(w)]
                fail_ms=np.array([r["mean"]>r["budget"]+1.e-8 for r in rows])
                fail_fp=np.array([r["fp"]>r["target_fp"]+1.e-8 for r in rows])
                fail_p95=np.array([r["p95"]>r["tail"]+1.e-8 for r in rows])
                o.update(over_ms=fail_ms.sum(),over_fp=fail_fp.sum(),over_p95=fail_p95.sum(),
                         locally_ok=(~(fail_ms|fail_fp|fail_p95)).sum())
                if rate is None:
                    paired.extend(coin(b,a,w,o))
                by.extend(rows); stats.append(o)
    table("full.csv",stats)
    table("observed.csv",[r for r in stats if r["scenario"]=="observed"])
    table("by.csv",by)
    table("paired.csv",paired)
    table("normal.csv",[r for r in by if r["scenario"]=="observed" and r["policy"]=="normal"])
    table("coin.csv",[r for r in paired if r["policy"]=="normal"])
    table("sensitivity.csv",effects)
    dump_metrics([metric("DINO27e2","six-dev",r["family"]+"."+r["policy"],"expected_micro",r["micro"],
                 "expected_count","observed.csv") for r in stats if r["scenario"]=="observed"])
    save("summary.json",dict(lock=source,jobs=jobs,sha=CHECK,rows=len(stats),
         cohort="Observed, 1% and 5% affect empirical service distributions only; original counts for quality.",
         draws="Exact conditional on dev outcomes, independent draw per item. No sampling or operating guarantee.",
         policy="Source fit only, 12 ms chosen after seeing prior aggregate hardware times; fixed prices pooled across dev.",
         sensitivity="Alter selection probabilities only, with one fit removed from each product separately."))


if __name__=="__main__":
    main()
