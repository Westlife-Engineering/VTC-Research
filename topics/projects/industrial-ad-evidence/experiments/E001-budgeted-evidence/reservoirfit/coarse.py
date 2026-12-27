"""DINO29e5b. Candidate inserted symmetrically into the half-population coarse gate."""
from itertools import product
import csv
import numpy as np
from common import expired,save,parent_file
from contrast.score import P
from scorecard import parents,read,table,dump_metrics,metric
from reservoirfit.compare import assets
from reservoirfit.rank import insert
from reservoirfit.joint import CUTOFFS, indicators, reduce

TOP=32


def coarse(fit,q,top):
    # Only the first view is visible here. Recalculate eligibility for each old row.
    r,other=insert(fit[:,:,0],q)
    return r<=top,other<=top,r


def solve(fit,test,top=TOP):
    yes,eligible,low=coarse(fit,test[:,:,0],top)
    # Full reads for the counterfactual. Production rejection does not use them.
    high=1+(fit[:,None,:,1]>=test[:,:,None,1]).sum(2)
    local=1+((fit[:,None,:,1]>=test[:,:,None,1])&eligible).sum(2)
    assert (local<=high).all() and (yes.astype(int)+eligible.sum(2)<=top).all()
    return yes,low,high,local


def verify():
    query=np.array(list(product((-1.,0.,.5,1.,2.),repeat=2)))
    patterns=np.array(list(product((0.,1.),repeat=6))).reshape(-1,3,2)
    yes,low,high,local=solve(patterns,np.broadcast_to(query,(len(patterns),len(query),2)),2)
    for i,fit in enumerate(patterns):
        for j,row in enumerate(query):
            cohort=np.vstack([fit,row])
            first,second=cohort.T
            rank=(first[:,None]>=first[None,:]).sum(0)
            active=rank<=2
            scores=np.where(active,second,-np.inf)
            order=(scores[:,None]>=scores[None,:]).sum(0)
            assert active[-1]==yes[i,j] and rank[-1]==low[i,j]
            assert (second>=second[-1]).sum()==high[i,j]
            if active[-1]:
                assert order[-1]==local[i,j]
            for k in (1,2):
                assert (order<=k).sum()<=k
                assert (yes[i,j] and local[i,j]<=k)==(order[-1]<=k)
    return len(patterns)*len(query)


def main():
    valid=verify()
    prior,first,last,control=parents()[:4]
    assert read(control)["jobs"]==[first,last] and read(control)["prior"]==prior
    with parent_file(control,"ranks.csv").open() as f:
        base={int(r["k"]):r for r in csv.DictReader(f) if r["arm"]=="high"}
    den={k:[] for k in ("tp","micro","fp")}
    bins={(k,name):[] for k in CUTOFFS for name in ("high","veto","local")}
    for p in P:
        expired()
        data,y,tiny=assets(p,prior,[first,last])
        v=data[16][:,:,[0,2]]
        fit=v[:,:64];test=v[:,64:]
        yes,low,high,local=solve(fit,test)
        for name,x in (("tp",y),("micro",tiny),("fp",~y)):
            den[name].append(x.sum())
        # An explicit short-circuited implementation. No score request outside 'yes'.
        high_full=np.full(yes.shape,65)
        high_restricted=np.full(yes.shape,65)
        for j in range(len(yes)):
            active=np.flatnonzero(yes[j])
            train=fit[j:j+1]
            yhat,keep,_=coarse(train,test[j:j+1,active,0],TOP)
            assert yhat.all()
            scores=test[j,active,1]
            compare=train[0,None,:,1]>=scores[:,None]
            high_full[j,active]=1+compare.sum(1)
            high_restricted[j,active]=1+(compare&keep[0]).sum(1)
        for k in CUTOFFS:
            z=np.zeros_like(yes)
            eligible=yes&(high<=k)
            local_alert=yes&(local<=k)
            assert np.array_equal(eligible,high_full<=k) and np.array_equal(local_alert,high_restricted<=k)
            for name,a in (("high",high<=k),("veto",eligible),("local",local_alert)):
                calls=z if name=="high" else yes
                out=indicators(a,y,tiny,calls,z,high<=k,z,low<=k)
                out.update(removed_fp=((high<=k)&~a&~y).sum(1),added_fp=(a&(high>k)&~y).sum(1),
                    kept_high=(a&(high<=k)&tiny).sum(1),skipped_fn=(~calls&tiny).sum(1) if name!="high" else np.zeros(len(a),int))
                bins[k,name].append((0.,{key:v[:,None] for key,v in out.items()}))
    by=[]
    total=[reduce(key,v,{k:np.asarray(t) for k,t in den.items()},by) for key,v in bins.items()]
    for r in total:
        anchor=base[r["k"]]
        if r["arm"]=="high":
            for k in ("micro","fp","tp","micro_sd","fp_sd","fp11_micro150","all5"):
                assert r[k]==float(anchor[k])
        assert np.isclose(r["micro"]-float(anchor["micro"]),r["gain"]-r["lost"])
        assert np.isclose(r["fp"]-float(anchor["fp"]),r["added_fp"]-r["removed_fp"])
    table("coarse.csv",total)
    table("coarse_by.csv",by)
    dump_metrics([metric("DINO29e5b","six-dev",r["arm"]+"."+str(r["k"]),"micro",r["micro"],
                         "count","coarse.csv") for r in total])
    save("summary.json",dict(prior=prior,jobs=[first,last],control=control,checks=valid,top=TOP,
        active="65-way conservative upper ranks <=32. Candidate plus all prior members re-evaluated.",
        result="veto uses 65-way high rank. local uses high rank conditional on eligibility.",
        equality="Explicit gated reads on selected queries reproduce the full-read controls.",
        boundary="Existing development scores only; no latency or new data."))


if __name__=="__main__":
    main()
