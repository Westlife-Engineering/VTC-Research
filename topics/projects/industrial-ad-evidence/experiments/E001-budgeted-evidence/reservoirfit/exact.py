"""DINO29e3. Conditional on original T scores, exact R order-statistic laws."""
from math import comb
import csv
from collections import defaultdict
import numpy as np
from scipy.stats import hypergeom
from common import expired,save,sha,parent_file
from contrast.score import P
from scorecard import read,parents,table,dump_metrics,metric
from reservoirfit.audit import fixed

CASES=((16,1),(32,1),(32,2),(48,1),(48,3),(56,1),(56,2),(56,3))
OUTCOMES=("micro","tp","fp","calls","calls_neg")
R=56


def weights(size,n,k):
    assert 1<=k<=n<=size
    counts=[comb(j,k-1)*comb(size-1-j,n-k) for j in range(size)]
    den=comb(size,n)
    assert sum(counts)==den
    return np.array([x/den for x in counts])


def law(values,w):
    return np.bincount(values,weights=w)


def describe(row,key,v,w,baseline):
    order=np.argsort(v)
    low,high=v[order[np.searchsorted(w[order].cumsum(),[.05,.95])]]
    avg=w@v
    row[key]=avg
    row[key+"_sd"]=np.sqrt(w@((v-avg)**2))
    row[key+"_lo"]=low
    row[key+"_hi"]=high
    row[key+"_old"]=baseline
    row[key+"_lt"]=w[v<baseline].sum()
    row[key+"_le"]=w[v<=baseline].sum()


def query(a,s,threshold,y,tiny,x):
    a1=s[None,:]>threshold[:,None]
    if a=="bound":
        call=(x-1.5<=threshold[:,None])&(threshold[:,None]<x+1.5)
        assert np.array_equal(np.where(call,a1,x>threshold[:,None]),a1)
    else:
        call=np.full(a1.shape,a=="mean")
    return dict(micro=(a1&tiny).sum(1),tp=(a1&y).sum(1),fp=(a1&~y).sum(1),
                calls=call.sum(1),calls_neg=(call&~y).sum(1))


def excess(m,b,k,h):
    # h developer normals exceed kth largest R of m. Under exchangeability,
    # at least h among top h+k-1 belong to development. Ties conservative.
    return float(hypergeom.sf(h-1,m+b,b,h+k-1)) if h>0 else 1.


def holm(rows,name):
    value=0.
    for j,r in enumerate(sorted(rows,key=lambda r:r["p_upper"])):
        value=max(value,(len(rows)-j)*r["p_upper"])
        r[name]=min(value,1.)


def rank_audit(p,arm,r,d):
    for k in (1,2,3):
        t=r[k-1]
        high=int((d>t).sum())
        yield dict(product=p,arm=arm,k=k,n_R=len(r),n_dev=len(d),cut=t,high=high,
                   ties=int((d==t).sum()),expected_null=len(d)*k/(len(r)+1),
                   high_no_Dmax=max(0,high-1),high_no_Rmax=int((d>r[k]).sum()),
                   p_upper=excess(len(r),len(d),k,high))


def collect(p,raw,y,tiny,parts,tests):
    z=(raw-raw[:16].mean(0))/raw[:16].std(0)
    for arm,f in fixed(z).items():
        r=np.sort(f[16:72])[::-1]
        old=f[:16].max()
        tests.extend(rank_audit(p,arm,r,f[72:][~y]))
        outcomes=query(arm,f[72:],np.r_[r,old],y,tiny,z[72:,0])
        for n,k in CASES:
            w=weights(R,n,k)
            row=dict(product=p,arm=arm,n=n,k=k,neg=(~y).sum(),pos=y.sum(),tiny=tiny.sum(),
                R_above_T=int((r>old).sum()),R_equal_T=int((r==old).sum()),R_ties=R-len(np.unique(r)))
            describe(row,"cut",r,w,old)
            for m,v in outcomes.items():
                describe(row,m,v[:-1],w,v[-1])
            for m,tot in (("micro","tiny"),("tp","pos"),("fp","neg")):
                row[m+"_rate"]=row[m]/row[tot]
                row[m+"_old_rate"]=row[m+"_old"]/row[tot]
            row["fpr5"]=w[outcomes["fp"][:-1]/row["neg"]<=.05].sum()
            row["fpr5_keep"]=w[(outcomes["fp"][:-1]/row["neg"]<=.05)&
                              (outcomes["micro"][:-1]>=row["micro_old"])].sum()
            parts[arm,n,k].append((row,w,outcomes))


def aggregate(key,data):
    arm,n,k=key
    rows=[r for r,_,_ in data]
    assert [r["product"] for r in rows]==list(P)
    ans=dict(arm=arm,n=n,k=k,all5=np.prod([r["fpr5"] for r in rows]),
             all5_keep=np.prod([r["fpr5_keep"] for r in rows]))
    for name in OUTCOMES:
        dist=np.ones(1)
        for r,w,obs in data:
            dist=np.convolve(dist,law(obs[name][:-1],w))
        assert np.isclose(dist.sum(),1.)
        describe(ans,name,np.arange(len(dist)),dist,sum(r[name+"_old"] for r in rows))
        assert np.isclose(ans[name],sum(r[name] for r in rows))
    for name,tot in (("micro","tiny"),("tp","pos"),("fp","neg")):
        for label in (name,name+"_old"):
            ans[label+"_rate"]=ans[label]/sum(r[tot] for r in rows)
            ans[label+"_macro"]=np.mean([r[label+"_rate"] for r in rows])
    # Joint probability of count constraints, retaining each product's threshold correlation.
    dist=np.ones((1,1))
    for r,w,obs in data:
        u=np.zeros((dist.shape[0]+r["tiny"],dist.shape[1]+r["neg"]))
        for micro,fp,q in zip(obs["micro"][:-1],obs["fp"][:-1],w,strict=True):
            if q:
                u[micro:micro+dist.shape[0],fp:fp+dist.shape[1]]+=q*dist
        dist=u
    assert dist.shape==(214,232) and np.isclose(dist.sum(),1.)
    assert np.isclose(np.arange(214)@dist.sum(1),ans["micro"])
    ans.update(fp11_micro160=dist[160:,:12].sum(),fp16_micro160=dist[160:,:17].sum(),
               fp11=dist[:,:12].sum(),both_original=dist[ans["micro_old"]:,:ans["fp_old"]+1].sum())
    return ans


def verify():
    from itertools import combinations
    from math import isclose
    for scores in (np.array([9.,7.,7.,2.,0.]),np.array([4.,3.,2.,1.,0.])):
        for n in range(1,len(scores)+1):
            for k in range(1,n+1):
                observed=np.array([u[k-1] for u in combinations(scores,n)])
                w=weights(len(scores),n,k)
                for v in scores:
                    assert isclose(w[scores<v].sum(),(observed<v).mean(),abs_tol=1e-14)
                    assert isclose(w[scores<=v].sum(),(observed<=v).mean(),abs_tol=1e-14)
    for k in range(1,5):
        all_ids=np.arange(7)
        above=[]
        for s in combinations(all_ids,4):
            above.append(s[k-1]+1-k)
        for h in range(4):
            assert isclose(excess(4,3,k,h),np.mean(np.asarray(above)>=h),abs_tol=1e-14)


def main():
    verify()
    prior,pool=parents()[:2]
    assert read(prior)["pool"]==pool and sha(parent_file(pool,"pool.jsonl").read_bytes())==read(pool)["sha256"]
    parts=defaultdict(list)
    tests=[]
    for p in P:
        expired()
        with np.load(parent_file(prior,p+".npz")) as a:
            collect(p,a["raw"],a["positive"],a["tiny"],parts,tests)
    holm(tests,"holm_all")
    for a in set(r["arm"] for r in tests):
        for k in (1,2,3):
            holm([r for r in tests if r["arm"]==a and r["k"]==k],"holm6")
    by=[r for data in parts.values() for r,_,_ in data]
    allrows=[aggregate(key,data) for key,data in parts.items()]
    with parent_file(prior,"pooled.csv").open() as f:
        control={(r["arm"],int(r["rank"])):r for r in csv.DictReader(f)
                 if r["norm"]=="T" and r["thresh"]=="R"}
    for row in allrows:
        if row["n"]==R:
            old=control[row["arm"],row["k"]]
            assert all(row[m]==int(old[m]) for m in OUTCOMES)
    table("exact.csv",allrows)
    table("each.csv",by)
    table("original.csv",[r for r in by if r["arm"]=="bound"])
    table("tests.csv",tests)
    table("primary.csv",[r for r in tests if r["arm"]=="bound" and r["k"]==3])
    dump_metrics([metric("DINO29e3","six-dev",str(r["n"])+"."+str(r["k"]),
             "expected_micro",r["micro"],"count","exact.csv") for r in allrows if r["arm"]=="bound"])
    save("summary.json",dict(prior=prior,pool=pool,cases=CASES,methods=len(allrows)//len(CASES),
        exposure="Exploratory only. Fixed T16, independent subsets of R per product; strict ties.",
        rank="lt/le refer to P(random R statistic < or <= observed T). Exact subset law.",
        unit="micro and tp are counts. _rate pooled, _macro equal product rates.",
        test="One-sided upper tail of count above kth R maximum. Holm separately over six and over 108. Post hoc.",
        checks="All small subset and permutation enumerations passed; all full R outputs recovered."))


if __name__=="__main__":
    main()
