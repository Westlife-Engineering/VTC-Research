"""U21. A bounded correction yields an exact shortcut for a *binary* decision.

Given a score z in [x-r, x+r] and strict alarm z>t, x+r<=t certifies low,
x-r>t certifies high. The remaining cases request the late observation.
The reference score itself changes relative to unbounded fusion.
"""
from math import comb
import numpy as np
from common import expired,save
from contrast.score import P
from decision.decompose import data,difference
from scale.score import alerts
from scorecard import parents,read,table,dump_metrics,metric,roc_weights

ARMS=("first","full","clip25","clip50","clip75","clip100","soft50","soft100")


def radius(arm):
    return 0. if arm=="first" else np.inf if arm=="full" else float(arm[4:])*.01


def bounds(x,r):
    assert r>=0 and np.isfinite(x).all()
    return x-r,x+r


def need(x,t,r):
    lo,hi=bounds(x,r)
    return (hi>t)&(lo<=t)


def combine(x,late,arm):
    f=(x+late)*.5
    r=radius(arm)
    lo,hi=bounds(x,r)
    if arm.startswith("soft"):
        f=x+r*np.tanh((f-x)/r)
    return np.clip(f,lo,hi)


def binary(x,t,arm,observe):
    """observe(indices) may access only those records for which the bound is inconclusive."""
    r=radius(arm)
    call=need(x,t,r)
    decision=x-r>t
    ix=np.flatnonzero(call)
    if len(ix):
        decision[ix]=combine(x[ix],observe(ix),arm)>t
    return decision,call


def expected_calls(x,r,z,neg,ix,leave=False,m=14):
    """Integrate the new gate over the maximum of a shared uniform subset."""
    lo,hi=bounds(x[ix],r)
    def weigh(y):
        b=y[:,None]>z[neg]
        if leave:
            assert np.array_equal(ix,neg)
            b=b[~np.eye(len(ix),dtype=bool)].reshape(len(ix),-1)
        return alerts(b,m)
    return weigh(hi)-weigh(lo)


def quality(x,y,z,r,g,parts,n):
    pos,neg,tiny=(parts[k] for k in ("allpos","neg","tiny"))
    raw=(x+y)*.5
    a=z[tiny,None]>z[neg]
    b=raw[tiny,None]>raw[neg]
    w,v,both=[alerts(t,14) for t in (a,b,a&b)]
    counts={}
    for name,ix in parts.items():
        prob=expected_calls(x,r,z,neg,ix,name=="neg")
        assert ((prob>=0)&(prob<=1)).all()
        counts["exp14_"+name]=prob.sum()
        counts["switch14_"+name]=np.sum(2*prob*(1-prob))
    win=z[g["ix"]]-z[n:]
    return dict(roc05=roc_weights(z,neg)[tiny].mean(),m14=w.mean(),m14_gain=(w-both).sum(),
                m14_loss=(v-both).sum(),m14_vs_full=(w-v).mean(),win=int((win>0).sum()),
                tie=int((win==0).sum()),**counts)


def main():
    source,check=parents()[:2]
    assert read(check)["source"]==source
    results=[];export={};pairs=[]
    for p,key,x,y,old,parts,g,n in data(source):
        raw=.5*(x+y)
        ref=raw>max(raw[:16])
        branch={}
        for arm in ARMS:
            z=combine(x,y,arm)
            t=max(z[:16])
            r=radius(arm)
            expected=z>t
            dec,call=binary(x,t,arm,lambda ix:y[ix])
            assert np.array_equal(dec,expected)
            if arm in ("first","full"):
                assert np.array_equal(z,x if arm=="first" else raw)
            lo,hi=bounds(x,r)
            assert ((lo<=z)&(z<=hi)).all()
            # Full score is used only for scoring the proposed detector. Prove
            # binary parity also at every tied score and every control cut.
            all_t=np.unique(np.r_[t,z,lo[np.isfinite(lo)],hi[np.isfinite(hi)]])
            tests=all_t[:,None]
            decisions=np.where(need(x,tests,r),z>tests,lo>tests)
            assert (decisions==(z>tests)).all()
            if arm.startswith("clip"):
                assert (np.where(need(x,tests,r),raw>tests,lo>tests)==decisions).all()
            counts={}
            for name,ix in parts.items():
                counts[name]=int(dec[ix].sum())
                counts["call_"+name]=int(call[ix].sum())
            d=dict(product=p,plan=key,arm=arm,cut=t,raw_cut=max(raw[:16]),
                   n_checks=int(decisions.size),calls=int(call[16:n].sum()),
                   changed_score=int(np.count_nonzero(z[16:n]!=raw[16:n])),
                   changed_decision=int(np.count_nonzero(dec[16:n]!=ref[16:n])),
                   **counts,**quality(x,y,z,r,g,parts,n),**difference(ref,dec,parts))
            results.append(d)
            branch[arm]=dict(scores=z.tolist(),cut=float(t),request=np.flatnonzero(call).tolist(),
                             alarm=np.flatnonzero(dec).tolist())
        export.setdefault(p,{})[key]=branch
    total=[];metrics=[]
    for p,vals in export.items():
        save(p+".json",dict(ids=read(source,p+".json")["ids"],decisions=vals))
    for key in dict.fromkeys(r["plan"] for r in results):
        for arm in ARMS:
            group=[r for r in results if r["arm"]==arm and r["plan"]==key]
            assert len(group)==6 and {r["product"] for r in group}==set(P)
            row=dict(plan=key,arm=arm)
            for k in group[0]:
                if k in ("product","plan","arm","cut","raw_cut"):
                    continue
                v=np.asarray([r[k] for r in group])
                if k in ("m14","roc05","m14_vs_full"):
                    row[k]=v.mean()
                    if k=="m14_vs_full":
                        loo=(v.sum()-v)/5
                        row.update(min_loo=loo.min(),max_loo=loo.max())
                else:
                    row[k]=v.sum()
            row["exp14_calls"]=row["exp14_allpos"]+row["exp14_neg"]
            row["switch14_calls"]=row["switch14_allpos"]+row["switch14_neg"]
            total.append(row)
            if key in ("7B.392.b16+7B.392.b23","3B.392.b20+3B.672.b23"):
                print(key,arm,*(round(row[k],4) for k in ("calls","tiny","neg","changed_decision","roc05","m14","m14_vs_full","exp14_calls")))
                for k in ("calls","m14","roc05"):
                    metrics.append(metric("U21","six-dev",key+"/"+arm,k,row[k],"items" if k=="calls" else "fraction","macro.csv"))
    table("macro.csv",total)
    table("product.csv",results)
    dump_metrics(metrics)
    save("summary.json",dict(source=source,products=P,arms=ARMS,n=506,n_aux=172,
        binary_checks=sum(r["n_checks"] for r in results),plans=len(export[P[0]]),
        timing="No timings. Counts of late observations for binary decisions only, not producing the score.",
        calibration="max over 16 fitted development normals, or integrate a shared random 14 dev controls per product.",
        leave_out="For dev normals exclude the query itself. Two independent draws for switch14.",
        bounds="r in normalized score units. clip uses x +/- r. soft uses r*tanh((f-x)/r).",
        caveat="Exact equivalence to the always-computed bounded score at the same threshold only."))


if __name__=="__main__":
    main()
