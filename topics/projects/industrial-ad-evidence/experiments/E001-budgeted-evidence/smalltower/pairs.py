"""DINO4. How much is gained by a second observation and its assignment?

The short-circuit decision is exact for the corresponding bounded, min,
or max score. It can be recalibrated using complete reference scores.
The first read and the optional second read always encode the same RGB
independently. All baselines and normalizations are product-specific.
"""
from itertools import product
from math import comb
import numpy as np
from common import expired,save,auc
from contrast.score import P
from decision.counterfactual import distribution,exact
from evidence.policy import standard
from evidence.verify import groups
from scale.score import alerts
from scorecard import read,parents,roc_weights,metric,dump_metrics,table

SIZES=(280,336,392,504,588,672,784,896)
CHOICES={
    "D280":("D336","D588","D784","D896"),
    "D336":("D392","D504","D588","D672","D784","D896","Q14","Q16","Q20","Qtri"),
    "D392":("D784",),"D588":("D896",),"D672":("D896",),
    "D784":("D336","D896"),"Q14":("D896",)}
PAIRS=tuple((k,j) for k,values in CHOICES.items() for j in values)
RULES=("mean","r05","r10","r15","min","max")
RADII={"r05":.5,"r10":1.,"r15":1.5}


def formula(x,y,op):
    if op=="min":
        return np.minimum(x,y)
    if op=="max":
        return np.maximum(x,y)
    mean=(x+y)/2
    if op=="mean":
        return mean
    r=RADII[op]
    return np.clip(mean,x-r,x+r)


def gate(x,t,op):
    """Determine whether a second observation is needed. Equality is negative."""
    if op=="mean":
        return np.ones(np.broadcast_shapes(np.shape(x),np.shape(t)),dtype=bool)
    if op=="min":
        return x>t
    if op=="max":
        return x<=t
    r=RADII[op]
    return (x-r<=t)&(x+r>t)


def online(x,y,t,op):
    """Request y only by the first score, with no access to hidden values."""
    x,y,t=np.broadcast_arrays(x,y,t)
    call=gate(x,t,op)
    alert=x>t
    alert[call]=formula(x[call],y[call],op)>t[call]
    return alert,call


def inputs(p,curves,u):
    rows,h,g,_=groups(p)
    cfg=read(curves,p+".json")
    plan=read(u,p+".json")
    assert cfg["ids"]==plan["ids"]==[r["id"] for r in rows+h]
    raw={f"D{s}":np.array(cfg["scores"][f"{s}.half.b12.global.cell2"]) for s in SIZES}
    z={k:standard(y) for k,y in raw.items()}
    for depth in (14,16,20,"tri"):
        key="tri12" if depth=="tri" else "only"+str(depth)
        z["Q"+str(depth)]=np.asarray(plan["plans"]["full"][key]["scores"])
    return rows,h,g,z


def summarize(s,g,rows):
    pos,neg=g["pos"],g["neg"]
    tiny=pos[g["tiny"][pos]]
    n=len(rows)
    t=max(s[:16])
    a=s>t
    beats=s[tiny,None]>s[neg]
    m=alerts(beats,14)
    w=roc_weights(s,neg)
    match=s[g["ix"]]-s[n:]
    row=dict(cut=t,n=n-16,tp=a[pos].sum(),fp=a[neg].sum(),micro=a[tiny].sum(),win=(match>0).sum(),tie=(match==0).sum(),
         m14=m.mean(),roc05=w[tiny].mean(),roc05_all=w[pos].mean(),auc_all=auc(s[16:n],[r["label"] for r in rows[16:]]))
    return row,a,beats,m


def cutoff_law(scores):
    """Distribution of a maximum of 14 normals sampled without replacement."""
    n=len(scores)
    vals=np.sort(scores)
    assert n>=14
    pmf=np.array([comb(j,13)/comb(n,14) for j in range(13,n)])
    assert np.isclose(pmf.sum(),1.)
    return vals[13:],pmf


def effects(s,x,y,rule,g,rows,summary,first,last):
    pos,neg=g["pos"],g["neg"]
    dev=np.arange(16,len(rows))
    tiny=pos[g["tiny"][pos]]
    t=max(s[:16])
    d,ans,beats,m=summary
    alert,call=online(x,y,t,rule)
    assert np.array_equal(ans,alert)
    grid=np.unique(np.concatenate([s,x]+([x-RADII[rule],x+RADII[rule]] if rule in RADII else [])))
    expected=online(x,y,grid[:,None],rule)[0]
    assert (expected==(s[None,:]>grid[:,None])).all()
    mat=np.stack([x,s],axis=-1)
    hist=lambda ix:np.bincount(call[ix].astype(int),minlength=2)
    fixed=exact(mat,hist(dev),np.array([t]),np.array([1]))
    cuts,counts=distribution(mat[:16],hist(slice(16)))
    reassigned=exact(mat,hist(dev),cuts,counts)
    row=dict(calls=call[dev].sum(),normal_calls=call[neg].sum(),tiny_calls=call[tiny].sum(),
             fit_calls=call[:16].sum(),checks=expected.size)
    for k,idx in (("micro",tiny),("fp",neg),("tp",pos)):
        row[k+"_assigned"]=fixed[idx].sum()
        row[k+"_refit"]=reassigned[idx].sum()
        row[k+"_shift"]=int(((x>t)[idx]!=first[1][idx]).sum())
    values,pmf=cutoff_law(s[neg])
    main,use=online(x,y,values[:,None],rule)
    assert np.max(np.abs(pmf@main[:,tiny]-m))<1.e-10
    # Random schedules keep the same total number of calls on evaluation
    # items at each threshold. Normals used for thresholding are excluded
    # in the separate cost calculation below.
    left=np.where(main[:,tiny],1.,0.)
    head=(x[tiny]>values[:,None])
    p_call=use[:,dev].mean(1)[:,None]
    row.update(assigned14=(pmf@((1-p_call)*head+p_call*left)).mean(),
               call14_tiny=(pmf@use[:,tiny]).sum(),call14_pos=(pmf@use[:,pos]).sum())
    normal=0.
    for i in neg:
        v,w=cutoff_law(s[neg[neg!=i]])
        normal+=float(w@gate(x[i],v,rule))
    row["call14_neg"]=normal
    for tag,base in (("first",first),("last",last)):
        common=alerts(beats&base[2],14)
        row.update({tag+"_m14":(m-base[3]).mean(),tag+"_up":(m-common).sum(),tag+"_down":(base[3]-common).sum(),
                    tag+"_rescue":(ans[tiny]&~base[1][tiny]).sum(),tag+"_loss":(~ans[tiny]&base[1][tiny]).sum(),
                    tag+"_add":(ans[neg]&~base[1][neg]).sum(),tag+"_clear":(~ans[neg]&base[1][neg]).sum()})
    return row,call


def aggregate(by,keys):
    out=[]
    for arm in dict.fromkeys(v["arm"] for v in by):
        parts=[r for r in by if r["arm"]==arm]
        assert [r["product"] for r in parts]==list(P)
        d={k:parts[0][k] for k in keys}
        for k in parts[0]:
            if k in (*keys,"product","cut"):
                continue
            v=np.asarray([r[k] for r in parts])
            d[k]=v.mean() if k in ("m14","roc05","roc05_all","auc_all","assigned14","first_m14","last_m14") else v.sum()
            if k in ("m14","first_m14","last_m14"):
                loo=(v.sum()-v)/5
                d[k+"_min"]=loo.min()
                d[k+"_max"]=loo.max()
        out.append(d)
    return out


def main():
    curves,u=parents()[:2]
    by=[];single=[]
    for p in P:
        expired()
        rows,h,g,z=inputs(p,curves,u)
        ctrl={k:summarize(x,g,rows) for k,x in z.items()}
        for k,q in ctrl.items():
            single.append(dict(product=p,arm=k,**q[0]))
        actions={}
        for (a,b),rule in product(PAIRS,RULES):
            x,y=z[a],z[b]
            k=f"{a}.{b}.{rule}"
            s=formula(x,y,rule)
            r=summarize(s,g,rows)
            v,calls=effects(s,x,y,rule,g,rows,r,ctrl[a],ctrl[b])
            by.append(dict(product=p,arm=k,first=a,last=b,rule=rule,**r[0],**v))
            actions[k]=dict(score=s.tolist(),cut=float(r[0]["cut"]),call=np.flatnonzero(calls).tolist())
        save(p+".json",dict(ids=[r["id"] for r in rows+h],z={k:v.tolist() for k,v in z.items()},plans=actions))
    agg=aggregate(by,"arm first last rule".split())
    for name,r in (("product",by),("macro",agg),("single",aggregate(single,["arm"])),("individual",single)):
        table(name+".csv",r)
    dump_metrics([metric("DINO4","six-dev",r["arm"],"m14",r["m14"],"fraction","macro.csv") for r in agg])
    save("summary.json",dict(curves=curves,u=u,pairs=PAIRS,rules=RULES,n=506,products=P,
        calibration="Per-product trainfit normalization and max of 16. Qtri uses the exact complete clipped score in U30.",
        allocation="Within-product uniform assignment, fixed development call count. Refit independently permutes training call counts.",
        assigned14="Expected micro exceedance of sampled max under uniform calls on all dev at that cut. Retrospective diagnostic.",
        cost14="Expected calls at m14 cut, leave queried normal out. Only calls, no claim on elapsed time."))


if __name__=="__main__":
    main()
