"""DINO40b2. Paired support expansion and exact early negatives under a map upper bound."""
from concurrent.futures import ProcessPoolExecutor
import csv
import numpy as np
from common import OUT,expired,parent_file,save
from contrast.score import P
from decision.counterfactual import distribution,exact
from ensemblebank.field import aggregate
from ensemblebank.visible import summary
from evidence.policy import standard
from peakspace.peaks import select
from reservoir.screen import panel
from scorecard import parents,read,table
from smalltower.pairs import summarize,formula,gate,online,cutoff_law

def bounds(u):
    # Every possible far pair either contains the upper-field argmax or excludes it.
    a=np.partition(u,-3,axis=1)[:,-3:].astype(float)
    top=a[:,1:].mean(1)
    far=np.maximum(select(u,56,"far32").score,a[:,:2].mean(1))
    assert np.all(far<=top)
    return top,far

def support(ix,x,y,g,rows,tiny):
    z=formula(x,y,"r15")
    r,flags,_,m=summarize(z,g,rows)
    pred,call=online(x,y,r["cut"],"r15")
    np.testing.assert_array_equal(flags,pred)
    d=np.arange(16,len(rows))
    mat=np.stack((x,z),axis=1)
    hist=lambda a:np.bincount(call[a].astype(int),minlength=2)
    v=hist(d)
    const=exact(mat,v,np.array([r["cut"]]),np.ones(1,dtype=int))
    thresholds,mass=distribution(mat[:16],hist(slice(0,16)))
    rand=exact(mat,v,thresholds,mass)
    x0=summarize(x,g,rows)
    y0=summarize(y,g,rows)
    neg=g["neg"]
    # Matched, retrospective random single-route benchmarks use their own T16 cuts.
    fx=v[1]/len(d)
    fixed=(1-fx)*x0[1]+fx*y0[1]
    out=dict(calls=v[1],calls_neg=call[neg].sum(),calls_pos=call[g["pos"]].sum(),
             calls_tiny=call[tiny].sum(),fit_calls=call[:16].sum(),references=32*len(d)+32*v[1],
             m14_first=x0[0]["m14"],m14_last=y0[0]["m14"],delta_last=r["m14"]-y0[0]["m14"],
             delta_m14=r["m14"]-x0[0]["m14"],delta_roc=r["roc05"]-x0[0]["roc05"])
    for tag,q in (("first",x0[1]),("last",y0[1]),("same_cut",const),("refit",rand),("split_fixed",fixed)):
        out[tag+"_micro"]=q[tiny].sum()
        out[tag+"_fp"]=q[neg].sum()
        out[tag+"_gain"]=((1.-q[tiny])*pred[tiny]).sum()
        out[tag+"_loss"]=(q[tiny]*~pred[tiny]).sum()
    return dict(**r,**out),pred,call

def worker(pair):
    job,p=pair
    run=read(job)["parent"]
    rows,h,g,meta,cube=panel(read(run)["sources"][-1],p)
    assert meta["side"]==784
    with np.load(parent_file(job,p+".npz")) as a:
        saved=dict(a)
    assert meta["ids"]==saved["ids"].tolist()
    ids=saved["order"]
    tiny=saved["tiny"]
    neg=g["neg"]
    pos=g["pos"]
    dev=np.arange(16,len(rows))
    sizes=saved["sizes"]
    d=cube[64:][dev]
    full=saved["base.raw"]
    exactrows=[];dyn=[];geometry=[]
    actions={}
    for k,order in enumerate(ids):
        expired()
        y=saved[f"{k}.score"]
        raw=saved[f"{k}.raw"]
        arms={"min":full,"map32":raw}
        np.testing.assert_array_equal(y,standard(raw))
        x0,y0=[summarize(standard(v),g,rows) for v in (full,raw)]
        for prefix,a,m in (("min",x0[1],x0[3]),("map32",y0[1],y0[3])):
            for loc in ("min","map32"):
                c=saved["base.area" if loc=="min" else f"{k}.area"]/sizes
                ok=a[tiny]
                geometry.append(dict(product=p,draw=k,arm=prefix+"."+loc,
                    micro=ok.sum(),fp=a[neg].sum(),hit=(ok&(c>0)).sum(),half=(ok&(c>=.5)).sum(),
                    capture=(ok*c).mean(),m14_hit=(m*(c>0)).mean(),m14_half=(m*(c>=.5)).mean(),
                    m14_cover=(m*c).mean()))
        for i in (0,1):
            x=standard(saved[f"{k}.raw{i}"])
            metrics,pred,call=support(i,x,y,g,rows,tiny)
            dyn.append(dict(product=p,draw=k,arm="AB" if i==0 else "BA",**metrics))
            actions[f"{k}.{i}"]=np.stack([pred,call])
        va,vb=order[:32],order[32:]
        a0,b0=d[:,va].min(1),d[:,vb].min(1)
        fields={"min":np.minimum(a0,b0),"map32":(a0.astype(float)+b0)*.5}
        for name,value in fields.items():
            np.testing.assert_array_equal(select(value,56,"far32").score,arms[name][dev])
        left=right=None
        start=0
        calls={};scanned={}
        for end in (4,8,16):
            leftpart=d[:,va[start:end]].min(1)
            rightpart=d[:,vb[start:end]].min(1)
            left=np.minimum(left,leftpart) if start else leftpart
            right=np.minimum(right,rightpart) if start else rightpart
            for name,u in (("min",np.minimum(left,right)),("map32",(left.astype(float)+right)*.5)):
                assert np.all(fields[name]<=u)
                target=arms[name][dev]
                t=arms[name][:16].max()
                pre=target>t
                a,b=bounds(u)
                assert np.all(target<=b)
                for rule,upper in (("pair",a),("far",b)):
                    arm=f"{name}.{rule}.{end}"
                    calls_prev=calls.get((name,rule),True)
                    q=upper>t
                    assert not np.any(pre&~q)
                    if start:
                        # The relaxed far bound need not decrease when the first location changes.
                        q &= calls[name,rule]
                    assert not np.any(pre&~q)
                    calls[name,rule]=q
                    early=~q
                    scanned[name,rule]=scanned.get((name,rule),0)+np.where(calls_prev,2*(end-start),0)
                    cost=scanned[name,rule]+q*(64-2*end)
                    check=8+q.astype(int)*(64-2*end)
                    for before in (4,8):
                        if before<end:
                            check=check+2*before*actions[f"{k}.{name}.{rule}.{before}"]
                    np.testing.assert_array_equal(check,cost)
                    actions[f"{k}.{arm}"]=q
                    exactrows.append(dict(product=p,draw=k,arm=arm,n=len(dev),alerts=pre.sum(),
                           calls=q.sum(),stopped=early.sum(),normal_stop=early[neg-16].sum(),
                           anomaly_stop=early[pos-16].sum(),references=cost.sum(),floor_gap=(q&~pre).sum()))
            start=end
    with np.load(parent_file(parents()[1],p+".npz")) as prev:
        assert set(prev.files)==set(actions)|{"ids","order"}
        for key in actions:
            np.testing.assert_array_equal(prev[key],actions[key])
    np.savez_compressed(OUT/(p+".npz"),ids=meta["ids"],order=ids,**actions)
    return dyn,exactrows,geometry

def main():
    job=parents()[0]
    with ProcessPoolExecutor(max_workers=4) as pool:
        answer=list(pool.map(worker,[(job,p) for p in P]))
    for i,name in enumerate(("cascade","certificate","geometry")):
        parts=sum((x[i] for x in answer),[])
        total=aggregate(parts,("draw","arm"))
        if name=="cascade":
            for k in range(33):
                a,b=[r for r in total if r["draw"]==k]
                assert (a["arm"],b["arm"])==("AB","BA")
                for mode,func in (("both",np.mean),("gap",lambda x:x[0]-x[1])):
                    total.append(dict(draw=k,arm=mode,**{key:func([a[key],b[key]]) for key in a if key not in ("draw","arm")}))
        if name=="cascade":
            for d in total:
                np.testing.assert_allclose(d["m14"]-d["m14_first"],d["delta_m14"],atol=1.e-13)
                np.testing.assert_allclose(d["m14"]-d["m14_last"],d["delta_last"],atol=1.e-13)
        with parent_file(parents()[1],name+"-totals.csv").open() as f:
            for old,d in zip(csv.DictReader(f),total,strict=True):
                for key in d:
                    if key in ("m14_first","m14_last"):
                        assert abs(float(old[key[4:]+"_m14"])-6*d[key])<1.e-12
                    else:
                        assert str(d[key])==old[key]
        table(name+"-by.csv",parts);table(name+"-totals.csv",total);table(name+".csv",summary(total))
    save("summary.json",dict(parent=job,draws=32,model="784 half support first, r15 with full map32. Original order excluded.",
           certificate="Unconstrained top2 upper bound, then max(including-argmax far pair, second+third). Zero false negatives relative to full decision.",
           refs="Full-field reference equivalents. Sequential 8/16/32 budget simulations with bound intersection. No timing."))
if __name__=="__main__":main()
