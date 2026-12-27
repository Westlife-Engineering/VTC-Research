"""DINO57b. Check contraction state and compare the new layouts with old ranked controls."""
import numpy as np
from common import OUT,expired,parent_file,save
from contrast.score import P
from mapfusion.subpixel import SUB
from reexpand.allocation import labels
from reexpand.dense import centers,head
from reexpand.robust import quality_at,fixed_metrics,reduce,block,chances
from reexpand.sensitivity import joint_delta
from reexpand.split_score import pooled
from reexpand.streamline import designs,switch
from reexpand.timing_split import Shift,expected
from reservoir.guard import targets
from reviewpath.cpu import Review
from scorecard import parents,read,table,metric,dump_metrics

OLD=(Shift("mean",196,196,"single"),Shift("mean",392,392,"single"),Shift("mean",294,98))
KEYS=("s","ix","point","third","near","support")


def comparisons():
    core=designs()["base"]
    for plan in core:
        for base in OLD:
            yield "vs_control",plan.name,base.arm
    for i,j in ((2,3),(4,2),(5,2),(5,6),(4,0),(7,0),(6,7),(5,7)):
        yield "matched",core[i].name,core[j].name


def collect(jobs,old,p,engine):
    fold=read(old)["fold"]
    base=read(old)["source"][0]
    src=read(base)["source"]
    rows,h,g,meta=block(src,p)
    model=head(read(src)["fit"],p)
    sel=slice(16,len(rows))
    pos,tiny=labels(rows[sel])
    truth=targets(rows[sel])
    cache={};raw={};saved={};scores={};checks=[]
    order=None
    def take(name,data,positions,pairs):
        s,ix,pt,t,near,a=data
        np.testing.assert_array_equal(s,near[:,:,4].astype(float).mean(1))
        np.testing.assert_array_equal(pt,centers((near.astype(float)-s[:16].mean())/s[:16].std(),ix,t,56,model))
        q,circle=quality_at(truth,pt[sel],56*SUB,tiny,engine,cache)
        m=fixed_metrics(rows,h,g,q,s)
        m.update(R30_circle_half=circle[:,1,1]@chances(s[sel],s[-56:],30,2))
        raw[name]=(s,ix[sel],pt[sel],q[:,1])
        scores[name]=dict(arm=name,product=p,fold=fold,positions=positions,pairs=pairs,**m)
        saved[name+".s"]=s
        saved[name+".q"]=q
        return q,circle
    for job in jobs:
        m=read(job)
        assert m["source"]==src and m["fold"]==fold and not m["probe"]
        plans=designs()[m["plan"]]
        assert m["arms"]=={c.name:dict(ks=list(c.ks),reset=c.reset) for c in plans}
        assert read(job,p+".json")==dict(meta,observed=meta["ids"]+meta["rest"])
        with np.load(parent_file(job,p+".npz")) as f:
            for c in plans:
                expired()
                data=[f[c.name+"."+k] for k in KEYS]
                rank=data[-1]
                if order is None:
                    order=rank
                np.testing.assert_array_equal(rank,order)
                np.testing.assert_array_equal(np.sort(rank),np.tile(np.arange(784),(8,1)))
                take(c.name,data,c.depth_cost,c.attention_cost)
    assert read(old,p+".json")==meta
    with np.load(parent_file(old,p+".npz")) as f,np.load(parent_file(base,p+".npz")) as srcdata:
        for c in OLD:
            data=[srcdata[c.arm+"."+k] for k in KEYS]
            support=np.stack([np.concatenate([expected(r,k) for k in
                  ([c.first] if c.mode=="single" else [c.first,c.last])]) for r in order])
            np.testing.assert_array_equal(support,data[-1])
            q,circ=take(c.arm,data,c.positions,c.pairs)
            for k,v in (("s",data[0]),("q",q),("circle",circ)):
                np.testing.assert_array_equal(f[c.arm+"."+k],v)
    pairs=[]
    for kind,a,b in comparisons():
        x,i,c,u=raw[a]
        y,j,d,v=raw[b]
        diff=joint_delta(pos,tiny,(x[sel],x[-56:],u),(y[sel],y[-56:],v))
        for key in ("pure","m14","m14_half","win","T_micro","T_half2048","T_fp","R30c_half2048",
                    "R30_all_half2048","R30_circle_half","R30_half512"):
            diff[key]=scores[a][key]-scores[b][key]
        diff.update(changed_peaks=(i!=j).any(1).sum(),changed_centers=(c!=d).any(1).sum(),
                    changed_score=(x[sel]!=y[sel]).sum(),max_score=np.max(np.abs(x[sel]-y[sel])))
        for key,ref in (("micro","R30_micro"),("fp","R30_fp"),("half","R30_half2048")):
            assert np.isclose(diff[key],scores[a][ref]-scores[b][ref])
        pairs.append(dict(contrast=kind,arm=a,ref=b,product=p,fold=fold,**diff))
    save(p+".json",meta)
    np.savez_compressed(OUT/(p+".npz"),**saved)
    print(p,fold,len(raw),flush=True)
    return list(scores.values()),pairs


def main():
    base,control=parents()[:2]
    fold=read(base)["fold"]
    assert read(control)["fold"]==fold and read(base)["plan"]=="base"
    jobs=[base]+(parents()[2:4] if fold==0 else parents()[2:3])
    assert [read(j)["plan"] for j in jobs]==list(designs())[:3 if fold==0 else 2]
    engine=Review()
    by=[];paired=[]
    for p in P:
        a,b=collect(jobs,control,p,engine)
        by.extend(a)
        paired.extend(b)
    macro=reduce(by)
    table("by.csv",by)
    table("macro.csv",macro)
    table("paired.csv",pooled(paired))
    table("products.csv",paired)
    save("summary.json",dict(fold=fold,jobs=jobs,old=control,arms=len(macro),engine=engine.meta,
        design="Cell order by B3 score. Frozen V+H, R30 paired draws and fixed T16. Dose schedules only in original fold."))
    dump_metrics([metric("DINO57b","six-dev",v["arm"],"R30_half",v["R30_half2048"],"items","macro.csv") for v in macro])


if __name__=="__main__":
    main()
