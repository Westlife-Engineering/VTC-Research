"""DINO52b. Compare temporal schedules with equal position budgets and exact paired thresholds."""
from collections import defaultdict
import numpy as np
from common import OUT,expired,parent_file,save
from contrast.score import P
from mapfusion.subpixel import SUB
from reexpand.allocation import labels
from reexpand.dense import centers,head
from reexpand.robust import quality_at,fixed_metrics,reduce,block,chances
from reexpand.sensitivity import joint_delta
from reexpand.timing_split import Shift,schedule
from reservoir.guard import targets
from reviewpath.cpu import Review
from scorecard import parents,read,table,metric,dump_metrics

REPS=("mean","phase")


def comparisons():
    for rep in REPS:
        for n in (196,392):
            base=Shift(rep,n,n,"single")
            middle=Shift(rep,n,n)
            for a in schedule(rep):
                if a==base or a.positions!=base.positions:
                    continue
                yield "single",a,base
                if a!=middle:
                    yield "middle",a,middle
                if a.first>a.last:
                    b=Shift(rep,a.last,a.first)
                    assert b.positions==a.positions and b.pairs==a.pairs
                    yield "early-late",a,b
    for a,b in zip(schedule("mean"),schedule("phase"),strict=True):
        yield "mean-phase",a,b


def extract(jobs,old,p,engine):
    info=read(jobs[0])
    fold=info["fold"]
    rows,h,g,meta=block(info["source"],p)
    assert read(old)["job"]==info["source"]
    stop=len(rows)
    truth=targets(rows[16:])
    pos,tiny=labels(rows[16:])
    model=head(info["fit"],p)
    raw={};scores={};cache={};saved={}
    with np.load(parent_file(old,p+".npz")) as f:
        for rep,job in zip(REPS,jobs,strict=True):
            cfg=read(job)
            assert not cfg["probe"] and cfg["rep"]==rep and cfg["source"]==info["source"]
            assert list(sorted(cfg["arms"]))==sorted(x.arm for x in schedule(rep))
            for field,v in meta.items():
                assert read(job,p+".json")[field]==v
            assert read(job,p+".json")["observed"]==meta["ids"]+meta["rest"]
            with np.load(parent_file(job,p+".npz")) as z:
                np.testing.assert_array_equal(z["aligned"],f["aligned"])
                for plan in schedule(rep):
                    expired()
                    s,ix,pt,t,near=[z[plan.arm+"."+k] for k in ("s","ix","point","third","near")]
                    np.testing.assert_array_equal(s,near[:,:,4].astype(float).mean(1))
                    np.testing.assert_array_equal(pt,centers((near.astype(float)-s[:16].mean())/s[:16].std(),ix,t,56,model))
                    q,circle=quality_at(truth,pt[16:stop],56*SUB,tiny,engine,cache)
                    if plan.mode=="single":
                        for k,val in (("s",s),("q",q),("circle",circle)):
                            np.testing.assert_array_equal(f[plan.base.name+"."+k],val)
                    for k,v in (("s",s),("q",q),("circle",circle)):
                        saved[plan.arm+"."+k]=v
                    row=fixed_metrics(rows,h,g,q,s)
                    row.update(R30_circle_half=circle[:,1,1]@chances(s[16:stop],s[-56:],30,2),
                               marked=(q[:,1,0]>0).sum())
                    scores[plan]=dict(arm=plan.arm,product=p,fold=fold,positions=plan.positions,pairs=plan.pairs,**row)
                    raw[plan]=s,ix[16:stop],pt[16:stop],q[:,1]
    contrasts=[]
    for kind,a,b in comparisons():
        x,i,c,u=raw[a]
        y,j,d,v=raw[b]
        q=joint_delta(pos,tiny,(x[16:stop],x[-56:],u),(y[16:stop],y[-56:],v))
        change=lambda k:scores[a][k]-scores[b][k]
        np.testing.assert_allclose([q["half"],q["micro"],q["fp"]],
            [change("R30_"+k) for k in ("half2048","micro","fp")],rtol=0,atol=1.e-10)
        q.update({k:change(k) for k in ("m14","m14_half","win","pure","R30_circle_half","R30c_half2048",
                  "T_half2048","T_micro","T_fp","R30_all_half2048","R30_half512")})
        q.update(changed_score=(x[16:stop]!=y[16:stop]).sum(),changed_peaks=(i!=j).any(1).sum(),
            changed_centers=(c!=d).any(1).sum(),max_score=np.max(np.abs(x[16:stop]-y[16:stop])),
            sole=q["half_only_plus"]-q["half_only_minus"])
        contrasts.append(dict(contrast=kind,arm=a.arm,ref=b.arm,product=p,fold=fold,**q))
    np.savez_compressed(OUT/(p+".npz"),**saved)
    save(p+".json",meta)
    print(p,fold,len(scores),len(contrasts),flush=True)
    return list(scores.values()),contrasts


def pooled(by):
    d=defaultdict(list)
    for v in by:
        d[v["arm"],v["ref"],v["contrast"],v["fold"]].append(v)
    out=[]
    for (a,b,kind,fold),data in d.items():
        assert [v["product"] for v in data]==list(P)
        row=dict(contrast=kind,arm=a,ref=b,fold=fold)
        for k in data[0]:
            if k in (*row,"product"):
                continue
            field=np.array([v[k] for v in data])
            op=np.max if k=="max_score" else np.mean if k in ("half_ratio","m14","m14_half") else np.sum
            row[k]=op(field)
            if k=="half":
                row["positive_products"]=(field>1.e-9).sum()
                row["drop_best"]=field.sum()-field.max()
        out.append(row)
    return out


def main():
    a,b,old=parents()[:3]
    engine=Review()
    by=[];pairs=[]
    for p in P:
        x,y=extract((a,b),old,p,engine)
        by.extend(x);pairs.extend(y)
    macro=reduce(by)
    table("macro.csv",macro)
    table("by.csv",by)
    table("paired.csv",pooled(pairs))
    table("products.csv",pairs)
    save("summary.json",dict(source=[a,b],old=old,fold=read(a)["fold"],arms=len(macro),
        contrasts=len(list(comparisons())),engine=engine.meta,design="B11, exact R30 shared donors, T16 standardization."))
    dump_metrics([metric("DINO52b","six-dev",v["arm"],"m14_half",v["m14_half"],"ratio","macro.csv") for v in macro])


if __name__=="__main__":
    main()
