"""DINO67d. Identify timing effects in the 4×4 query/context crossing."""
import numpy as np
from common import parent_file,expired,save
from contrast.score import P
from reexpand.cross_times import BOTH,REPEAT,Time,configs
from reexpand.dense import head,centers
from reexpand.panel import Panel,EVENTS,BOOT,merge
from reviewpath.cpu import Review
from scorecard import parents,read,table


def tests():
    for fix in BOTH:
        yield "q_time",Time("HL",fix).name,Time("LH",fix).name
        yield "k_time",Time(fix,"HL").name,Time(fix,"LH").name
        yield "q_width",Time("HH",fix).name,Time("LL",fix).name
        yield "k_width",Time(fix,"HH").name,Time(fix,"LL").name
    for a,b in (("HL","LH"),("HH","LL"),("HL","HH"),("HL","LL"),("LH","LL")):
        yield "both",Time(a,a).name,Time(b,b).name
    for q in ("LL","HH"):
        yield "copy_time",Time(q,"RL").name,Time(q,"LR").name
        for a,b in zip(("HL","LH","HH"),REPEAT,strict=True):
            yield "content",Time(q,a).name,Time(q,b).name
            yield "copy",Time(q,b).name,Time(q,"LL").name
    for a,b in (("HH","HL"),("LL","HL"),("HL","HH"),("HL","LL"),("HH","LL"),("LL","HH")):
        yield "vs_carry",Time(a,b).name,Time("HL","HL").name


def aggregate(cohort,plans,rows):
    weights=np.concatenate([v[3] for v in cohort],axis=1)
    events=np.concatenate([v[2] for v in cohort])
    product=np.stack([v[2].sum(0) for v in cohort])
    def at(name,a,b):
        return plans.index((name,Time(*a).name,Time(*b).name))
    def basis(i):
        return np.eye(len(plans))[i]
    def use(name,a,b):
        return basis(at(name,a,b))
    qh=use("q_time",("HL","HL"),("LH","HL"))
    ql=use("q_time",("HL","LH"),("LH","LH"))
    kh=use("k_time",("HL","HL"),("HL","LH"))
    kl=use("k_time",("LH","HL"),("LH","LH"))
    main=use("both",("HL","HL"),("LH","LH"))
    np.testing.assert_allclose(np.einsum("pa,nab->npb",np.stack([main-qh-kl,main-ql-kh]),events),0,atol=1.e-12)
    pairs=dict(diagonal=main,q_route=(qh+ql)/2,k_route=(kh+kl)/2,interaction=qh-ql)
    for k in ("q_time","k_time","q_width","k_width"):
        pairs[k+"_four"]=np.mean([basis(i) for i,t in enumerate(plans) if t[0]==k],axis=0)
    for q in ("LL","HH"):
        raw=use("k_time",(q,"HL"),(q,"LH"))
        repeats=use("copy_time",(q,"RL"),(q,"LR"))
        pairs["copy_at_"+q]=repeats
        pairs["content_time_at_"+q]=raw-repeats
    out=[]
    for name,weight in pairs.items():
        change=np.einsum("a,nab->nb",weight,events)
        per=np.einsum("a,pab->pb",weight,product)
        lo,hi=np.quantile(weights@change,[.025,.975],axis=0)
        for j,k in enumerate(EVENTS):
            x=per[:,j]
            assert np.isclose(x.sum(),change[:,j].sum())
            expected=sum(w*r[k] for w,r in zip(weight,rows,strict=True))
            assert np.isclose(x.sum(),expected)
            out.append(dict(effect=name,outcome=k,delta=x.sum(),lo=lo[j],hi=hi[j],positive=(x>1.e-9).sum(),
                         worst_loo=x.sum()-x.max(),best_loo=x.sum()-x.min()))
    table("effects.csv",out)


def collect(panel,job,old,reference,plans):
    p=panel.p
    info=read(job)
    assert not info["probe"] and info["old"]==old
    fold=info["fold"]
    panel.start(fold)
    meta=read(job,p+".json")
    assert meta==read(old,p+".json") and meta["ids"]==panel.ids
    assert meta["observed"]==panel.ids+meta["rest"]
    model=head(info["fit"],p)
    with np.load(parent_file(job,p+".npz")) as f,np.load(parent_file(old,p+".npz")) as before:
        control=f[Time("HL","HL").name+".support"]
        for cfg in configs():
            expired()
            arm=cfg.name
            fields=f if cfg.old is None else before
            stem=arm if cfg.old is None else cfg.old
            s,ix,pt,h,near,rank=[fields[stem+"."+a] for a in ("s","ix","point","third","near","support")]
            np.testing.assert_array_equal(rank,control)
            np.testing.assert_array_equal(s,near[:,:,4].astype(float).mean(1))
            np.testing.assert_array_equal(pt,centers((near.astype(float)-s[:16].mean())/s[:16].std(),ix,h,56,model))
            q=panel.add(arm,s,ix,pt,keep=cfg.old is None)
            if cfg.old is not None:
                for k,v in (("s",s),("q",q)):
                    np.testing.assert_array_equal(v,reference[f"f{fold}.{stem}.{k}"])
    panel.compare(plans)


def main():
    jobs,olds,prior=parents()[:8],parents()[8:16],parents()[16]
    assert read(prior)["jobs"]==olds
    assert [read(j)["fold"] for j in jobs]==[read(j)["fold"] for j in olds]==list(range(8))
    plans=list(tests())
    rng=np.random.default_rng(6704)
    engine=Review()
    batches=[]
    for p in P:
        panel=Panel(p,engine)
        with np.load(parent_file(prior,p+".npz")) as ref:
            for j,k in zip(jobs,olds,strict=True):
                collect(panel,j,k,ref,plans)
        batches.append(panel.finish(rng))
    macro,rows=merge(batches,plans,"DINO67d")
    aggregate(batches,plans,rows)
    cost=[]
    for cfg in configs():
        r=dict(arm=cfg.name,query=cfg.depth_cost,context=cfg.keys,projection=cfg.projection,attention=cfg.attention_cost)
        r["mac"]=r["projection"]*384**2+2*r["attention"]*384
        cost.append(r)
    table("compute.csv",cost)
    save("summary.json",dict(jobs=jobs,olds=olds,prior=prior,seed=6704,draws=BOOT,engine=engine.meta,
        arms=len(macro),tests=len(rows),design="LL HH HL LH ordered B4:7, B8:11. R for repeated mean controls. Two-path average decomposes joint shift.",
        caution="Different products and fixed banks. Average across Q/K paths is an operational contrast, not a unique structural attribution."))


if __name__=="__main__":
    main()
