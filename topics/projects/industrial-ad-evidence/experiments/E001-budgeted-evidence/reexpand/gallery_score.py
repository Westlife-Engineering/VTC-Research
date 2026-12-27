"""DINO74b. Attribute trajectory effects jointly and separately on both sides of the search."""
import csv
import numpy as np
from common import parent_file,expired,save
from contrast.score import P
from reexpand.dense import head,centers
from reexpand.gallery import ROUTES,arm
from reexpand.panel import Panel,merge,BOOT,EVENTS
from reviewpath.cpu import Review
from scorecard import parents,read,table

CONTRASTS=(("HL","LH"),("HH","LL"),("HL","HH"),("M392","F"),("HL","M392"),("LL","F"))


def comparisons():
    for a,b in CONTRASTS:
        yield "both",arm(a,a),arm(b,b)
        yield "q_at_first",arm(a,a),arm(b,a)
        yield "q_at_second",arm(a,b),arm(b,b)
        yield "gallery_at_first",arm(a,a),arm(a,b)
        yield "gallery_at_second",arm(b,a),arm(b,b)
    for a in ROUTES:
        for b in ROUTES:
            if a!=b:
                yield "replace_bank",arm(a,b),arm(a,a)


def anchor(base,prior):
    keys={r.name:k for k,r in ROUTES.items()}
    result={}
    for job in (base,prior):
        with parent_file(job,"by.csv").open() as f:
            for r in csv.DictReader(f):
                if r["arm"] not in keys:
                    continue
                k=(r["product"],int(r["fold"]),keys[r["arm"]])
                assert k not in result
                result[k]={name:float(r[name]) for name in ("T_fp","T_micro","T_half2048","m14","pure","R30_micro",
                       "R30_fp","R30_half2048","R30c_half2048","m14_half","roc05_half")}
    assert len(result)==6*8*6
    return result


def collect(panel,job,controls,plans):
    cfg=read(job)
    assert not cfg["probe"]
    p=panel.p
    fold=cfg["fold"]
    panel.start(fold)
    m=read(job,p+".json")
    assert m["ids"]==panel.ids and m["observed"]==m["ids"]+m["rest"]
    model=head(cfg["fit"],p)
    with np.load(parent_file(job,p+".npz")) as x:
        ptr=x["ptr"]
        ids=x["ids"]
        features=x["features"]
        assert (ptr[0],ptr[-1])==(0,len(ids)) and len(ptr)==len(m["observed"])+1
        assert features.shape==(len(ids),384) and len(ids)==len(np.unique(np.repeat(np.arange(len(ptr)-1),np.diff(ptr))*3136+ids))
        all_ids=ids+np.repeat(np.arange(len(ptr)-1),np.diff(ptr))*3136
        assert np.all(np.diff(all_ids)>0) and ids.max()<3136
        for q in ROUTES:
            expired()
            for b in ROUTES:
                tag=arm(q,b)
                s,ix,pt,near=[x[tag+"."+f] for f in ("s","ix","point","near")]
                loc=np.searchsorted(all_ids,np.arange(len(ix))[:,None]*3136+ix)
                np.testing.assert_array_equal(ids[loc],ix)
                np.testing.assert_array_equal(s,near[:,:,4].astype(float).mean(1))
                np.testing.assert_array_equal(pt,centers((near.astype(float)-s[:16].mean())/s[:16].std(),ix,features[loc],56,model))
                panel.add(tag,s,ix,pt,keep=True)
                if q==b:
                    for k,v in controls[p,fold,q].items():
                        np.testing.assert_allclose(panel.values[tag][k],v,rtol=0,atol=1.e-10)
    panel.compare(plans)


def contrasts(batches,plans,paired):
    events=np.concatenate([v[2] for v in batches],axis=0)
    per=np.stack([v[2].sum(0) for v in batches])
    draws=np.concatenate([v[3] for v in batches],axis=1)
    out=[]
    for j,(a,b) in enumerate(CONTRASTS):
        total,qa,qb,ba,bb=np.eye(len(plans))[5*j:5*j+5]
        for zero in (total-qa-bb,total-qb-ba):
            np.testing.assert_allclose(np.einsum("a,nab->nb",zero,events),0.,atol=1.e-10)
        effects=dict(matched=total,query=(qa+qb)/2,gallery=(ba+bb)/2,matching=(qa-qb)/2)
        for k,weight in effects.items():
            values=np.einsum("a,nab->nb",weight,events)
            parts=np.einsum("a,pab->pb",weight,per)
            low,high=np.quantile(draws@values,[.025,.975],axis=0)
            for t,event in enumerate(EVENTS):
                x=parts[:,t]
                expected=sum(w*r[event] for w,r in zip(weight,paired,strict=True))
                np.testing.assert_allclose(expected,x.sum(),rtol=0,atol=1.e-10)
                out.append(dict(first=a,second=b,effect=k,outcome=event,delta=x.sum(),lo=low[t],hi=high[t],
                           positive=int((x>1.e-9).sum()),min_loo=x.sum()-x.max(),max_loo=x.sum()-x.min()))
    return out


def main():
    jobs=parents()[:8]
    base,prior=parents()[8:10]
    controls=anchor(base,prior)
    assert [read(j)["fold"] for j in jobs]==list(range(8))
    assert [read(j)["jobs"][2] for j in jobs]==read(base)["jobs"]
    assert [read(j)["jobs"][0] for j in jobs]==[read(j)["source"] for j in read(prior)["jobs"]]
    engine=Review()
    rng=np.random.default_rng(7402)
    plans=list(comparisons())
    batches=[]
    for p in P:
        panel=Panel(p,engine)
        for job in jobs:
            collect(panel,job,controls,plans)
        batches.append(panel.finish(rng))
    all_rows,pairs=merge(batches,plans,"DINO74b")
    table("effects.csv",contrasts(batches,plans,pairs))
    save("summary.json",dict(jobs=jobs,anchors=[base,prior],anchors_replayed=len(controls),engine=engine.meta,
           seed=7402,draws=BOOT,arms=len(all_rows),pairs=len(pairs),tests=CONTRASTS,
           design="Matched diagonal, mean replacement in two directions, compatibility (matched average - swapped average). "
                  "HL compared with LH is primary. No change to the shallow template. Conditions on six products."))


if __name__=="__main__":
    main()
