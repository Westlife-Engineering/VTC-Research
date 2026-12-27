"""DINO67b. Conditional Q- and KV-width effects, including the interaction."""
import numpy as np
from common import expired,parent_file,save
from contrast.score import P
from reexpand.context_width import specs
from reexpand.dense import centers,head
from reexpand.panel import Panel,merge,BOOT,EVENTS
from reexpand.streamline import switch
from reviewpath.cpu import Review
from scorecard import read,parents,table


def plans():
    c=[v.name for v in specs()]
    for k,a,b in (("q_at_low_k",4,0),("q_at_high_k",1,3),("k_at_low_q",3,0),("k_at_high_q",1,4),
                  ("repeat",5,0),("detail",3,5),("both",1,0),("early_keys_low_q",6,7),("early_keys_high_q",9,8),
                  ("crossed",4,3),("early_only",6,0),("late_only",7,0),("early_only",9,4),("late_only",8,4)):
        yield k,c[a],c[b]
    for j,a in enumerate(c):
        if j!=2:
            yield "balanced",a,c[2]
        yield "earlier_updates",a,switch(294,98).name


def product(panel,job,back,tests):
    info=read(job)
    p=panel.p
    panel.start(info["fold"])
    meta=read(back,p+".json")
    assert not info["probe"] and info["old"]==read(back)["jobs"][0]
    assert read(job,p+".json")==dict(meta,observed=meta["ids"]+meta["rest"]) and meta["ids"]==panel.ids
    model=head(info["fit"],p)
    with np.load(parent_file(job,p+".npz")) as f,np.load(parent_file(back,p+".npz")) as check:
        rank=None
        for cfg in specs():
            expired()
            arm=cfg.name
            s,ix,pt,near,t,order=[f[arm+"."+a] for a in ("s","ix","point","near","third","support")]
            if rank is None:
                rank=order
            np.testing.assert_array_equal(rank,order)
            np.testing.assert_array_equal(s,near[:,:,4].astype(float).mean(1))
            np.testing.assert_array_equal(pt,centers((near.astype(float)-s[:16].mean())/s[:16].std(),ix,t,56,model))
            q=panel.add(arm,s,ix,pt,keep=True)
            if cfg.q==cfg.first==cfg.last and cfg.q!=98:
                tag=switch(cfg.q,cfg.q).name
                np.testing.assert_array_equal(s,check[tag+".s"])
                np.testing.assert_array_equal(q,check[tag+".q"])
        k=switch(294,98).name
        with np.load(parent_file(info["old"],p+".npz")) as z:
            s,ix,pt=[z[k+"."+a] for a in ("s","ix","point")]
            np.testing.assert_array_equal(s,check[k+".s"])
            panel.add(k,s,ix,pt,q=check[k+".q"])
    panel.compare(tests)


def effects(batches,tests,paired):
    # The same 4 arms, observations and donor draws are used in all contrasts.
    # This interaction concerns endpoint means, not the off-diagonal event counts.
    lookup={k:i for i,(k,_,_) in enumerate(tests)}
    units=np.concatenate([r[2] for r in batches],axis=0)
    count=np.concatenate([r[3] for r in batches],axis=1)
    def diff(name):
        return units[:,lookup[name]]
    def by_product(name):
        return np.stack([r[2][:,lookup[name]].sum(0) for r in batches])
    ql,qh,kl,kh="q_at_low_k","q_at_high_k","k_at_low_q","k_at_high_q"
    np.testing.assert_allclose(diff(qh)-diff(ql),diff(kh)-diff(kl),atol=2.e-12)
    np.testing.assert_allclose(diff(qh)+diff(kl),diff("both"),atol=2.e-12)
    out=[]
    for name,a,b,w in (("q_avg",ql,qh,(.5,.5)),("k_avg",kl,kh,(.5,.5)),("interaction",qh,ql,(1,-1)),
                       ("q_minus_k",ql,kl,(1,-1))):
        z=diff(a)*w[0]+diff(b)*w[1]
        per=by_product(a)*w[0]+by_product(b)*w[1]
        ci=np.quantile(count@z,[.025,.975],axis=0)
        for i,k in enumerate(EVENTS):
            score=z[:,i].sum()
            assert np.isclose(score,per[:,i].sum())
            assert np.isclose(score,paired[lookup[a]][k]*w[0]+paired[lookup[b]][k]*w[1])
            out.append(dict(contrast=name,endpoint=k,effect=score,lo=ci[0,i],hi=ci[1,i],
                            positive_products=(per[:,i]>1.e-9).sum(),drop_best=score-per[:,i].max()))
    table("effects.csv",out)


def compute():
    rows=[]
    for cfg in specs():
        rows.append(dict(arm=cfg.name,Q=cfg.depth_cost,K=cfg.keys,attention=cfg.attention_cost,projection=cfg.projection))
    control=switch(294,98)
    rows.append(dict(arm=control.name,Q=control.depth_cost,K=control.depth_cost,attention=control.attention_cost,
                     projection=12*(control.depth_cost+11)))
    for r in rows:
        r["mac"]=r["projection"]*384**2+2*r["attention"]*384
    for r in rows:
        r["relative_196"]=r["mac"]/rows[2]["mac"]
    table("compute.csv",rows)


def main():
    jobs,backs=parents()[:8],parents()[8:16]
    assert [read(j)["fold"] for j in jobs]==[read(j)["fold"] for j in backs]==list(range(8))
    tests=list(plans())
    batches=[]
    rng=np.random.default_rng(6702)
    engine=Review()
    for p in P:
        panel=Panel(p,engine)
        for j,k in zip(jobs,backs,strict=True):
            product(panel,j,k,tests)
        batches.append(panel.finish(rng))
    macro,paired=merge(batches,tests,"DINO67b")
    effects(batches,tests,paired)
    compute()
    save("summary.json",dict(jobs=jobs,backs=backs,arms=len(macro),tests=len(paired),seed=6702,draws=BOOT,
        engine=engine.meta,design="2x2 in count of fine cells over B4-11. Main effects averaged over the other factor. K and V co-vary.",
        costs="Linear maps plus two attention products, CLS included for MAC. Excludes preprocessing, normalization, memory, ranking, bank and decoder."))


if __name__=="__main__":
    main()
