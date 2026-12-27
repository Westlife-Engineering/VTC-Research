"""DINO68b. Reconcile the three exits and test interaction with early contraction."""
import numpy as np
from common import save,parent_file,expired
from contrast.score import P
from reexpand.dense import centers,head
from reexpand.panel import Panel,merge,BOOT
from reexpand.progressive import CONFIGS,MODES,key,work
from reexpand.stage import Route
from reviewpath.cpu import Review
from scorecard import parents,read,table

FIXED=(Route(784,11),Route(784,11,3,11,392,"mean"),Route(784,11,3,11,196,"mean"))
CANON="map.11.12"


def comparisons():
    for i,c in enumerate(CONFIGS):
        k10,k11,k12,before,after=[key(c,t) for t in MODES]
        for kind,a,b in (("earlier",k10,k11),("later",k12,k11),("late_map",after,k11),("early_map",before,k11),
                         ("tap_pair",after,before),("early_vs_exit",before,k10)):
            yield kind,a,b
        for t in ((10,),(10,11),(11,12)):
            a=key(c,t)
            yield "m392",a,FIXED[1].name
            yield "native",a,FIXED[0].name
        yield "same_map",after,CANON
        if i in (0,2):
            # Equal position budget at B11. The B12 width differs by design.
            j=3 if i==0 else 4
            for t in MODES:
                yield "matched_at_11",key(c,t),key(CONFIGS[j],t)


def collect(panel,job,back,base,plain,native,plans):
    info=read(job)
    fold=info["fold"]
    p=panel.p
    panel.start(fold)
    assert not info["probe"] and info["controls"]==read(back)["jobs"][:2]
    assert read(base)["job"]==info["source"] and read(plain)["old"]==base
    meta=read(job,p+".json")
    assert meta["ids"]==panel.ids and meta["observed"]==panel.ids+meta["rest"]
    assert read(back,p+".json")==read(base,p+".json")==read(plain,p+".json")=={k:meta[k] for k in ("ids","refs","rest")}
    model=head(info["fit"],p)
    with np.load(parent_file(job,p+".npz")) as f,np.load(parent_file(back,p+".npz")) as g:
        for c in CONFIGS:
            expired()
            for t in MODES:
                k=key(c,t)
                s,ix,pt,near,h=[f[k+"."+a] for a in ("s","ix","point","near","third")]
                np.testing.assert_array_equal(s,near[:,:,4].astype(float).mean(1))
                np.testing.assert_array_equal(pt,centers((near.astype(float)-s[:16].mean())/s[:16].std(),ix,h,56,model))
                q=panel.add(k,s,None,pt,keep=True,extra=work(c,t))
                if t==(11,):
                    np.testing.assert_array_equal(s,g[c.name+".s"])
                    np.testing.assert_array_equal(q,g[c.name+".q"])
    with np.load(parent_file(base,p+".npz")) as f:
        for r in FIXED:
            panel.add(r.name,f[r.name+".s"],q=f[r.name+".q"],extra=dict(positions=r.depth_cost,
                       pairs=r.attention_cost,depth=r.stop,lookups=1))
    with np.load(parent_file(plain,p+".npz")) as f:
        for k,t in ((CANON,(11,12)),("map.10.11",(10,11))):
            panel.add(k,f[k+".s"],q=f[k+".q"],extra=work(CONFIGS[5],t))
    for r in (Route(672,11),Route(784,10,3,10,294,"mean")):
        pre=f"f{fold}."+r.name+"."
        panel.add(r.name,native[pre+"s"],q=native[pre+"q"],extra=dict(positions=r.depth_cost,
                      pairs=r.attention_cost,depth=r.stop,lookups=1))
    panel.compare(plans)


def main():
    jobs,backs,bases,plain,native=parents()[:8],parents()[8:16],parents()[16:24],parents()[24:32],parents()[32]
    for group in (jobs,backs,bases,plain):
        assert [read(j)["fold"] for j in group]==list(range(8))
    assert read(native)["jobs"][:8]==[read(j)["source"] for j in jobs]
    plans=list(comparisons())
    for c in (CONFIGS[0],CONFIGS[2],CONFIGS[5],CONFIGS[-1]):
        for t in ((10,11),(11,12)):
            for v in (Route(672,11),Route(784,10,3,10,294,"mean")):
                plans.append(("cost_neighbor",key(c,t),v.name))
    engine=Review()
    rng=np.random.default_rng(6802)
    result=[]
    for p in P:
        panel=Panel(p,engine)
        assert read(native,p+".json")["ids"]==panel.ids
        with np.load(parent_file(native,p+".npz")) as f:
            for a,b,c,d in zip(jobs,backs,bases,plain,strict=True):
                collect(panel,a,b,c,d,f,plans)
        result.append(panel.finish(rng))
    macro,contrasts=merge(result,plans,"DINO68b")
    brief=("contrast","arm","ref","half","half_lo","half_hi","half_positive","half_products","half_common","half_up",
           "half_down","half_other","micro","fp","pure","m14_half","strict","win")
    table("effects.csv",[{k:r[k] for k in brief} for r in contrasts])
    save("summary.json",dict(jobs=jobs,backs=backs,bases=bases,plain=plain,native=native,seed=6802,draws=BOOT,arms=len(macro),
        comparisons=len(plans),engine=engine.meta,design="Progressive readouts. Numeric x counts refer to B11. B12 retains final width."))


if __name__=="__main__":
    main()
