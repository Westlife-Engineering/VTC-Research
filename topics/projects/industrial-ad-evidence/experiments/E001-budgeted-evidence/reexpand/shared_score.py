"""DINO62d2. Separate image, position and mixed-inner-product restrictions."""
from contextlib import ExitStack
import numpy as np
from common import expired,parent_file,save
from contrast.score import P
from reexpand.dense import centers,head
from reexpand.panel import Panel,merge,BOOT
from reexpand.sharedkey import LINKS,name
from reviewpath.cpu import Review
from scorecard import read,parents,table

KINDS=("map","image","shared","add")


def contrasts():
    for link in LINKS:
        for a,b in (("image","map"),("shared","image"),("add","shared"),("shared","map"),("add","map")):
            yield a+"_minus_"+b,name(a,link),name(b,link)


def diagnostic(panel,diag):
    assert np.isfinite(diag).all() and diag.shape==(len(panel.ids)+56,len(LINKS),14)
    assert diag[:,:,:2].min()>=-2.e-7
    base=diag[panel.sel]
    groups=dict(all=np.ones(len(base),bool),normal=~panel.pos,tiny=panel.tiny,positive=panel.pos)
    for j,t in enumerate(LINKS):
        for g,ix in groups.items():
            x=base[ix,j]
            yield dict(product=panel.p,fold=panel.fold,layers="_".join(map(str,t)),group=g,n=len(x),
                    image_gap=x[:,2].sum(),spatial_gap=x[:,3].sum(),same_key=x[:,4:6].sum()/2,
                    same_image=x[:,6:8].sum()/2,same_cell=x[:,8:10].sum()/2,
                    peaks_image_gap=x[:,10:12].sum()/2,peaks_spatial_gap=x[:,12:14].sum()/2,
                    primary_key=x[:,4].sum(),secondary_key=x[:,5].sum())


def summary(items):
    for t in LINKS:
        for g in ("all","normal","tiny","positive"):
            name="_".join(map(str,t))
            selected=[r for r in items if r["layers"]==name and r["group"]==g]
            assert len(selected)==48
            n=sum(r["n"] for r in selected)
            yield dict(layers=name,group=g,n=n//8,**{k:sum(r[k] for r in selected)/n
                     for k in selected[0] if k not in ("product","fold","layers","group","n")})


def one(panel,job,prior,plans):
    info=read(job)
    panel.start(info["fold"])
    p=panel.p
    base=info["old"]
    assert read(prior)["job"]==base and not info["probe"]
    meta=read(prior,p+".json")
    assert meta["ids"]==panel.ids
    assert read(job,p+".json")==read(base,p+".json")==dict(meta,observed=meta["ids"]+meta["rest"])
    model=head(info["fit"],p)
    with ExitStack() as stack:
        raw,old,prev=[stack.enter_context(np.load(parent_file(q,p+".npz"))) for q in (job,base,prior)]
        report=list(diagnostic(panel,raw["diag"]))
        np.testing.assert_array_equal(raw["support"],old["support"])
        for t in LINKS:
            for k in KINDS:
                f=old if k=="add" else raw
                arm=name(k,t)
                s,ix,pt,near,h=[f[arm+"."+a] for a in ("s","ix","point","near","third")]
                np.testing.assert_array_equal(s,near[:,:,4].astype(float).mean(1))
                np.testing.assert_array_equal(pt,centers((near.astype(float)-s[:16].mean())/s[:16].std(),ix,h,56,model))
                q=panel.add(arm,s,ix,pt,keep=k in ("image","shared"))
                if k in ("map","add"):
                    np.testing.assert_array_equal(q,prev[arm+".q"])
                    np.testing.assert_array_equal(s,prev[arm+".s"])
    panel.compare(plans)
    return report


def main():
    jobs,prior=parents()[:8],parents()[8:16]
    assert [read(j)["fold"] for j in jobs]==[read(j)["fold"] for j in prior]==list(range(8))
    plans=list(contrasts())
    engine=Review()
    rng=np.random.default_rng(6204)
    batches=[];extra=[]
    for p in P:
        panel=Panel(p,engine)
        for j,k in zip(jobs,prior,strict=True):
            expired()
            extra.extend(one(panel,j,k,plans))
        batches.append(panel.finish(rng))
    macro,paired=merge(batches,plans,"DINO62d2")
    table("matches.csv",list(summary(extra)))
    table("diagnostics.csv",extra)
    save("summary.json",dict(jobs=jobs,prior=prior,arms=len(macro),engine=engine.meta,seed=6204,draws=BOOT,
         design="Same image, exact same spatial key, added feature (including cross terms and renormalization) versus free two-field choice.",
         matches="Agreement at the two freely chosen peaks. Gaps in raw distance. Average over 8 banks before stratified resampling."))


if __name__=="__main__":
    main()
