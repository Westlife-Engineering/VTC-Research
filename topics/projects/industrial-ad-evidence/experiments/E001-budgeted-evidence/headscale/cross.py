"""D73b. Change only the lookup bank and threshold donors. Reuse first-bank fitted heads."""
from contextlib import ExitStack
import numpy as np
from common import OUT,expired,parent_file,save
from contrast.score import P
from headscale.commonfit import features,headpos,predict
from headscale.extract import MAIN,PATHS
from headscale.fit import controls
from headscale.score import intervals
from mapfusion.subpixel import SUB
from reexpand.panel import Panel,merge,EVENTS
from reexpand.split_cross import BOOT,draw
from reviewpath.cpu import Review
from scorecard import parents,read,table

ARMS=("old","special","equal","heat","median")


def models(k):
    return {"old":"old.VH","special":k+".VH","equal":k+".matchedRows","heat":k+".H","median":"median"}


def contrasts():
    for k in MAIN:
        for a in ARMS[1:]:
            yield "within",k+"."+a,k+".old"
    for k in ("N672","N784"):
        for a in ARMS:
            yield "between","M392."+a,k+"."+a


def process(p,jobs,native,replay,fit,score,engine,plans,rng):
    panel=Panel(p,engine)
    saved={}
    with ExitStack() as stack:
        def load(job,tag=""):
            return stack.enter_context(np.load(parent_file(job,p+tag+".npz")))
        a=load(native)
        b=load(replay)
        prior=load(score)
        trained=load(fit,".models")
        control=load(fit,".points")
        meta=read(native,p+".json")
        assert read(replay,p+".json")==meta and meta["ids"]==panel.ids
        weights={}
        for k in MAIN:
            for tag in list(models(k).values())[:-1]:
                weights[tag]=(trained[tag+".weight"],trained[tag+".bias"],None)
        for fold,job in enumerate(jobs):
            expired()
            m=read(job,p+".json")
            assert m["ids"]==panel.ids and m["rest"][:8*fold]+m["refs"]+m["rest"][8*fold:]==meta["members"]
            panel.start(fold)
            with np.load(parent_file(job,p+".npz")) as f:
                for k in MAIN:
                    n=PATHS[k].side//14
                    label=(f"f{fold}." if k=="N672" else "")+PATHS[k].name+"."
                    raw,stored=(a,b) if k=="N672" else (f,f)
                    s,ix,old=[raw[label+z] for z in ("s","ix","point")]
                    near,t=[stored[label+z] for z in ("near","third")]
                    np.testing.assert_array_equal(s,near[:,:,4].astype(float).mean(1))
                    x=features((s,ix,near,t))
                    for arm,source in models(k).items():
                        v=(controls(x)[source] if arm=="median" else
                           predict(x,weights[source],"H" if arm=="heat" else "VH"))
                        keys=k+"."+arm
                        pt=headpos(ix,n,v)
                        if arm=="old":
                            np.testing.assert_array_equal(pt,old)
                        q=panel.add(keys,s,pt=pt,n=n,keep=True)
                        saved[f"f{fold}."+keys+".pt"]=pt[panel.sel]
                        if not fold:
                            np.testing.assert_array_equal(pt,control[k+"."+source])
                            np.testing.assert_array_equal(q,prior[k+"."+source+".quality"])
            panel.compare(plans)
    units=np.stack(panel.units)
    np.savez_compressed(OUT/(p+".units.npz"),changes=units,**saved)
    return panel.finish(rng),units


def inspect(results,plans):
    units=np.concatenate([x[1] for x in results],axis=1)
    weight=np.concatenate([x[0][3] for x in results],axis=1).astype(float)
    assert units.shape==(8,506,len(plans),len(EVENTS))
    stats=[]
    for name,idx in (("all",slice(None)),("others",slice(1,None))):
        for j,(test,arm,ref) in enumerate(plans):
            v=units[idx,:,j]
            if test=="between" and not arm.endswith(".old"):
                k=plans.index(("between","M392.old",ref.split(".")[0]+".old"))
                w=units[idx,:,k]
                variants=(("raw",v),("gap",v-w))
            else:
                variants=(("raw",v),)
            for typ,a in variants:
                delta=a.mean(0)
                row=intervals(delta,weight)
                for key in ("half","cover","pure"):
                    values=a[:,:,EVENTS.index(key)]
                    good=(values>1.e-10).sum(0)
                    bad=(values< -1.e-10).sum(0)
                    row.update({key+"_only_gain":np.sum((good>0)&(bad==0)),
                        key+"_only_loss":np.sum((good==0)&(bad>0)),key+"_flip":np.sum((good>0)&(bad>0)),
                        key+"_repeated_gain":np.sum(good>=4),key+"_repeated_loss":np.sum(bad>=4),
                        key+"_positive_folds":np.sum(values.sum(1)>1.e-10),
                        key+"_up":np.maximum(0,values).sum()/len(a),key+"_down":np.maximum(0,-values).sum()/len(a)})
                stats.append(dict(scope=name,kind=typ,test=test,arm=arm,ref=ref,**row))
    table("consistency.csv",stats)


def main():
    replay,fit,score,native=parents()[:4]
    jobs=parents()[4:12]
    assert read(replay)["base"]==native and read(replay)["jobs"]==jobs and read(score)["inputs"][0]==fit
    engine=Review()
    rng=np.random.default_rng(7301)
    plans=list(contrasts())
    results=[process(p,jobs,native,replay,fit,score,engine,plans,rng) for p in P]
    inspect(results,plans)
    summary,pairs=merge([v[0] for v in results],plans,"DINO73b")
    save("summary.json",dict(inputs=parents(),engine=engine.meta,plans=plans,arms=len(summary),
         contrasts=len(pairs),draws=BOOT,seed=7301,items=506,folds=8))


if __name__=="__main__":
    main()
