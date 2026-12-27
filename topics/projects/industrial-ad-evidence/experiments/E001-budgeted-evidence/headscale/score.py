"""D73a. Compare frozen centers after fitting with common alarm and review areas."""
import numpy as np
from common import OUT,expired,parent_file,save
from contrast.score import P
from headscale.extract import MAIN,PATHS
from headscale.commonfit import real
from mapfusion.subpixel import SUB
from reexpand.panel import Panel,EVENTS,summarize
from reexpand.robust import quality_at,chances
from reexpand.split_cross import BOOT,draw
from reviewpath.cpu import Review
from scorecard import read,parents,table


def contrasts():
    for k in MAIN:
        trained=k+"."+k+".VH"
        for alt in ("old.VH","median","zero",k+".V",k+".H",k+".matchedRows",
                    *(other+".VH" for other in (*MAIN,"D672") if other!=k)):
            yield "adapt",trained,k+"."+alt
    for base in ("N672","N784"):
        for name in ("zero","median","old.VH","N672.VH","N784.VH","M392.VH","D672.VH"):
            yield "fixed","M392."+name,base+"."+name
        for kind in ("VH","V","H","matchedRows"):
            yield "matched","M392.M392."+kind,base+"."+base+"."+kind


def intervals(values,weights):
    answer={}
    assert values.shape==(506,len(EVENTS))
    for k,t in enumerate(EVENTS):
        z=values[:,k]
        answer[t]=z.sum()
        answer[t+"_lo"],answer[t+"_hi"]=np.quantile(weights@z,[.025,.975])
    return answer


def main():
    job,d43,d64=parents()[:3]
    cfg=read(job)
    engine=Review()
    tests=list(contrasts())
    rng=np.random.default_rng(7301)
    by=[];paired=[];weights=[];units=[];checks=0
    for p in P:
        expired()
        panel=Panel(p,engine)
        panel.start(0)
        rows=panel.dev
        assert panel.ids==read(cfg["full"],p+".json")["ids"]
        extra={}
        with np.load(parent_file(job,p+".points.npz")) as pts:
            for k in MAIN:
                s,ix,v,t,old=real(k,cfg["full"],cfg["native"],p)
                n=PATHS[k].side//14
                alert=chances(s[panel.sel],s[-56:],30,2)
                prefix=("f0." if k=="N672" else "")+PATHS[k].name
                with np.load(parent_file(d64 if k=="N672" else d43,p+".npz")) as f:
                    prior=f[prefix+".q"]
                    np.testing.assert_array_equal(f[prefix+".s"],s)
                for head in cfg["heads"]:
                    tag=k+"."+head
                    pt=pts[tag]
                    q,c=quality_at(panel.truth,pt[panel.sel],n*SUB,panel.tiny,engine,panel.cache)
                    if head=="old.VH":
                        np.testing.assert_array_equal(q,prior)
                        np.testing.assert_array_equal(old,pt)
                        checks+=len(q)
                    cnt=(pt[panel.sel]!=old[panel.sel]).sum()
                    panel.add(tag,s,ix,pt,q=q,extra=dict(circle=alert@c[:,1,1],
                       pure_circle=c[:,1,1].sum(),pure512=q[:,0,1].sum(),
                       moved=cnt,moved_tiny=(pt[panel.sel][panel.tiny]!=old[panel.sel][panel.tiny]).sum()))
                    extra[tag+".quality"]=q
                    extra[tag+".circle"]=c
        panel.compare(tests)
        by.extend(panel.by)
        paired.extend(panel.diffs)
        weights.append(draw(rng,rows))
        extra["units"]=panel.units[0]
        units.append(extra["units"])
        np.savez_compressed(OUT/(p+".npz"),**extra)
        print(p,len(rows),len(panel.cache),len(panel.by),flush=True)
    table("by.csv",by)
    table("contrasts-by.csv",paired)
    cols=("contrast","arm","ref")
    fields=[k for k in by[0] if k not in ("product","fold","arm")]
    changes=[k for k in paired[0] if k not in ("product","fold",*cols)]
    macro=summarize(by,("arm",),fields)
    pairs=summarize(paired,cols,changes)
    table("macro.csv",macro)
    for row in pairs:
        # summarize treats *_ratio as a per-product macro, as intended.
        assert abs(row["half_up"]-row["half_down"]-row["half"])<1.e-8
    index={tuple(v[k] for k in cols):v for v in pairs}
    stack=np.concatenate(units)
    weight=np.concatenate(weights,axis=1).astype(float)
    assert weight.shape==(BOOT,506)
    products=np.stack([x.sum(0) for x in units])
    for j,t in enumerate(tests):
        result=intervals(stack[:,j],weight)
        assert abs(result["half"]-index[t]["half"])<1.e-8
        index[t].update(result)
        delta=products[:,j,0]
        index[t].update(drop_min=delta.sum()-delta.max(),drop_max=delta.sum()-delta.min(),
                        positive=int((delta>0).sum()))
    table("contrasts.csv",pairs)
    diff=[]
    for base in ("N672","N784"):
        for x in ("VH","matchedRows","V","H"):
            plus=("matched","M392.M392."+x,base+"."+base+"."+x)
            minus=("fixed","M392.old.VH",base+".old.VH")
            a,b=tests.index(plus),tests.index(minus)
            delta=products[:,a,0]-products[:,b,0]
            diff.append(dict(ref=base,model=x,
                         drop_min=delta.sum()-delta.max(),drop_max=delta.sum()-delta.min(),
                         **intervals(stack[:,a]-stack[:,b],weight)))
    table("gaps.csv",diff)
    save("summary.json",dict(inputs=parents(),heads=cfg["heads"],tests=tests,engine=engine.meta,
                             checks=checks,seed=7301,boot=BOOT,arms=len(macro)))


if __name__=="__main__":
    main()
