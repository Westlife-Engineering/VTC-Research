"""DINO26c. Matched original-pixel reviews at fixed and adaptive resolution.

All methods get the same optional 3x3 displacement estimator. The alert
model is unchanged. Dense readouts here are references for the later
online measurement, not measurements of its compute cost.
"""
import numpy as np
from common import OUT,expired,parent_file,save
from contrast.score import P
from evidence.verify import groups,mask_pixels
from mapfusion.area import covered
from mapfusion.pair import source,resize
from mapfusion.subpixel import displacement,move,SUB
from scorecard import parents,read,table,metric,dump_metrics
from smalltower.pairs import gate,cutoff_law,summarize

SIDE=(280,336,392,504,588,672,784,896)
MODES=("zero","quadratic","warm","median")
BUDGET=(512,2048)


def fields(curve,p,ids,refs):
    for side in SIDE:
        for rule in (("g2","far32") if side>=588 else ("g2",)):
            k=str(side)+"b12"+("f" if rule=="far32" else "")
            z,x,ix=source(curve,p,side,ids,refs,rule)
            yield k,z,x,ix


def regions(z,ix,tiny,truth):
    n=z.shape[-1]
    out={}
    cache={}
    for how,d in displacement(z,ix):
        if how not in MODES:
            continue
        j=move(ix,n,d)
        val=[]
        for i,(loc,t) in enumerate(zip(j[tiny],truth,strict=True)):
            k=(i,tuple(loc))
            if k not in cache:
                cache[k]=covered(loc,n*SUB,t,BUDGET)
            val.append(cache[k])
        out[how]=j,np.array(val)
    return out


def measure(p,curve,prior,quality,check):
    rows,h,g,refs=groups(p)
    ids=[r["id"] for r in rows+h]
    assert ids==read(prior,p+".json")["ids"]==read(check,p+".json")["ids"]
    other=read(quality,p+".json")
    assert ids==other["ids"]
    tiny=g["pos"][g["tiny"][g["pos"]]]
    dev=np.arange(16,len(rows))
    truth=[]
    for i in tiny:
        r=rows[i]
        y,x=mask_pixels(r["mask_path"],r["mask_sha256"])
        truth.append(1024*y+x)
    sizes=np.array(list(map(len,truth)))
    sites={}
    scores={}
    archive={"tiny":tiny,"sizes":sizes}
    for name,z,s,ix in fields(curve,p,ids,refs):
        expired()
        np.testing.assert_allclose(s,other["records"][name]["scores"],atol=2.e-4,rtol=0)
        assert np.array_equal(s>max(s[:16]),np.array(other["records"][name]["scores"])>other["records"][name]["cut"])
        scores[name]=s
        sites[name]=regions(z,ix,tiny,truth)
        if name=="280b12":
            coarse=resize(z,56,"near")
        if name=="784b12f":
            fine=z
    with np.load(parent_file(prior,p+".npz")) as data:
        scores["mean"]=data["mean.bound.s"]
        for name,weight in (("shape25",.25),("shape50",.5)):
            field=coarse*weight+(1-weight)*fine
            sites[name]=regions(field,data[name+".pos"],tiny,truth)
    with np.load(parent_file(check,p+".npz")) as ref:
        for src,k in (("280b12","first"),("shape50","shape50"),("784b12f","high")):
            for mode in MODES:
                ix,value=sites[src][mode]
                np.testing.assert_array_equal(ix,ref[f"{k}.{mode}.own.ix"])
                np.testing.assert_array_equal(value,ref[f"{k}.{mode}.own"])
    for src,modes in sites.items():
        for mode,(ix,value) in modes.items():
            archive[f"{src}.{mode}.ix"]=ix
            archive[f"{src}.{mode}.area"]=value
    for k,s in scores.items():
        archive[k+".score"]=s
    np.savez_compressed(OUT/(p+".npz"),**archive)
    save(p+".json",dict(ids=ids,tiny=tiny.tolist(),area=BUDGET))
    out=[]
    for k,s in scores.items():
        stats,flag,beats,pm=summarize(s,g,rows)
        v,mass=cutoff_law(s[g["neg"]])
        cuts=np.r_[stats["cut"],v]
        alarm=s[tiny]>cuts[:,None]
        assert np.array_equal(flag[tiny],alarm[0])
        basex=scores["280b12"]
        for mode in (("need","positive","all") if k=="mean" else ("fixed",)):
            if mode=="fixed":
                call=np.zeros((len(cuts),len(s)),bool)
            elif mode=="all":
                call=np.ones((len(cuts),len(s)),bool)
            else:
                call=gate(basex,cuts[:,None],"r15")
                if mode=="positive":
                    call|=basex-1.5>cuts[:,None]
            for report in (("784b12f","shape25","shape50") if k=="mean" else (k,)):
                for method in MODES:
                    for i,a in enumerate(BUDGET):
                        arm=f"{k}.{mode}.{report}.{method}.a{a}"
                        key="280b12" if k=="mean" else k
                        extract=lambda m:np.where(call[:,tiny],sites[report][m][1][:,i],sites[key][m][1][:,i])
                        value=extract(method)
                        zero=extract("zero")
                        joint=alarm&(value>0)
                        half=alarm&(2*value>=sizes)
                        hit0=alarm&(zero>0)
                        half0=alarm&(2*zero>=sizes)
                        mean=lambda x:(mass@x[1:]).mean()
                        out.append(dict(arm=arm,product=p,score=k,mode=mode,report=report,method=method,area=a,
                            **stats,calls=call[0,dev].sum(),normal_calls=call[0,g["neg"]].sum(),
                            joint=joint[0].sum(),half=half[0].sum(),hit=(value[0]>0).sum(),
                            capture=(value[0]*alarm[0]/sizes).mean(),
                            up=(joint[0]&~hit0[0]).sum(),down=(hit0[0]&~joint[0]).sum(),
                            half_up=(half[0]&~half0[0]).sum(),half_down=(half0[0]&~half[0]).sum(),
                            m14_hit=mean(joint),m14_half=mean(half),m14_cover=mean(alarm*value/sizes),
                            m14_delta=mean(alarm*(value-zero)/sizes)))
    return out


def main():
    check,quality=parents()[:2]
    info=read(check)
    prior=info["source"]
    assert (info["low"],info["high"])==(280,784)
    curve=read(read(read(read(prior)["source"])["source"])["curve"])
    by=[d for p in P for d in measure(p,curve,prior,quality,check)]
    keys=("arm","score","mode","report","method","area")
    macro=[]
    for tag in dict.fromkeys(r["arm"] for r in by):
        a=[r for r in by if r["arm"]==tag]
        assert [r["product"] for r in a]==list(P)
        d={k:a[0][k] for k in keys}
        for k in a[0]:
            if k in (*keys,"product","cut"):
                continue
            v=np.array([r[k] for r in a])
            d[k]=v.mean() if k.startswith("m14") or k in ("capture","roc05","roc05_all","auc_all") else v.sum()
            if k=="m14_delta":
                d.update(better=(v>1.e-12).sum(),worse=(v< -1.e-12).sum(),loo_min=(v.sum()-v.max())/5)
        macro.append(d)
    table("by.csv",by)
    table("macro.csv",macro)
    table("focus.csv",[a for a in by if a["area"]==2048 and a["method"] in ("zero","median")])
    dump_metrics([metric("DINO26c","six-dev",r["arm"],"m14_cover",r["m14_cover"],"ratio","macro.csv") for r in macro])
    save("summary.json",dict(prior=prior,quality=quality,check=check,arms=len(macro),side=SIDE,sub=SUB,areas=BUDGET,
        readout="Original patch score, distinct centers displaced at most 7/15 cell in either axis.",
        note="Static dense oracle. Same estimator on low and high. No ranking or action changed by displacement."))


if __name__=="__main__":
    main()
