"""DINO27b. Control for sparse sampling of the fixed input sizes.

The layer fusion averages independently normalized scores. Only the
deepest layer of the last view supplies the two returned coordinates.
"""
import numpy as np
from common import OUT,expired,parent_file,save
from contrast.score import P
from evidence.policy import standard
from evidence.verify import groups,mask_pixels
from fastpixels.coeff import INTERIOR,ACCEPTED
from mapfusion.area import covered
from mapfusion.subpixel import displacement,move,SUB
from peakspace.peaks import select
from phasegrid.score import split
from scorecard import read,parents,table,dump_metrics,metric
from smalltower.pairs import summarize
from smalltower.score import load,TAPS
from smalltower.views import View,Trial,design
from subpatch.fixed import BUDGET
from frontier.grid import TAPS as EXTRA_TAPS

SIZES=tuple(sorted(ACCEPTED))
FAMILIES=("single","far","layers","layers_far")


def view(side,family):
    return View(side,(11,12) if "layers" in family else (12,),"far32" if "far" in family else "g2")


def controls():
    singles=[Trial(view(s,k)) for k in FAMILIES for s in SIZES]
    dual=[a for a in design().values() if a.y and a.op=="mean" and a.mode=="all"]
    full={a.name:a for a in singles+dual}
    assert len(full)==len(FAMILIES)*len(SIZES)+4
    return full


def maps(p,ids,refs,curves,extra,s):
    if s in INTERIOR:
        j=extra[s]
        cfg=read(j,p+".json")
        assert cfg["ids"]==ids and cfg["refs"]==refs
        with np.load(parent_file(j,p+".npz")) as f:
            data=f["field"]
        return {t:data[:,i] for i,t in enumerate(EXTRA_TAPS)}
    j=curves["index"][p][str(s)]
    cfg=read(j,"design.json")
    assert cfg["ids"]==ids and cfg["refs"]==refs
    d=load(j,"half",s)[:,:,cfg["support"].index("global")]
    return {t:split(d[:,TAPS.index(t)],s) for t in EXTRA_TAPS}


def median(z,ix,n):
    shift=dict(displacement(z.reshape(-1,n,n),ix))["median"]
    return move(ix,n,shift)


def measure(s,g,rows,tiny,sizes,areas):
    d,flag,beats,m=summarize(s,g,rows)
    a=flag[tiny]
    d.update(ntiny=len(tiny),normal=len(g["neg"]))
    for col,area in enumerate(BUDGET):
        v=areas[:,col]
        z=v/sizes
        d.update({f"hit{area}":(v>0).sum(),f"joint{area}":(a&(v>0)).sum(),f"half{area}":(a&(z>=.5)).sum(),
                  f"capture{area}":(a*z).mean(),f"m14_hit{area}":(m*(v>0)).mean(),
                  f"m14_half{area}":(m*(z>=.5)).mean(),f"m14_cover{area}":(m*z).mean()})
    return d


def aggregate(stats,names):
    group=("arm","family","side","rule","depth","shots")
    out=[]
    for name in names:
        rec=[r for r in stats if r["arm"]==name]
        assert [r["product"] for r in rec]==list(P)
        d={k:rec[0][k] for k in group}
        for k in rec[0]:
            if k in group or k in ("product","cut"):
                continue
            vals=np.array([r[k] for r in rec])
            rate=k.startswith(("m14","capture","auc","roc"))
            d[k]=vals.mean() if rate else vals.sum()
            if k in ("m14","m14_cover2048"):
                d[k+"_min"]=vals.min()
                d[k+"_loo_low"]=(vals.sum()-vals.max())/(len(vals)-1)
                d[k+"_loo_high"]=(vals.sum()-vals.min())/(len(vals)-1)
        out.append(d)
    return out


def study(p,curves,extra,prior,plan,fixed):
    rows,h,g,refs=groups(p)
    ids=[r["id"] for r in rows+h]
    refids=[r["id"] for r in refs]
    baseline=read(prior,p+".json")
    assert ids==baseline["ids"]==read(fixed,p+".json")["ids"]
    with np.load(parent_file(fixed,p+".npz")) as f:
        old={k:f[k] for k in f.files if ".median." in k or k in ("tiny","sizes")}
    tiny=old["tiny"]
    sizes=old["sizes"]
    assert np.array_equal(tiny,g["pos"][g["tiny"][g["pos"]]])
    masks=[]
    for i in tiny:
        y,x=mask_pixels(rows[i]["mask_path"],rows[i]["mask_sha256"])
        masks.append(1024*y+x)
    assert np.array_equal(sizes,[len(t) for t in masks])
    saved=dict(tiny=tiny,sizes=sizes)
    evidence={};scores={};fit={}
    for s in SIZES:
        expired()
        n=s//14
        data=maps(p,ids,refids,curves,extra,s)
        cache={}
        for rule in ("g2","far32"):
            layers={}
            for t,raw in data.items():
                d=select(raw,n,rule)
                z=standard(d.score)
                layers[t]=z
                name=View(s,(t,),rule).name
                fit[name]=d.score[:16].tolist()
                saved[name+".pos"]=d.positions
                saved[name+".raw"]=d.score
                if t==12:
                    shift=(raw.astype(float)-np.mean(d.score[:16]))/np.std(d.score[:16])
                    centers=median(shift,d.positions,n)
                    counts=[]
                    for i,loc in enumerate(centers[tiny]):
                        key=i,*loc
                        if key not in cache:
                            cache[key]=covered(loc,n*SUB,masks[i],BUDGET)
                        counts.append(cache[key])
                    areas=np.stack(counts)
                    saved[name+".area"]=areas
                    saved[name+".center"]=centers
                    if name+".median.area" in old:
                        np.testing.assert_array_equal(centers,old[name+".median.ix"])
                        np.testing.assert_array_equal(areas,old[name+".median.area"])
                    evidence[s,rule]=areas
            scores[View(s,(12,),rule)]=layers[12]
            scores[View(s,(11,12),rule)]=.5*(layers[11]+layers[12])
    stats=[]
    for k,t in plan.items():
        s=scores[t.x] if t.y is None else .5*(scores[t.x]+scores[t.y])
        last=t.y or t.x
        saved[k+".s"]=s
        if k in baseline["records"]:
            d=baseline["records"][k]
            a=np.asarray(d["scores"])
            assert np.max(abs(a-s))<2.e-4
            assert np.array_equal(a[16:len(rows)]>d["cut"],s[16:len(rows)]>max(s[:16]))
        desc=measure(s,g,rows,tiny,sizes,evidence[last.side,last.method])
        family=next(j for j in FAMILIES if view(last.side,j)==last) if not t.y else "dual"
        stats.append(dict(arm=k,product=p,family=family,shots=1+int(t.y is not None),
                          side=last.side,rule=last.method,depth=len(last.taps),**desc))
    np.savez_compressed(OUT/(p+".npz"),**saved)
    save(p+".json",dict(ids=ids,refs=refids,fit=fit,dev=len(rows)-16))
    print(p,len(stats),flush=True)
    return stats


def main():
    curve,prior,fixed,*jobs=parents()[:3+len(INTERIOR)]
    extra={read(j)["side"]:j for j in jobs}
    assert set(extra)==set(INTERIOR) and read(fixed)["quality"]==prior
    plan=controls()
    by=[r for p in P for r in study(p,read(curve),extra,prior,plan,fixed)]
    macro=aggregate(by,plan)
    table("by.csv",by)
    table("macro.csv",macro)
    table("byfocus.csv",[r for r in by if r["family"] in ("single","dual")])
    table("numeric.csv",[dict(side=s,**{k:read(j)[k] for k in (
        "n","tile","positions","centers","max_error","near_error")}) for s,j in sorted(extra.items())])
    dump_metrics([metric("DINO27b","six-dev",r["arm"],"m14_cover2048",r["m14_cover2048"],"ratio","macro.csv")
                 for r in macro])
    save("summary.json",dict(curves=curve,prior=prior,fixed=fixed,extra=extra,sizes=SIZES,arms=list(plan),
         area=BUDGET,sub=SUB,n=506,dual=[k for k,t in plan.items() if t.y],support="Eight normal references.",
         report="Mean of standardized layer and view scores. Final view B12 peaks and 3x3 excess centroids."))


if __name__=="__main__":
    main()
