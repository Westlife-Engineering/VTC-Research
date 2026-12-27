"""DINO28b. How much normal support does the nearest patch have?

Witness ranking considers only the existing nearest patch within each
of eight workpieces. This is distinct from a weighted nearest neighbor
over *all* patches. The radius estimates see no training or query image.
"""
import numpy as np
from common import OUT,expired,parent_file,save,sha
from contrast.score import P
from evidence.policy import standard
from evidence.verify import groups,mask_pixels
from frontier.quality import measure,median,aggregate
from mapfusion.area import covered
from mapfusion.subpixel import SUB
from peakspace.peaks import select
from scorecard import read,parents,table,metric,dump_metrics
from subpatch.fixed import BUDGET


def calibrated(dist,where,leave):
    m=dist.shape[1]
    n=round(m**.5)
    assert n*n==m
    base=dist.min(2)
    yield "raw",base
    ordered=np.sort(dist,axis=-1)
    yield "second",ordered[:,:,1]
    yield "closest3",ordered[:,:,:3].mean(2)
    yield "median8",.5*(ordered[:,:,3]+ordered[:,:,4])
    yield "tilt",1.5*base-.5*ordered[:,:,1]
    idx=dist.argmin(2)
    take=lambda a:np.take_along_axis(a,idx[:,:,None],axis=-1)[:,:,0]
    for ref,prior in (("one",leave.min(2)),("middle",np.median(leave,axis=2))):
        u=float(np.median(prior))
        assert u>0
        for case,r in (("own",prior),("shift",np.roll(prior,n*(n//2),axis=1)),
                       ("exchange",np.roll(prior,1,axis=0))):
            at=r[np.arange(8),where]
            selected=take(at)
            label=ref+"."+case
            offset=at-u
            # Compute a post hoc adjustment with the original witness,
            # or let any of the eight witnesses explain the query.
            yield label+".post",base-.5*(selected-u)
            yield label+".min",np.min(dist-.5*offset,axis=2)
            factor=np.sqrt((2*u)/(u+np.maximum(at,0.)))
            yield label+".ratio",base*take(factor)
            yield label+".scaled",np.min(dist*factor,axis=2)
            if case=="own":
                yield label+".reverse",base+.5*(selected-u)
                yield label+".local",base-selected+u


def analyze(p,job,side,fixed,method=calibrated,rules=None):
    rows,h,g,refs=groups(p)
    ids=[r["id"] for r in rows+h]
    cfg=read(job,p+".json")
    assert cfg["ids"]==ids==read(fixed,p+".json")["ids"]
    assert cfg["refs"]==[r["id"] for r in refs]
    with np.load(parent_file(job,p+".npz")) as f:
        src={k:f[k] for k in ("dist","where","leave")}
    assert all(sha(a.tobytes())==cfg["digest"][k] for k,a in src.items())
    with np.load(parent_file(fixed,p+".npz")) as f:
        old={k:f[k] for k in f.files if k.startswith(str(side)) or k in ("tiny","sizes")}
    tiny,sizes=old["tiny"],old["sizes"]
    masks=[]
    for i in tiny:
        y,x=mask_pixels(rows[i]["mask_path"],rows[i]["mask_sha256"])
        masks.append(1024*y+x)
    n=side//14
    if rules is None:
        rules=("g2","far32") if side>=588 else ("g2",)
    data={};stats=[];cache={}
    for name,field in method(**src):
        expired()
        assert field.shape==(len(ids),n*n) and np.isfinite(field).all()
        for rule in rules:
            k=rule+"."+name
            peak=select(field,n,rule)
            s=standard(peak.score)
            x=(field.astype(float)-peak.score[:16].mean())/peak.score[:16].std()
            loc=median(x,peak.positions,n)
            counts=[]
            for j,pos in enumerate(loc[tiny]):
                key=j,*pos
                if key not in cache:
                    cache[key]=covered(pos,n*SUB,masks[j],BUDGET)
                counts.append(cache[key])
            area=np.stack(counts)
            if name=="raw":
                tag=str(side)+"b12"+("f" if rule=="far32" else "")
                np.testing.assert_array_equal(s,old[tag+".score"])
                np.testing.assert_array_equal(area,old[tag+".median.area"])
                np.testing.assert_array_equal(loc,old[tag+".median.ix"])
            data[k+".score"]=s
            data[k+".ix"]=peak.positions
            data[k+".center"]=loc
            data[k+".area"]=area
            score=measure(s,g,rows,tiny,sizes,area)
            ref=data[rule+".raw.score"]
            moved=np.any(peak.positions!=data[rule+".raw.ix"],axis=1)
            tag=s>max(s[:16])
            base=ref>max(ref[:16])
            score.update(peak_changes=moved[16:len(rows)].sum(),tiny_changes=moved[tiny].sum(),
                     gains=(tag[tiny]&~base[tiny]).sum(),loss=(~tag[tiny]&base[tiny]).sum(),
                     fp_up=(tag[g["neg"]]&~base[g["neg"]]).sum(),fp_down=(~tag[g["neg"]]&base[g["neg"]]).sum())
            stats.append(dict(arm=k,family=name,product=p,side=side,rule=rule,depth=12,shots=1,**score))
    np.savez_compressed(OUT/(p+".npz"),**data)
    save(p+".json",dict(ids=ids,refs=cfg["refs"],tiny=tiny.tolist(),sizes=sizes.tolist()))
    print(p,len(stats),len(cache),flush=True)
    return stats


def main():
    job,fixed=parents()[:2]
    side=read(job)["side"]
    by=[r for p in P for r in analyze(p,job,side,fixed)]
    stats=aggregate(by,dict.fromkeys(r["arm"] for r in by))
    for q in stats:
        for key in ("m14","m14_cover2048"):
            a=[r[key] for r in by if r["arm"]==q["arm"]]
            b=[r[key] for r in by if r["arm"]==q["rule"]+".raw"]
            d=np.subtract(a,b)
            q[key+"_diff"]=d.mean()
            q[key+"_up"]=(d>1.e-12).sum()
            q[key+"_down"]=(d< -1.e-12).sum()
            q[key+"_loo_diff"]=(d.sum()-d.max())/5
    table("by.csv",by)
    table("macro.csv",stats)
    dump_metrics([metric("DINO28b","six-dev",r["arm"],"m14",r["m14"],"ratio","macro.csv") for r in stats])
    save("summary.json",dict(job=job,fixed=fixed,side=side,arms=len(stats),budget=BUDGET,
         note="Witness per reference unadjusted. LOO minimum or median radius. 1/2 discount or moderated inverse square root.",
         controls="shift the radius raster vertically by half the image or move it to the next reference at equal positions."))


if __name__=="__main__":
    main()
