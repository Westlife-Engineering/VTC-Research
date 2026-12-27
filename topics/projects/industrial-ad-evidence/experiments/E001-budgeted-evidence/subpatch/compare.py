"""DINO26b5. Match center estimators across fixed and dynamic outputs."""
import numpy as np
from common import OUT,expired,parent_file,save
from contrast.score import P
from evidence.verify import groups,mask_pixels
from mapfusion.subpixel import move,SUB
from mapfusion.area import covered
from scorecard import read,parents,table,metric,dump_metrics
from smalltower.pairs import gate,cutoff_law
from subpatch.features import quantize
from subpatch.fixed import BUDGET
from subpatch.transfer import fetch

METHODS=("zero","median","HR","VH","VHR","away")
MODELS={"HR":slice(384,None),"VH":slice(None,406),"VHR":slice(None)}


def predict(job,p,fit,fixed):
    cfg=read(job)
    assert cfg["product"]==p and cfg["fixed"]==fixed
    with np.load(parent_file(fixed,p+".npz")) as f:
        archive={k:f[k] for k in f.files}
    with np.load(parent_file(fit,p+".models.npz")) as f:
        params={k:f[k] for k in f.files}
    with np.load(parent_file(fit,p+".pred.npz")) as f:
        low={name:f[name+".ix"] for name in METHODS}
    results={}
    with np.load(parent_file(job,p+".npz")) as f:
        for tag in cfg["views"]:
            n=int(tag[:3])//14 if tag[0].isdigit() else 56
            ids=fetch(archive,tag,n)
            q=f[tag+".features"].reshape(-1,410)
            assert np.isfinite(q).all()
            z={k:archive[tag+"."+k+".ix"] for k in ("zero","median")}
            for name,ix in MODELS.items():
                delta=q[:,ix]@params[name+".weight"]+params[name+".bias"]
                offset=quantize(delta.reshape(-1,2,2))
                z[name]=move(ids,n,offset)
            np.testing.assert_array_equal(z["VHR"],f[tag+".joined.near.ix"])
            z["away"]=move(ids,n,-offset)
            if tag=="280b12":
                for name in z:
                    np.testing.assert_array_equal(z[name],low[name])
            for name,j in z.items():
                results[tag+"."+name+".ix"]=j
    np.savez_compressed(OUT/(p+".loc.npz"),**results)
    return archive,results


def coverage(job,p,archive,results,rows):
    tiny=archive["tiny"]
    masks=[]
    for i in tiny:
        y,x=mask_pixels(rows[i]["mask_path"],rows[i]["mask_sha256"])
        masks.append(1024*y+x)
    np.testing.assert_array_equal(archive["sizes"],list(map(len,masks)))
    out={}
    for tag in read(job)["views"]:
        expired()
        n=int(tag[:3])//14 if tag[0].isdigit() else 56
        cache={}
        for method in METHODS:
            key=tag+"."+method
            loc=results[key+".ix"]
            c=[]
            for j,ix in enumerate(loc[tiny]):
                t=j,*ix
                if t not in cache:
                    cache[t]=covered(ix,n*SUB,masks[j],BUDGET)
                c.append(cache[t])
            out[key]=np.stack(c)
            if method in ("median","zero"):
                np.testing.assert_array_equal(out[key],archive[key+".area"])
    np.savez_compressed(OUT/(p+".areas.npz"),**out)
    return out


def evaluate(job,p,fit,fixed):
    archive,loc=predict(job,p,fit,fixed)
    rows,h,g,_=groups(p)
    assert read(job)["ids"]==[r["id"] for r in rows+h]
    area=coverage(job,p,archive,loc,rows)
    tiny=archive["tiny"]
    sizes=archive["sizes"]
    dev=np.arange(16,len(rows))
    base=archive["280b12.score"]
    stats=[]
    for tag in read(job)["views"]:
        dyn=tag.startswith("shape")
        s=archive["mean.score"] if dyn else archive[tag+".score"]
        cm,mass=cutoff_law(s[g["neg"]])
        cuts=np.r_[max(s[:16]),cm]
        alert=s[tiny]>cuts[:,None]
        for mode in (("need","positive") if dyn else ("fixed",)):
            if dyn:
                call=gate(base,cuts[:,None],"r15")
                if mode=="positive":
                    call|=base-1.5>cuts[:,None]
            else:
                call=np.zeros((len(cuts),len(s)),bool)
            head="280b12" if dyn else tag
            for first in METHODS:
                for second in ((first,"median") if dyn and first not in ("median","zero","away") else (first,)):
                    for j,size in enumerate(BUDGET):
                        key=".".join([tag,mode,first,second,str(size)])
                        actual=lambda a,b:np.where(call[:,tiny],area[tag+"."+b][:,j],area[head+"."+a][:,j])
                        val=actual(first,second)
                        med=actual("median","median")
                        joint=alert&(val>0)
                        half=alert&(val*2>=sizes)
                        prev=alert&(med*2>=sizes)
                        old=alert&(med>0)
                        ew=lambda v:(mass@v[1:]).mean()
                        stats.append(dict(arm=key,product=p,view=tag,mode=mode,first=first,second=second,area=size,
                            n=len(tiny),alarm=alert[0].sum(),fp=(s[g["neg"]]>cuts[0]).sum(),calls=call[0,dev].sum(),
                            joint=joint[0].sum(),half=half[0].sum(),mass=(alert[0]*val[0]/sizes).sum(),
                            cover=(alert[0]*val[0]/sizes).mean(),up=(joint[0]&~old[0]).sum(),down=(old[0]&~joint[0]).sum(),
                            half_up=(half[0]&~prev[0]).sum(),half_down=(prev[0]&~half[0]).sum(),
                            m14_hit=ew(joint),m14_half=ew(half),m14_cover=ew(alert*val/sizes),
                            diff=ew(alert*(val-med)/sizes)))
    save(p+".json",dict(ids=read(job)["ids"],source=job,views=read(job)["views"]))
    print(p,len(stats),flush=True)
    return stats


def combine(rows):
    fixed=("arm","view","mode","first","second","area")
    out=[]
    for arm in dict.fromkeys(r["arm"] for r in rows):
        select=[r for r in rows if r["arm"]==arm]
        assert [r["product"] for r in select]==list(P)
        d={k:select[0][k] for k in fixed}
        for k in select[0]:
            if k in (*fixed,"product"):
                continue
            v=np.array([r[k] for r in select])
            rate=k.startswith("m14") or k in ("cover","diff")
            d[k]=v.mean() if rate else v.sum()
            if k=="diff":
                d.update(positive=(v>1.e-12).sum(),negative=(v< -1.e-12).sum(),
                         loo_min=(v.sum()-v.max())/5,loo_max=(v.sum()-v.min())/5)
        d["pooled"]=d["mass"]/d["n"]
        out.append(d)
    return out


def main():
    fit,*jobs=parents()[:7]
    index={read(r)["product"]:r for r in jobs}
    fixed=read(fit)["fixed"]
    assert sorted(index)==sorted(P)
    rows=[r for p in P for r in evaluate(index[p],p,fit,fixed)]
    macro=combine(rows)
    table("by.csv",rows)
    table("macro.csv",macro)
    focus=[r for r in rows if r["area"]==2048 and r["first"] in ("VHR","HR","VH") and r["first"]==r["second"]]
    table("focus.csv",focus)
    dump_metrics([metric("DINO26b5","six-dev",d["arm"],"m14_cover",d["m14_cover"],"ratio","macro.csv") for d in macro])
    save("summary.json",dict(fixed=fixed,fit=fit,index=index,methods=METHODS,arms=len(macro),
        note="Frozen 280 models for own scale and all other scales. 'first' applies only to uncalled items, 'second' to called.",
        diff="vs median on both passes at the same budget. Pooled micro, other fractions equal-product."))


if __name__=="__main__":
    main()
