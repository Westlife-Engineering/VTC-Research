"""DINO23a. Separate scoring, early positive stops, and reported positions.

Every m14 contribution is exact under a uniform subset of fourteen
development negatives within product. No coupling between two different
threshold distributions is needed. All positions precede the mask audit.
"""
import numpy as np
from common import OUT,expired,parent_file,save
from contrast.score import P
from evidence.verify import groups,mask_cells
from mapfusion.pair import source,resize
from mapfusion.translate import shifts
from peakspace.peaks import select,get
from scorecard import read,parents,table,metric,dump_metrics
from smalltower.pairs import summarize,gate,cutoff_law

TAGS=("mean","priority","high","shape25","shape50")
NAMES={"mean":"mean.late","priority":"priority.late","high":"high.late",
       "shape25":"shape25.same","shape50":"shape50.same"}


def center(ix,m,n):
    """Report the high cell containing each low center, raster ties to right/bottom."""
    y,x=np.divmod(ix,m)
    return ((2*y+1)*n//(2*m))*n+(2*x+1)*n//(2*m)


def effects(p,b,h,l,p0,b0,h0):
    # J = p*h + b*(l-h). p is alarm probability, b is the subset of
    # automatic positive stops. Split interactions equally.
    h,h0=h.astype(float),h0.astype(float)
    mid=.5*(h+h0)
    d={"score":(p-p0)*mid, "stop":(b-b0)*(l-mid), "report":(h-h0)*.5*(p+p0-b-b0)}
    j=(p-b)*h+b*l
    base=(p0-b0)*h0+b0*l
    np.testing.assert_allclose(sum(d.values()),j-base,atol=2.e-14,rtol=0.)
    return d,j


def batch(job,curve,p,low,high):
    rows,h,g,refs=groups(p)
    ids=[r["id"] for r in rows+h]
    assert ids==read(job,p+".json")["ids"]
    m,n=low//14,high//14
    a,x,first=source(curve,p,low,ids,refs,"g2")
    b,y,last=source(curve,p,high,ids,refs,"far32")
    q=resize(a,n,"near")
    scores={"mean":(x+y)/2,"priority":.25*x+.75*y,"high":y}
    locations={"high":last}
    check=0
    with np.load(parent_file(job,p+".npz")) as prev:
        for k,theta in (("shape25",.25),("shape50",.5)):
            for tag,dy,dx in list(shifts(n))[:16]:
                d=(theta*np.roll(q,(dy,dx),axis=(1,2))+(1-theta)*b)
                peaks=select(d.reshape(len(x),-1),n,"far32")
                loc=k if tag=="same" else k+"."+tag
                locations[loc]=peaks.positions
                scores[loc]=peaks.score
                assert np.array_equal(prev[k+"."+tag+".ix"],peaks.positions)
                assert np.array_equal(prev[k+"."+tag+".raw.score"],np.clip(peaks.score,x-1.5,x+1.5))
                check+=len(ids)
        assert np.array_equal(last,prev["mean.late.ix"])
        for k in TAGS[:3]:
            assert np.array_equal(prev[NAMES[k]+".raw.score"],np.clip(scores[k],x-1.5,x+1.5))
            check+=len(ids)
    tiny=g["pos"][g["tiny"][g["pos"]]]
    neg=g["neg"]
    dev=np.arange(16,len(rows))
    truth0,truth1=(mask_cells([rows[i] for i in tiny],j) for j in (m,n))
    head=(get(truth0,first[tiny]).sum(1)>0).astype(float)
    narrow=(get(truth1,center(first[tiny],m,n)).sum(1)>0).astype(float)
    assert (center(first[tiny],m,n)[:,0]!=center(first[tiny],m,n)[:,1]).all()
    hit={k:(get(truth1,v[tiny]).sum(1)>0).astype(float) for k,v in locations.items()}
    data={"x":x,"y":y,"tiny":tiny,"head":head,"narrow":narrow,"first":first}
    for k,v in locations.items():
        data[k+".pos"]=v
        data[k+".hit"]=hit[k]
    baselines={}
    out=[]
    for budget in ("bound","always"):
        for k,z in scores.items():
            expired()
            s=np.clip(z,x-1.5,x+1.5) if budget=="bound" else z
            stats,alert,_,pm=summarize(s,g,rows)
            t=stats["cut"]
            cut,mass=cutoff_law(s[neg])
            flag=alert[tiny].astype(float)
            if budget=="bound":
                call=gate(x,t,"r15")
                callm=gate(x[tiny],cut[:,None],"r15")
                early=(x[tiny]-1.5>t).astype(float)
                stopped=mass@(x[tiny]-1.5>cut[:,None])
                assert np.array_equal(alert,np.where(call,z,x)>t)
            else:
                call=np.ones(len(ids),bool)
                callm=np.ones((len(cut),len(tiny)),bool)
                early=stopped=np.zeros_like(pm)
            use=call[tiny]
            live=(s[tiny]>cut[:,None])
            np.testing.assert_allclose(mass@live,pm,atol=1.e-14)
            np.testing.assert_allclose(mass@(live&callm),pm-stopped,atol=1.e-14)
            tag=k+"."+budget
            for name,value in (("s",s),("call",call),("p",pm),("b",stopped),("alarm",alert)):
                data[tag+"."+name]=value
            if k=="mean":
                baselines[budget]=(pm,stopped,flag,early,alert,call)
            p0,b0,f0,e0,a0,c0=baselines[budget]
            own=k if k.startswith("shape") else "high"
            choices=("high","shape25","shape50") if k in TAGS else ("high",own)
            if k=="mean":
                choices=tuple(locations)
            for loc in choices:
                end=hit[loc]
                d,j=effects(pm,stopped,end,head,p0,b0,hit["high"])
                f,yfit=effects(flag,early,end,head,f0,e0,hit["high"])
                point=np.where(use,end,head)
                prev=np.where(c0[tiny],hit["high"],head)
                assert np.array_equal(yfit,flag*point)
                audit=mass@(live*np.where(callm,end,head))
                np.testing.assert_allclose(j,audit,atol=1.e-14)
                foot=mass@(live*np.where(callm,end,narrow))
                r=dict(arm=tag+"."+loc,budget=budget,score=k,report=loc,matched=int(loc==own),product=p,
                       **stats,calls=call[dev].sum(),normal_calls=call[neg].sum(),tiny_calls=use.sum(),
                       flips_up=(alert[tiny]&~a0[tiny]).sum(),flips_down=(~alert[tiny]&a0[tiny]).sum(),
                       fp_up=(alert[neg]&~a0[neg]).sum(),fp_down=(~alert[neg]&a0[neg]).sum(),
                       full_hit=end.sum(),hit=point.sum(),hit_up=((point>prev)).sum(),hit_down=((point<prev)).sum(),
                       alert_hit=yfit.sum(),gain=(yfit>prev*f0).sum(),loss=(yfit<prev*f0).sum(),
                       called_alarm=(use*flag).sum(),called_alarm_hit=(use*yfit).sum(),
                       m14_positive_stop=stopped.mean(),m14_hit=j.mean(),m14_equal=foot.mean(),m14_full=(pm*end).mean(),
                       **{"m14_"+u:v.mean() for u,v in d.items()},**{"count_"+u:v.sum() for u,v in f.items()})
                out.append(r)
    np.savez_compressed(OUT/(p+".npz"),**data)
    save(p+".json",dict(ids=ids,tiny=tiny.tolist(),checks=check))
    return out,check


def aggregate(by):
    fixed=("arm","budget","score","report","matched")
    macro=[]
    for key in dict.fromkeys(r["arm"] for r in by):
        a=[r for r in by if r["arm"]==key]
        assert [r["product"] for r in a]==list(P)
        d={k:a[0][k] for k in fixed}
        for k in a[0]:
            if k in (*fixed,"product","cut"):
                continue
            v=np.array([r[k] for r in a])
            d[k]=v.mean() if k.startswith("m14") or k in ("roc05","roc05_all","auc_all") else v.sum()
        macro.append(d)
    groups={}
    for row in macro:
        tag=row["arm"]
        for k,dy,dx in list(shifts(56))[1:16]:
            tag=tag.replace("."+k,".offset")
        groups.setdefault(tag,[]).append(row)
    compact=[]
    for tag,a in groups.items():
        assert len(a) in (1,15)
        c={k:(a[0][k].split(".")[0]+".offset" if k in ("score","report") and "." in a[0][k] else a[0][k])
           for k in fixed}
        c["arm"]=tag
        c.update({k:np.mean([r[k] for r in a]) if len(a)>1 else a[0][k] for k in a[0] if k not in fixed})
        c.update(variants=len(a),min_joint=min(r["m14_hit"] for r in a),max_joint=max(r["m14_hit"] for r in a))
        compact.append(c)
    return macro,compact


def main():
    job=parents()[0]
    info=read(job)
    curve=read(read(info["source"])["curve"])
    by=[]
    checked=0
    for p in P:
        out,count=batch(job,curve,p,info["low"],info["high"])
        by+=out
        checked+=count
    macro,compact=aggregate(by)
    table("by.csv",by)
    table("macro.csv",macro)
    table("compact.csv",compact)
    table("focus.csv",[r for r in by if r["score"] in TAGS and r["report"] in ("high","shape25","shape50")
                       and (r["matched"] or r["score"]=="mean")])
    dump_metrics([metric("DINO23a","six-dev",r["arm"],"m14_hit",r["m14_hit"],"ratio","compact.csv") for r in compact])
    save("summary.json",dict(source=job,low=info["low"],high=info["high"],checked=checked,arms=len(macro),
        factors="Exact symmetric differences vs mean/high of same budget. J=p*h+b*(l-h) where b=P(positive stop).",
        budget="bound: clip around x by 1.5 and request high only as needed. always: no clip, no early stops.",
        location="High only if requested. m14_equal projects stopped low centers onto high grid. m14_full forces high.",
        shift="15 nonzero quarter rolls of resized low grid, paired when shifted report matches shifted score.",
        caution="Report-only swaps leave score and all calls fixed. These are not necessarily score evidence."))


if __name__=="__main__":
    main()
