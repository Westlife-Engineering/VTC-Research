"""C17c. Matched alerts under a shared random set of normal items."""
from math import comb
import numpy as np
from common import OUT,expired,parent_file,save
from evidence.verify import groups,mask_pixels
from scorecard import parents,read,table
from smalltower.pairs import cutoff_law,gate
from mapfusion.subpixel import SUB
from mapfusion.area import covered
from semanticpair.fair_position import FIX,METHODS,P


def joint(x,y,m=14):
    """Exact mass of a pair of maximum ranks for the same normal subset."""
    n=len(x)
    assert len(y)==n>=m>0
    a=np.argsort(np.argsort(x,kind="stable"))
    b=np.argsort(np.argsort(y,kind="stable"))
    z=np.zeros((n,n),int)
    z[a,b]=1
    count=z.cumsum(0).cumsum(1)
    # Subtract integer counts before casting; Python integers avoid overflow.
    cdf=np.array([comb(i,m) for i in range(n+1)],dtype=object)[count]
    diff=np.diff(np.diff(np.pad(cdf,((1,0),(1,0))),axis=0),axis=1)
    assert np.min(diff)>=0 and diff.sum()==comb(n,m)
    assert not np.any(diff[:m-1]) and not np.any(diff[:,:m-1])
    return np.asarray(diff[m-1:,m-1:]/comb(n,m),float)


def plans():
    for name in FIX:
        for method in METHODS:
            if name==FIX[0] and method.endswith("R"):
                continue
            yield name,method,"all"
            if method!="old":
                yield name,method,"conf"
    for method in METHODS:
        if not method.endswith("R"):
            yield "need",method,"early"
        if method!="old":
            yield "need",method,"all"
    yield "wide","old","early"


def masks(rows,loc,tiny):
    memo={}
    truth=[]
    for i in tiny:
        r=rows[i+16]
        y,x=mask_pixels(r["mask_path"],r["mask_sha256"])
        truth.append(y*1024+x)
    sizes=np.array(list(map(len,truth)))
    values={}
    for name in (*FIX,"shape50"):
        n=(56 if name=="shape50" else int(name[:3])//14)*SUB
        for method in METHODS:
            vals=[]
            for j,pair in enumerate(loc[name+"."+method][tiny]):
                key=(j,n,*pair)
                if key not in memo:
                    memo[key]=covered(pair,n,truth[j],(512,2048))
                vals.append(memo[key])
            values[name,method]=np.stack(vals)/sizes[:,None]
    return values


def product(p,job,cfg):
    rows=groups(p)[0]
    dev=rows[16:]
    with np.load(parent_file(job,p+".npz")) as f:
        assert f["ids"].tolist()==[r["id"] for r in dev]
        loc={k:f[k] for k in f}
    tiny=np.array([i for i,r in enumerate(dev) if r["label"] and r["tiny"]])
    neg=np.array([i for i,r in enumerate(dev) if not r["label"]])
    values=masks(rows,loc,tiny)
    with np.load(parent_file(read(cfg["job"])["fixed"],p+".npz")) as f:
        scores={name:f[name+".score"][:len(rows)] for name in (*FIX,"mean")}
    first=scores[FIX[0]][16:]
    stats=[];pairs=[];details={}
    outputs={}
    for name,method,mode in plans():
        arm=f"{name}.{method}.{mode}"
        fixed=name in FIX
        key=name if fixed else "mean"
        s=scores[key]
        cut,mass=cutoff_law(s[16:][neg])
        t=np.r_[max(s[:16]),cut][:,None]
        alarm=s[16:]>t
        if fixed:
            call=np.zeros_like(alarm)
            change=(s[16:]-1.5>t) if mode=="conf" else alarm
            val=np.where(change[:,tiny,None],values[name,method],values[name,"old"])
        else:
            call=gate(first,t,"r15")
            if name=="wide":
                call|=(first-1.5>t)&loc["280b12.far"]
            high=method if mode=="all" else "old"
            val=np.where(call[:,tiny,None],values["shape50",high],values[FIX[0],method])
        alert=alarm[:,tiny]
        use=val*alert[:,:,None]
        good=use[:,:,1]>=.5
        base=values[name,"old"] if fixed else np.where(call[:,tiny,None],values["shape50","old"],values[FIX[0],"old"])
        old=base[0] if not fixed else base
        prior=alert[0]&(old[:,1]>=.5)
        row=dict(product=p,arm=arm,n=len(tiny),fp=alarm[0,neg].sum(),calls=call[0].sum(),
                 alert=alert[0].sum(),hit=(use[0,:,1]>0).sum(),half=good[0].sum(),half512=(use[0,:,0]>=.5).sum(),
                 cover=use[0,:,1].mean(),gain=(good[0]&~prior).sum(),loss=(~good[0]&prior).sum(),
                 m14=mass@good[1:].mean(1),m14_cover=mass@use[1:,:,1].mean(1),m14_alert=mass@alert[1:].mean(1))
        stats.append(row)
        outputs[arm]=(key,alert,good,mass)
        details[arm]=use
    law={}
    for ref in ("need.mix.early","need.top.early","need.mix.all","wide.old.early","588b12f.old.all"):
        r,b,h,tau=outputs[ref]
        for arm,(k,a,g,pi) in outputs.items():
            if (k,r) not in law:
                law[k,r]=joint(scores[k][16:][neg],scores[r][16:][neg])
            prob=law[k,r]
            np.testing.assert_allclose(prob.sum(0),tau,atol=1.e-14,rtol=0)
            np.testing.assert_allclose(prob.sum(1),pi,atol=1.e-14,rtol=0)
            def both(u,v):
                return np.sum((u[1:].T@prob)*v[1:].T)/len(tiny)
            common=a[0]&b[0]
            diff=g[0].astype(int)-h[0]
            own=g[0]&~b[0]
            other=h[0]&~a[0]
            assert diff.sum()==diff[common].sum()+own.sum()-other.sum()
            cg=both(g,b);ch=both(a,h)
            pairs.append(dict(product=p,arm=arm,ref=ref,n=len(tiny),common=common.sum(),
                   up=((diff>0)&common).sum(),down=((diff<0)&common).sum(),
                   solo=own.sum(),ref_solo=other.sum(),net=diff.sum(),m14_common=both(a,b),
                   m14_shared_delta=cg-ch,m14_solo=pi@g[1:].mean(1)-cg,m14_ref_solo=tau@h[1:].mean(1)-ch,
                   m14_delta=pi@g[1:].mean(1)-tau@h[1:].mean(1)))
    np.savez_compressed(OUT/(p+".npz"),tiny=tiny,**details)
    return stats,pairs


def combine(records):
    result={}
    for r in records:
        k=(r["arm"],r.get("ref",""))
        v=result.setdefault(k,{x:r[x] for x in ("arm","ref") if x in r})
        for name,val in r.items():
            if name in ("arm","ref","product"):
                continue
            if name.startswith("m14"):
                val=val/len(P)
            if name=="cover":
                val=val*r["n"]/213
            v[name]=v.get(name,0)+val
    assert all(v["n"]==213 for v in result.values())
    return list(result.values())


def main():
    job=parents()[0]
    cfg=read(job)
    rows=[];pairs=[]
    for p in P:
        expired()
        a,b=product(p,job,cfg)
        rows+=a;pairs+=b
        print(p,len(rows),flush=True)
    summary=combine(rows)
    compare=combine(pairs)
    for v in summary:
        print(v["arm"],v["half"],v["gain"],v["loss"],round(v["cover"],4),round(v["m14"],4),flush=True)
    for k,v in {"need.old.early":98,"need.mix.early":111,"need.top.early":109,"need.ray.early":108,
             "588b12.old.all":107,"588b12f.old.all":108,"wide.old.early":112}.items():
        assert next(r["half"] for r in summary if r["arm"]==k)==v
    for name,items in (("by",rows),("paired",pairs),("summary",summary),("compare",compare)):
        table(name+".csv",items)
    save("summary.json",dict(source=job,arms=len(summary),n=506,tiny=213,views=cfg["views"]))
if __name__=="__main__":
    main()
