"""DINO26a. Is the missing review accuracy recoverable from the peak's neighbors?

A location moves within its original patch on a 15-fold finer lattice.
No reported area, original alarm or original request policy changes.
An arm using an extra high read is explicitly charged for that read.
"""
import numpy as np
from common import OUT,expired,save,parent_file
from contrast.score import P
from evidence.verify import groups,mask_pixels
from mapfusion.area import covered
from mapfusion.pair import source,resize
from scorecard import read,parents,table,metric,dump_metrics
from smalltower.pairs import cutoff_law,gate

SUB=15
AREA=(512,2048)


def displacement(z,ix):
    n=z.shape[-1]
    y,x=np.divmod(ix,n)
    v=np.arange(-1,2)
    a,b=np.meshgrid(v,v,indexing="ij")
    grid=np.stack((a,b),axis=-1).reshape(9,2)
    yy=y[:,:,None]+grid[:,0]
    xx=x[:,:,None]+grid[:,1]
    val=z[np.arange(len(z))[:,None,None],yy.clip(0,n-1),xx.clip(0,n-1)]
    c=val[:,:,4:5]
    out={"zero":np.zeros((*ix.shape,2))}
    left=val[:,:,[1,3]]
    right=val[:,:,[7,5]]
    local=(c>=left)&(c>=right)
    out["quadratic"]=np.where(local,.5*(right-left)/np.maximum(2*c-left-right,1.e-12),0.)
    for tag,t in (("cool",.25),("warm",1.)):
        wt=np.exp((val-val.max(-1,keepdims=True))/t)
        out[tag]=(wt@grid)/wt.sum(-1,keepdims=True)
    floor=np.median(val,axis=-1,keepdims=True)
    wt=np.maximum(val-floor,0)
    out["median"]=(wt@grid)/np.maximum(wt.sum(-1,keepdims=True),1.e-12)
    for name,s in out.items():
        yield name,np.rint(SUB*s.clip(-.5,.5)).astype(int).clip(-SUB//2+1,SUB//2)


def move(ix,n,s):
    p=n*SUB
    y,x=np.divmod(ix,n)
    newy=y*SUB+SUB//2+s[...,0]
    newx=x*SUB+SUB//2+s[...,1]
    assert np.array_equal(newy//SUB,y) and np.array_equal(newx//SUB,x)
    return newy*p+newx


def make(z,ix,count):
    n=z.shape[-1]
    for key,offset in displacement(z,ix):
        yield key,"own",move(ix,n,offset)
        if key=="zero":
            continue
        yield key,"away",move(ix,n,-offset)
        # Permute shifts over every dev ID, ignoring all development labels.
        other=offset.copy()
        other[16:count]=np.roll(offset[16:count],1,axis=0)
        yield key,"offset",move(ix,n,other)


def audit(job,prior,curve,p,low,high):
    rows,h,g,refs=groups(p)
    ids=[r["id"] for r in rows+h]
    a,x,first=source(curve,p,low,ids,refs,"g2")
    b,y,last=source(curve,p,high,ids,refs,"far32")
    n=high//14
    assert ids==read(job,p+".json")["ids"]==read(prior,p+".json")["ids"]
    with np.load(parent_file(job,p+".npz")) as art:
        assert np.array_equal(x,art["x"]) and np.array_equal(last,art["high.pos"])
        s=art["mean.bound.s"]
        tiny=art["tiny"]
        fused=art["shape50.pos"]
    maps={"first":(a,first),"high":(b,last),"shape50":((resize(a,n,"near")+b)*.5,fused)}
    candidates={}
    raw={}
    for k,(z,ix) in maps.items():
        candidates[k]={}
        for tag,variant,j in make(z,ix,len(rows)):
            candidates[k][tag,variant]=j
            raw[".".join([k,tag,variant,"ix"])]=j
    # Only now evaluate the fixed arrays against the original pixel support.
    truth=[]
    for i in tiny:
        r=rows[i]
        ny,nx=mask_pixels(r["mask_path"],r["mask_sha256"])
        truth.append(ny*1024+nx)
    sizes=np.array(list(map(len,truth)))
    assert np.array_equal(tiny,g["pos"][g["tiny"][g["pos"]]])
    with np.load(parent_file(prior,p+".npz")) as ref:
        assert np.array_equal(sizes,ref["pixels"])
        for k,(z,ix) in maps.items():
            expired()
            grid=z.shape[-1]*SUB
            cache={}
            for (tag,variant),j in candidates[k].items():
                vec=[]
                for i,(sel,m) in enumerate(zip(j[tiny],truth,strict=True)):
                    key=(i,tuple(sel))
                    if key not in cache:
                        cache[key]=covered(sel,grid,m,AREA)
                    vec.append(cache[key])
                v=np.array(vec)
                if tag=="zero":
                    assert np.array_equal(v,ref[k][:,[0,2]])
                raw[".".join([k,tag,variant])]=v
    out=[]
    cut,mass=cutoff_law(s[g["neg"]])
    cuts=np.r_[max(s[:16]),cut]
    active=gate(x[tiny],cuts[:,None],"r15")
    pos=s[tiny]>cuts[:,None]
    early=(x[tiny]-1.5>cuts[:,None])
    assert np.array_equal(early,(~active&pos))
    for loc in ("high","shape50"):
        low0=raw["first.zero.own"]
        high0=raw[loc+".zero.own"]
        for mode in ("stop","read","both","positive"):
            use=(active|early) if mode=="positive" else active
            for j,budget in enumerate(AREA):
                ref=np.where(use,high0[:,j],low0[:,j])
                base=np.where(active,high0[:,j],low0[:,j])
                mean=lambda v:(mass@v[1:]).mean()
                for tag,variant in candidates[loc]:
                    suffix=tag+"."+variant
                    low1=raw["first."+suffix] if mode in ("stop","both") else low0
                    high1=raw[loc+"."+suffix] if mode in ("read","both","positive") else high0
                    a1=np.where(use,high1[:,j],low1[:,j])
                    hit=pos&(a1>0)
                    half=pos&(2*a1>=sizes)
                    cov=pos*a1/sizes
                    arm=f"{loc}.{mode}.{suffix}.a{budget}"
                    d=dict(arm=arm,report=loc,mode=mode,move=tag,control=variant,area=budget,product=p,
                        micro=pos[0].sum(),stop=(early[0]).sum(),called=(active[0]&pos[0]).sum(),
                        joint=hit[0].sum(),half=half[0].sum(),
                        early_hit=(early[0]&hit[0]).sum(),early_half=(early[0]&half[0]).sum(),
                        m14_hit=mean(hit),m14_half=mean(half),m14_cover=mean(cov))
                    for pre,r in (("direct",ref),("total",base)):
                        oldhit=pos&(r>0)
                        oldhalf=pos&(2*r>=sizes)
                        d.update({pre+"_up":(hit[0]&~oldhit[0]).sum(),pre+"_down":(~hit[0]&oldhit[0]).sum(),
                            pre+"_half_up":(half[0]&~oldhalf[0]).sum(),pre+"_half_down":(~half[0]&oldhalf[0]).sum(),
                            "m14_"+pre+"_hit":mean(hit)-mean(oldhit),
                            "m14_"+pre+"_half":mean(half)-mean(oldhalf),
                            "m14_"+pre+"_cover":mean(cov)-mean(pos*r/sizes)})
                    out.append(d)
    np.savez_compressed(OUT/(p+".npz"),**raw)
    save(p+".json",dict(ids=ids,tiny=tiny.tolist()))
    return out


def aggregate(by):
    out=[]
    keys=("arm","report","mode","move","control","area")
    for arm in dict.fromkeys(r["arm"] for r in by):
        a=[r for r in by if r["arm"]==arm]
        assert [r["product"] for r in a]==list(P)
        d={k:a[0][k] for k in keys}
        for k in a[0]:
            if k in (*keys,"product"):
                continue
            v=np.array([r[k] for r in a])
            d[k]=v.mean() if k.startswith("m14") else v.sum()
            if k=="m14_direct_cover":
                d.update(better=(v>1.e-12).sum(),worse=(v< -1.e-12).sum(),loo_min=(v.sum()-v.max())/5)
        out.append(d)
    return out


def main():
    prior=parents()[0]
    job=read(prior)["source"]
    info=read(job)
    curve=read(read(read(info["source"])["source"])["curve"])
    by=[d for p in P for d in audit(job,prior,curve,p,info["low"],info["high"])]
    macro=aggregate(by)
    table("by.csv",by)
    table("macro.csv",macro)
    table("focus.csv",[r for r in by if r["area"]==2048 and r["control"]=="own" and r["report"]=="shape50"])
    dump_metrics([metric("DINO26a","six-dev",r["arm"],"m14_cover",r["m14_cover"],"ratio","macro.csv") for r in macro])
    save("summary.json",dict(source=job,review=prior,arms=len(macro),low=info["low"],high=info["high"],areas=AREA,sub=SUB,
        alerts="Frozen mean.bound. stop changes early reports, read changes requested high reports, both changes both.",
        positive="Also open all positive stops, change all high reports.",
        control="away negates displacement. offset uses next cyclic same-product dev source as a diagnostic null.",
        stats="direct vs zero of same policy. total vs zero of need. Hit, half and coverage all require alarm.",
        limits="3x3 high fields use dense distances. Extra work unmeasured. Shifts are subpatch locations, not changed inputs."))


if __name__=="__main__":
    main()
