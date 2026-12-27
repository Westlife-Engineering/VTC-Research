"""D55b3. Mechanisms for 'neither vs once' using maps and a fixed two-group intervention."""
from collections import defaultdict
import numpy as np
from common import expired,parent_file,save
from contrast.score import P
from continuity.cross import PATHS,masks
from continuity.matrix import OFFSET,triplets
from mapfusion.subpixel import SUB
from peakspace.peaks import select
from reexpand.dense import head,centers
from reexpand.robust import block,quality_at,chances
from reservoir.guard import targets
from reviewpath.cpu import Review
from scorecard import parents,read,table,metric,dump_metrics
from subpatch.online import neighborhoods


Y,X=np.divmod(np.arange(3136),56)
CELL=Y//2*28+X//2
I,J=np.divmod(np.arange(784),28)


def subsets(rank,tiny,pos,truth):
    n=len(rank)
    ix=np.arange(n)
    top=rank[:,0]
    anchor=np.zeros((n,784),bool)
    anchor[ix,top]=True
    gt=anchor.copy()
    val=np.zeros((n,6))
    a,b=(masks("pairs")[k] for k in "AB")
    for i in np.flatnonzero(tiny):
        y,x=np.divmod(truth[i][0].astype(int),1024)
        u=(2*y+1)*56//2048
        v=(2*x+1)*56//2048
        g=(u//2)*28+v//2
        r=rank[i].argsort()[g]
        phase=2*((top[i]//28)%2)+top[i]%2
        val[i]=a[r].mean(),b[r].mean(),(r==0).mean(),(r==OFFSET).mean(),((r==0)&((u%2)*2+v%2==phase)).mean(),len(np.unique(g))
        gt[i]=False
        gt[i,g]=True
    u,v,t,c,sub,ncells=val.T
    one=np.maximum(u,v)>=.5
    groups=dict(tiny=tiny,normal=~pos,major=tiny&one,full=tiny&(np.maximum(u,v)==1),
            partial=tiny&one&(np.maximum(u,v)<1),highA=tiny&one&(u>=v),highB=tiny&one&(u<v),
            anchor=tiny&(t>=.5),anchor_full=tiny&(t==1),anchor_less=tiny&(t<.5),
            anchor_miss=tiny&(t==0),phase_hit=tiny&(sub>=.5),phase_other=tiny&(t>=.5)&(sub<.5),
            compensation=tiny&(c>0),no_comp=tiny&(c==0))
    return groups,gt,anchor,val


def zones(area):
    near=np.zeros_like(area)
    for i,v in enumerate(area):
        ids=np.flatnonzero(v)
        near[i]=((np.abs(I[ids,None]-I)<=1)&(np.abs(J[ids,None]-J)<=1)).any(0)
    return area[:,CELL],near[:,CELL]


def region(m,ix,where):
    area,around=where
    top=np.where(area,m,-np.inf).argmax(1)
    out=np.where(~area,m,-np.inf).argmax(1)
    j=np.arange(len(m))
    loc=m[j,top]
    rival=m[j,out]
    flag=area[j,ix[:,0]]
    assert np.array_equal(flag,(loc>rival)|((loc==rival)&(top<out)))
    far=np.where(~around,m,-np.inf).max(1)
    return dict(local=loc,rival=rival,far=far,win=flag.astype(float),either=area[j[:,None],ix].any(1).astype(float),
                gap=loc-rival,index=top,rival_index=out)


def values(z,k,model,sel,truth,tiny,engine,cache,location,group):
    s,ix,t,pt,m,near=[z[k+"."+name] for name in ("s","ix","third","point","map","near")]
    loc=select(m,56,"far32")
    np.testing.assert_array_equal(loc.positions,ix)
    np.testing.assert_array_equal(loc.score,s)
    np.testing.assert_array_equal(near,m[np.arange(len(s))[:,None,None],neighborhoods(56)[ix]])
    np.testing.assert_array_equal(pt,centers((near.astype(float)-s[:16].mean())/s[:16].std(),ix,t,56,model))
    quality,_=quality_at(truth,pt[sel],56*SUB,tiny,engine,cache)
    x=s[sel]
    raw=m[sel].astype(float)
    peak=ix[sel]
    w=chances(x,s[-56:],30,2)
    temp=x>s[:16].max()
    out=dict(score=x,pure=quality[:,1,1],cover=quality[:,1,2],R30=w,joint=w*quality[:,1,1],
             T=temp.astype(float),Tjoint=temp*quality[:,1,1],mean_map=raw.mean(1).astype(float),
             peak=raw.max(1).astype(float),cut=np.full_like(x,s[:16].max()),s_pool=s[-56:])
    for name,zone in (("gt",location),("top",group)):
        out.update({name+"_"+k:v for k,v in region(raw,peak,zone).items()})
    return out


def wins(a,b,p):
    x=a[p+"_local"]
    y=b[p+"_rival"]
    return ((x>y)|((x==y)&(a[p+"_index"]<b[p+"_rival_index"]))).astype(float)


def decompose(a,b):
    # Neither minus one. First peak and R30 alarm switches are separate diagnostics.
    d={}
    for p in ("gt","top"):
        x=a[p+"_win"]
        y=b[p+"_win"]
        h=wins(a,b,p)
        g=wins(b,a,p)
        d[p+"_own"]=(x-y+h-g)/2
        d[p+"_competition"]=(x-y-h+g)/2
        np.testing.assert_array_equal(x-y,d[p+"_own"]+d[p+"_competition"])
    x=a["R30"]
    y=b["R30"]
    h=chances(a["score"],b["s_pool"],30,2)
    g=chances(b["score"],a["s_pool"],30,2)
    d["alarm_score"]=(x-y+h-g)/2
    d["alarm_cut"]=(x-y-h+g)/2
    d["joint_location"]=(a["pure"]-b["pure"])*(x+y)/2
    d["joint_score"]=d["alarm_score"]*(a["pure"]+b["pure"])/2
    d["joint_cut"]=d["alarm_cut"]*(a["pure"]+b["pure"])/2
    np.testing.assert_allclose(a["joint"]-b["joint"],d["joint_location"]+d["joint_score"]+d["joint_cut"],atol=1.e-11)
    return d


def summaries(data,mirror):
    # Routes AA AB BA BB in that order. A is either the anchor or the majority (diagnostic).
    fields=[k for k in data[0] if k!="s_pool" and not k.endswith("_index")]
    def oriented(d):
        return {k:np.where(mirror,d[3-i][k],d[i][k]) for k in fields}
    base={}
    for i,tag in enumerate(("both","early","late","none")):
        base[tag]=oriented(data)
    delta={}
    for k in fields:
        delta[k]=base["none"][k]-(base["early"][k]+base["late"][k])/2
    # A piecewise orientation must not recalibrate the thresholds after observing labels.
    parts=[]
    for side in (0,3):
        parts.extend(decompose(data[side],data[idx]) for idx in (1,2))
    for k in parts[0]:
        delta[k]=np.where(mirror,(parts[0][k]+parts[1][k])/2,(parts[2][k]+parts[3][k])/2)
    return base,delta


def subtotal(regions,selected,info):
    return dict(**info,n=selected.sum(),**{k:np.sum(v[selected],dtype=float) for k,v in regions.items()})


def average(rows):
    return {k:np.mean([d[k] for d in rows],axis=0) for k in rows[0]}


def product(p,a,b,prior,engine):
    cfg=read(prior)
    rows,h,g,meta=block(cfg["control"],p)
    sel=slice(16,len(rows))
    tiny=np.asarray([r["tiny"] for r in rows[sel]],bool)
    pos=np.asarray([r["label"] for r in rows[sel]],bool)
    truth=targets(rows[sel])
    model=head(cfg["fit"],p)
    cache={};items={};summary=[];diff=[];membership=[];ratios=[]
    with np.load(parent_file(a,p+".npz")) as z,np.load(parent_file(b,p+".npz")) as y:
        assert read(a,p+".json")==read(b,p+".json")==dict(meta,observed=meta["ids"]+meta["rest"])
        np.testing.assert_array_equal(z["rank"],y["rank"])
        rank=z["rank"][sel].astype(int)
        groups,gt,anchor,val=subsets(rank,tiny,pos,truth)
        for i in np.flatnonzero(tiny):
            membership.append(dict(product=p,id=rows[i+16]["id"],A=val[i,0],B=val[i,1],top=val[i,2],comp=val[i,3],
                      phase=val[i,4],touch=val[i,5]))
        location,unit=zones(gt),zones(anchor)
        for src,kind in ((z,"all"),(y,"anchor")):
            for path in triplets(kind):
                expired()
                k=".".join(path)
                if path in items:
                    for field in ("map","ix","s","point"):
                        np.testing.assert_array_equal(z[k+"."+field],y[k+"."+field])
                    continue
                items[path]=values(src,k,model,sel,truth,tiny,engine,cache,location,unit)
    for mode in ("majority","all","top","rest"):
        sets={}
        for j in PATHS:
            seq=[]
            for i in PATHS:
                arm=dict(majority=(i,i,j),all=(i,i,j),top=(i,j,"AA"),rest=(j,i,"AA"))[mode]
                seq.append(items[arm])
            reverse=val[:,1]>val[:,0] if mode=="majority" else np.zeros(len(val),bool)
            sets[j]=summaries(seq,reverse)
        avgs={tag:average([v[0][tag] for v in sets.values()]) for tag in sets["AA"][0]}
        deltas=average([v[1] for v in sets.values()])
        sets["avg"]=avgs,deltas
        for fixed,(base,d) in sets.items():
            for name,q in groups.items():
                if mode=="majority" and name=="normal":
                    continue
                if fixed!="avg" and name not in ("tiny","major","anchor","normal","full"):
                    continue
                if not q.any():
                    continue
                info=dict(product=p,mode=mode,fixed=fixed,group=name)
                for tag,m in base.items():
                    summary.append(subtotal(m,q,dict(info,path=tag)))
                diff.append(subtotal(d,q,info))
    for orient in ("majority","all"):
        flip=val[:,1]>val[:,0] if orient=="majority" else np.zeros(len(val),bool)
        parts=[]
        for end in ("AA","BB"):
            for once in ("AB","BA"):
                ll=items[end,end,"AA"]
                rr=items[once,once,"AA"]
                lr=items[end,once,"AA"]
                rl=items[once,end,"AA"]
                fields=[k for k in ll if k!="s_pool" and not k.endswith("_index")]
                d={k:ll[k]-rr[k] for k in fields}
                for k in fields:
                    d[k+"_anchor"]=(d[k]+lr[k]-rl[k])/2
                    d[k+"_others"]=(d[k]-lr[k]+rl[k])/2
                    np.testing.assert_allclose(d[k],d[k+"_anchor"]+d[k+"_others"],atol=2e-7)
                parts.append(d)
        change={k:np.where(flip,(parts[0][k]+parts[1][k])/2,(parts[2][k]+parts[3][k])/2) for k in parts[0]}
        for name,q in groups.items():
            if (name=="normal" and orient=="majority") or not q.any():
                continue
            ratios.append(subtotal(change,q,dict(product=p,mode=orient,group=name)))
    print(p,len(summary),len(membership),flush=True)
    return summary,diff,membership,ratios


def combine(rows):
    info=defaultdict(list)
    keys=[k for k in ("mode","fixed","group","path") if k in rows[0]]
    for d in rows:
        info[tuple(d[k] for k in keys)].append(d)
    out=[]
    for names,data in info.items():
        row=dict(zip(keys,names,strict=True))
        row["products"]=len(data)
        n=sum(d["n"] for d in data)
        row["n"]=n
        for k in data[0]:
            if k in keys or k in ("product","n"):
                continue
            v=sum(d[k] for d in data)
            metric_name=k.removesuffix("_anchor").removesuffix("_others")
            row[k]=v/n if metric_name in ("score","peak","mean_map","cut") or metric_name.endswith(("_local","_rival","_far","_gap")) else v
        out.append(row)
    return out


def main():
    a,b,prior,score=parents()[:4]
    assert read(a)["mode"]=="all" and read(b)["mode"]=="anchor"
    assert read(a)["source"]==read(b)["source"]==prior and prior in read(score)["jobs"]
    engine=Review()
    raw=[product(p,a,b,prior,engine) for p in P]
    by,diff,ids,ratios=([r for d in raw for r in d[i]] for i in range(4))
    levels=combine(by)
    changes=combine(diff)
    for f,d in dict(products=by,pieces=diff,levels=levels,changes=changes,membership=ids,attribution=combine(ratios),attrib_by=ratios).items():
        table(f+".csv",d)
    import csv
    with parent_file(score,"exposure.csv").open() as file:
        before=next(r for r in csv.DictReader(file) if r["rep"]=="phase" and r["mode"]=="pairs" and r["group"]=="one")
    for r in levels:
        if r["mode"]=="majority" and r["fixed"]=="avg" and r["group"]=="major":
            prefix={"both":"bothSeg","none":"noneSeg"}.get(r["path"],r["path"])
            assert r["n"]==int(before["n"])
            np.testing.assert_allclose([r["joint"],r["pure"],r["R30"]],
                      [float(before[prefix+"_"+k]) for k in ("joint","pure","alarm")],atol=1.e-10,rtol=0)
    dump_metrics([metric("DINO55b3","six-dev",r["mode"],"none_minus_once",r["joint"],"items","changes.csv")
                  for r in changes if r["group"]=="tiny" and r["fixed"]=="avg"])
    save("summary.json",dict(jobs=[a,b],rep="phase",prior=prior,engine=engine.meta,n=len(ids),
        orientation="A unless majority, per-arm thresholds. In non-tiny controls gt aliases the rank1 anchor.",
        cut="T16 max",change="neither minus (early plus late)/2; average over 4 fixed paths."))


if __name__=="__main__":
    main()
