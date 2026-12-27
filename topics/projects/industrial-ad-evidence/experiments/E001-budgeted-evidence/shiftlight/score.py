"""D45. Independent product/light strata, scene-normalized counts and quota controls."""
from collections import defaultdict
import numpy as np
from common import expired,parent_file,save,sha
from crossdata.records import CATS,LOCK,V03,samples
from scorecard import parents,read,table
from shiftlight.plan import PLAN
from subpatch.stratify import signed_law

SERIES=("regular","shifted")
METHODS=("circle","inverse")
AMOUNT=("gate","regGate","reverseGate","quarter","bottom","regQuarter","regBudget","sameReverse")
PAIRS=(("gate","regGate"),("gate","hold_gate"),("gate","hold_regGate"),
       ("hold_gate","hold_regGate"),("regGate","hold_regGate"),("gate","regBudget"),
       ("gate","sameReverse"),("quarter","regQuarter"),("live392","live98"),
       ("gate","live98"),("gate","live392"),("gate","588"),("gate","b11"),("gate","b12"),
       ("live98","reverse98"),("live392","reverse392"),("live392","mean392"))


def auc(v,y,tiny):
    d=v[tiny,None]-v[~y]
    return np.mean((d>0)+.5*(d==0))


def lighting(d):
    for light in sorted(set(d["lights"])):
        ix=np.flatnonzero(d["lights"]==light)
        assert sorted(d["reg"][ix])==sorted(d["take"][:,0])
        yield light,ix


def gates(d):
    x=d["b3"].max(1)
    high=np.sort(x[:16])[-4]
    low=np.sort(x[:16])[3]
    v=x[16:]
    reg=d["reg"]
    tie=np.array([sha(("DINO45b/"+i).encode()) for i in d["ids"][reg]])
    live=v>high
    plans=dict(gate=live,regGate=live[reg],reverseGate=v<low)
    for light,ix in lighting(d):
        n=len(ix)
        for key,val,k in (("quarter",v,n//4),("bottom",-v,n//4),("regQuarter",v[reg],n//4),
                          ("regBudget",v,int(live[reg[ix]].sum())),
                          ("sameReverse",-v,int(live[ix].sum()))):
            order=np.lexsort((tie[ix],-val[ix]))
            plans.setdefault(key,np.zeros(len(v),bool))[ix[order[:k]]]=True
            assert plans[key][ix].sum()==k
    assert tuple(plans)==AMOUNT
    return plans,dict(high=high,low=low,fit_upgrade=(x[:16]>high).sum(),fit_reverse=(x[:16]<low).sum())


def endpoints(d,key,j):
    t=d[key+".score"][:16]
    margin=(d[key+".score"][16:]-t.max())/t.std()
    alarm=margin>0
    tiny=d["tiny"];y=d["y"]
    pix=d[key+".pixels"][:,j]
    cov=pix/np.maximum(1,d["size"])
    half=(cov[:,0]>=.5)&tiny
    return dict(score=margin,tp=alarm&y,fp=alarm&~y,micro=alarm&tiny,alarm=alarm,
        hit=(pix[:,0]>0)&tiny,pure=half,half=alarm&half,alert_hit=alarm&tiny&(pix[:,0]>0),
        cover=cov[:,0]*tiny,joint=cov[:,0]*tiny*alarm,reference_cover=cov[:,1]*tiny,
        all_half=alarm&(cov[:,0]>=.5),far=d[key+".far"]&tiny)


def per_light(p,d,plans,j,light,ix,pmfs):
    n=len(ix);r=d["reg"][ix]
    y=d["y"][ix];t=d["tiny"][ix]
    key=dict(product=p,shape=METHODS[j],light=light)
    info=dict(n=n,tiny=t.sum(),positive=y.sum(),normal=(~y).sum())
    raw={k:endpoints(d,k,j) for k in PLAN}
    total=[]
    for name in (*PLAN,*plans,"hold_gate","hold_regGate","reverse_gate"):
        static=name in PLAN
        if static:
            a=b=raw[name]
            full=np.full(len(d["reg"]),PLAN[name].k==392 and PLAN[name].begin>0)
        else:
            prefix="locked" if name.startswith("hold_") else "reverse" if name.startswith("reverse_") else "live"
            a,b=raw[prefix+"98"],raw[prefix+"392"]
            full=plans[name.split("_")[-1]]
            raw[name]={field:np.where(full,b[field],a[field]) for field in a}
        v=raw[name]
        take=full[ix]
        k=int(take.sum())
        unit=PLAN[name].depth_cost if static else PLAN["live98"].depth_cost
        cost=n*unit if static else n*unit+k*(PLAN["live392"].depth_cost-unit)
        active=v["alarm"][ix];prior=v["alarm"][r]
        z=dict(**key,arm=name,**info,selected=k,selected_neg=(take&~y).sum(),selected_tiny=(take&t).sum(),
            moved_up=(take&~full[r]).sum(),moved_down=(~take&full[r]).sum(),
            fp_up=(~prior&active&~y).sum(),fp_down=(prior&~active&~y).sum(),
            macro_auc=auc(v["score"][ix],y,t),macro_all=auc(v["score"][ix],y,y),tokens=cost)
        for field in v:
            if field=="score":
                continue
            z[field]=v[field][ix].sum()
            if field in ("micro","fp","tp","pure","half","cover","joint"):
                low=a[field][ix].astype(float)
                delta=b[field][ix]-low
                z["random_"+field]=low.sum()+k*delta.mean()
                z["adv_"+field]=z[field]-z["random_"+field]
                if field in ("half","pure","micro"):
                    z["up_"+field]=((delta>0)&take).sum()
                    z["down_"+field]=((delta<0)&take).sum()
                    z["best_"+field]=low.sum()+np.sort(delta)[::-1][:k].sum()
                    if light=="regular" and not static:
                        pmfs[j,name,field].append((signed_law(delta,k),int(low.sum())-k))
        total.append(z)
    contrast=[]
    for a,b in PAIRS:
        u=dict(**key,a=a,b=b)
        for field in ("half","pure","micro","fp","cover","joint"):
            x=raw[a][field][ix].astype(float)-raw[b][field][ix]
            u[field]=x.sum()
            if field in ("half","pure","micro","fp"):
                u[field+"_up"]=(x>0).sum()
                u[field+"_down"]=(x<0).sum()
        contrast.append(u)
    return total,contrast


def reduce(items,keys,quality):
    strata=defaultdict(list)
    for v in items:
        index={k:v[k] for k in keys}
        shifted=v["light"]!="regular"
        tag=dict(product=v["product"],condition=SERIES[int(shifted)],**index)
        strata[tuple(tag.items())].append(v)
    by=[];grouped=defaultdict(list)
    for key,rows in strata.items():
        tag=dict(key)
        z={k:np.mean([r[k] for r in rows]) for k in rows[0] if k not in (*tag,"light")}
        by.append(dict(**tag,**z))
        grouped[tuple((k,v) for k,v in key if k!="product")].append(z)
    out=[]
    for key,rows in grouped.items():
        assert len(rows)==4
        z={k:(np.mean if k.startswith("macro") else np.sum)([r[k] for r in rows]) for k in rows[0]}
        if quality:
            assert z["n"]==87 and z["normal"]==27 and z["tiny"]==35
            z["tokens"]/=87
            for field in ("cover","joint","reference_cover","random_cover","random_joint","adv_joint","adv_cover"):
                z[field]/=35
        else:
            z["cover"]/=35;z["joint"]/=35
        out.append(dict(key,**z))
    return by,out


def random_law(summary,pmfs):
    out=[]
    for (j,name,field),v in pmfs.items():
        assert len(v)==4
        pmf=np.ones(1)
        for dist,_ in v:
            pmf=np.convolve(pmf,dist)
        bins=np.arange(len(pmf))+sum(t[1] for t in v)
        row=next(r for r in summary if r["arm"]==name and r["shape"]==METHODS[j] and r["condition"]=="regular")
        expected=pmf@bins
        assert np.isclose(expected,row["random_"+field])
        obs=row[field]
        a,b=bins[np.searchsorted(pmf.cumsum(),[.05,.95])]
        out.append(dict(shape=METHODS[j],arm=name,field=field,observed=obs,expected=expected,q05=a,q95=b,
                        random_at_least=pmf[bins>=obs].sum()))
    return out


def load(job,p):
    with np.load(parent_file(job,p+".npz")) as f:
        d={k:f[k] for k in f.files}
    assert list(d["ids"])==[r["id"] for r in samples(p)[1][16:]]
    return d


def main():
    v03,job=parents()[:2]
    assert v03==V03 and read(job)["manifest"]==LOCK
    rows=[];diff=[];controls=[];pmfs=defaultdict(list)
    for p in CATS:
        expired()
        d=load(job,p)
        plans,design=gates(d)
        controls.append(dict(product=p,**design,**{k:float(d[k+".score"][:16].max()) for k in PLAN}))
        for j in range(2):
            for name,ix in lighting(d):
                a,b=per_light(p,d,plans,j,name,ix,pmfs)
                rows+=a
                diff+=b
    by,summary=reduce(rows,("shape","arm"),True)
    pair,overall=reduce(diff,("shape","a","b"),False)
    laws=random_law(summary,pmfs)
    for name,data in dict(gates=controls,lights=rows,by=by,summary=summary,contrast=overall,pair=pair,
                          laws=laws).items():
        table(name+".csv",data)
    save("summary.json",dict(manifest=LOCK,source=job,n=87,total=len(summary),controls=AMOUNT,
        random="Uniform within product and lighting. PMF for regular only.",
        counts="Per-light sums, mean per condition/product, total over products. Summary cover/joint per tiny scene."))


if __name__=="__main__":
    main()
