"""DINO38c. Paired native and square review, same scene weights and same alarm."""
from collections import defaultdict
from itertools import product
import numpy as np
from common import expired,parent_file,save
from crossdata.records import CATS,LOCK,V03,samples
from scorecard import parents,read,table
from transfergeometry.area import AREAS,GEOMS,NAMES
SHAPES=("circle","axis","orth","inverse","cross")
PATHS=("first","high","blend","need")
CONDITIONS=("regular","shifted")

def load(job,p):
    cfg=read(job)
    assert cfg["manifest"]==LOCK and list(NAMES)==cfg["metrics"]
    orig=read(cfg["job"])
    with np.load(parent_file(job,p+".npz")) as a:
        z={k:a[k] for k in a.files}
    _,rows=samples(p)
    assert list(z["ids"])==[r["id"] for r in rows[16:]]
    g,l=z["groups"],z["lights"]
    pivot=g[l=="regular"]
    ix=np.stack([np.flatnonzero(g==u) for u in pivot])
    take=np.array([np.r_[v[l[v]=="regular"],v[l[v]!="regular"]] for v in ix])
    assert np.array_equal(np.sort(take.ravel()),np.arange(len(g)))
    assert np.all(l[take[:,0]]=="regular")
    for key in ("y","tiny"):
        assert (z[key][take]==z[key][take[:,:1]]).all()
    z["take"]=take
    return z,orig

def raw(z,s,path,t,g,b):
    trigger,need,fixed=z["flags"][s]
    first,high,blend=[z["area"][:,s,q,t,g,:,b,:] for q in (0,1,2)]
    v=dict(first=first,high=high,blend=blend,need=np.where(need[:,None,None],blend,first))[path]
    flag=fixed if path=="high" else trigger
    far=v[:,0,8].astype(bool)
    axis=np.where(far[:,None],v[:,1],v[:,0])
    cross=np.where(far[:,None],v[:,2],v[:,0])
    return np.concatenate((v,axis[:,None],cross[:,None]),axis=1),flag

def ratios(z,u,flag,b):
    size,old,a,c,single,aspect=z["meta"].T
    pixels,same,cap1,cap2,used,rawhit,radius,clip,far,orient=u.transpose(2,0,1)
    den=np.maximum(size[:,None],1)
    cov=pixels/den
    hit=pixels>0
    half=2*pixels>=den
    ok=flag[:,None]
    long=(a>0)[:,None]
    endhit=(cap1>0)&(cap2>0)
    endhalf=long&(2*cap1>=a[:,None])&(2*cap2>=c[:,None])
    return dict(coverage=cov,coverage_ref=same/np.maximum(1,old[:,None]),hit=hit,half=half,joint=cov*ok,
        alert_hit=hit&ok,alert_half=half&ok,ends=endhit,ends_half=endhalf,
        alert_ends=endhit&ok,raw_cov=rawhit/den,nominal=used/z["K"][b],scale=radius,
        clipped=clip,far=far)

def reduce(z,rows,meta,flag,b):
    y,tiny=z["y"],z["tiny"]
    a=z["meta"][:,2]>0
    W=z["take"]
    for cond,ix in zip(CONDITIONS,(W[:,:1],W[:,1:])):
        avg=lambda x:x[ix].mean(1)
        for sample,sel in (("all",y),("tiny",tiny)):
            ok=sel[ix[:,0]]
            n=int(ok.sum())
            d=dict(**meta,condition=cond,subset=sample,n=n,alarm=avg(flag*sel).sum(),
                   fp=avg(flag&~y).sum(),eligible=avg(sel&(2*z["K"][b]>=z["meta"][:,0])).sum(),long=avg(sel&a).sum())
            values={k:avg(v)[ok].sum(0) for k,v in rows.items()}
            for j,name in enumerate(SHAPES):
                yield dict(**d,shape=name,**{k:r[j] for k,r in values.items()})

def aggregate(rows):
    groups=defaultdict(list)
    ids="low high condition subset geom area path head shape".split()
    for r in rows:
        groups[tuple(r[k] for k in ids)].append(r)
    for keys,rr in groups.items():
        assert [v["product"] for v in rr]==list(CATS)
        out=dict(zip(ids,keys))
        for name in rr[0]:
            if name not in out and name!="product":
                out[name]=sum(v[name] for v in rr)
        assert out["n"]==(35 if out["subset"]=="tiny" else 60)
        for tag in ("coverage","joint","half"):
            out["macro_"+tag]=np.mean([v[tag]/v["n"] for v in rr])
        yield out

def finish(rows):
    for r in rows:
        for k in ("coverage","coverage_ref","raw_cov","joint","nominal","scale","clipped"):
            r[k]/=r["n"]

def trimmed(name,rows):
    table(name+".csv",[{k:round(float(x),7) if isinstance(x,(float,np.floating)) else x for k,x in d.items()} for d in rows])

def main():
    manifest,job=parents()[:2]
    assert manifest==V03
    items=[]
    for p in CATS:
        expired()
        z,views=load(job,p)
        for s,path,t,g,b in product(range(2),PATHS,range(3),range(2),range(4)):
            low,high=views["scales"][s]
            meta=dict(product=p,low=low,high=high,geom=GEOMS[g],area=AREAS[b],path=path,head=views["heads"][t])
            u,flag=raw(z,s,path,t,g,b)
            items.extend(reduce(z,ratios(z,u,flag,b),meta,flag,b))
        print(p,len(items),flush=True)
    summary=list(aggregate(items))
    finish(items);finish(summary)
    table("all.csv",summary);table("by.csv",items)
    primary=lambda r:r["geom"]=="native" and r["area"]=="2048" and r["subset"]=="tiny"
    trimmed("main",[r for r in summary if primary(r)])
    trimmed("products",[r for r in items if primary(r) and r["head"]=="VH" and r["shape"] in ("circle","inverse")])
    trimmed("ends",[r for r in summary if r["geom"]=="native" and r["area"]=="2048" and
        r["subset"]=="all" and r["head"]=="VH"])
    save("summary.json",dict(manifest=LOCK,source=job,methods=SHAPES,rows=len(summary),paths=PATHS,
        note="intrinsic coverage for every location, joint counts mask by alert. high uses own fitted threshold. Others use mean.bound."))
if __name__=="__main__":
    main()
