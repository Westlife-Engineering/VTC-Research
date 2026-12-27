"""DINO48b. Same 32 donors for all 2x2 support-size conditions within a half."""
from collections import defaultdict
import sys
import numpy as np
from common import OUT,expired,parent_file,save
from contrast.score import P
from evidence.policy import standard
from evidence.verify import groups
from mapfusion.subpixel import SUB
from reexpand.dense import centers,head
from reexpand.large import members,DESIGNS,LEVELS
from reexpand.robust import chances,quality_at
from reservoir.guard import targets
from reviewpath.cpu import Review
from scale.score import alerts
from scorecard import parents,read,table,metric,dump_metrics,roc_weights


def measures(dev,g,s,t,q,pool):
    n=len(dev)
    assert s.shape==(n+len(g["ix"]),) and q.shape==(n,2,9) and len(pool) in (0,32)
    pos=np.array([r["label"] for r in dev],bool)
    tiny=np.array([r["tiny"] for r in dev],bool)
    np.testing.assert_array_equal(g["pos"][g["tiny"][g["pos"]]],np.flatnonzero(tiny)+16)
    gap=s[g["ix"]-16]-s[n:]
    x=s[:n]
    m=alerts(x[tiny,None]>x[~pos],14)
    roc=roc_weights(x,np.flatnonzero(~pos))[tiny]
    z=q[tiny,1,1]
    row=dict(n=n,normal=(~pos).sum(),tiny=tiny.sum(),win=(gap>0).sum(),tie=(gap==0).sum(),
         m14=m.mean(),m14_half=m@z/len(z),m14_cover=m@q[tiny,1,2]/len(z),
         roc05=roc.mean(),roc05_half=roc@z/len(z),pure=z.sum(),pure_cover=q[:,1,2].sum())
    compare={"T":(x>t).astype(float)}
    if len(pool):
        compare.update(R=chances(x,pool,30,2),Rc=chances(x,pool,30,1))
    for rule,w in compare.items():
        out=dict(tp=w@pos,fp=w@(~pos),micro=w@tiny,half=w@q[:,1,1],cover=w@q[:,1,2],hit=w@q[:,1,0],
                 smaller=w@q[:,0,1],all_half=w@q[:,1,3],ends=w@q[:,1,7],
                 fpr=w[~pos].mean(),ratio=w@q[:,1,1]/tiny.sum())
        row.update({rule+"_"+k:v for k,v in out.items()})
    return row


def place(p,dev,g,front,late,offset,key,s,t,q,donors,out,values,slots=None):
    name=f"{key}.f{front}.l{late}.o{offset}"
    assert name+".q" not in values
    assert len(donors)==(32 if max(front,late)<64 else 0)
    out.append(dict(arm=name,product=p,route=key,front=front,late=late,offset=offset,
                    **measures(dev,g,s,t,q,donors)))
    for field,data in dict(s=s,t=t,q=q,cal=donors).items():
        values[name+"."+field]=data
    if slots is not None:
        values[name+".ix"]=slots


def native(job,p,pool,saved):
    rows,h,g,_=groups(p)
    ids=[x["id"] for x in rows+h]
    views=read(job)["views"]
    assert views==["mix","shape","late","mid","small"]
    out=[]
    for offset in (0,32):
        refs=members(pool,p,offset)[2]
        expected=np.arange(64)[np.r_[offset:64,0:offset]][32:]
        meta=read(read(job)["source"],p+".json")
        assert meta["ids"]==ids and [meta["refs"][i] for i in expected]==[r["id"] for r in refs[32:]]
        for k in LEVELS:
            if k==64 and offset:
                continue
            with np.load(parent_file(job,p+"."+str(k)+"x"+str(offset//k)+".npz")) as f:
                assert f["queries"].tolist()==ids
                rest=f["rest"]
                ix=np.searchsorted(rest,expected) if k<64 else np.array([],int)
                if k<64:
                    np.testing.assert_array_equal(rest[ix],expected)
                for key,kind in (("s588","small"),("s784b11","mid"),("s784b12","late")):
                    donors=f["r_"+kind][ix] if k<64 else np.array([])
                    q=f["values"][:,views.index(kind)]
                    place(p,rows[16:],g,0,k,offset,key,f[kind],float(f["t_"+kind]),q,donors,out,saved)
    return out


def extract(p,jobs,engine):
    rows,h,g,_=groups(p)
    stop=len(rows)
    ids=[x["id"] for x in rows+h]
    truth=targets(rows[16:])
    tiny=np.array([r["tiny"] for r in rows[16:]],bool)
    out=[];saved={};cache={}
    pool=read(jobs[0])["pool"]
    for job in jobs:
        expired()
        info=read(job)
        offset=info["offset"]
        size=info["size"]
        key=info["key"]
        assert not info["probe"] and info["pool"]==pool
        r=DESIGNS[key]
        model=head(info["fit"],p)
        refs=members(pool,p,offset)[2]
        meta=read(job,p+".json")
        assert meta["ids"]==ids and meta["refs"]==[v["id"] for v in refs]
        assert meta["donors"]==(meta["refs"][32:] if size<64 else [])
        with np.load(parent_file(job,p+".npz")) as f:
            for late in LEVELS:
                s,ix,near,third,pt=[f[str(late)+"."+u] for u in ("s","ix","near","third","point")]
                q=(near.astype(float)-s[:16].mean())/s[:16].std()
                np.testing.assert_array_equal(pt,centers(q,ix,third,56,model))
                assert len(s)==len(ids)+(32 if max(size,late)<64 else 0)
                inv,circ=quality_at(truth,pt[16:stop],56*SUB,tiny,engine,cache)
                x=standard(s)
                place(p,rows[16:],g,size,late,offset,key,x[16:len(ids)],float(x[:16].max()),
                         inv,x[len(ids):],out,saved,ix[16:stop])
    return out,saved


def product(p,jobs,base,engine):
    if jobs:
        out,saved=extract(p,jobs,engine)
    else:
        saved={}
        out=native(base[0],p,base[1],saved)
    np.savez_compressed(OUT/(p+".npz"),**saved)
    rows,h,_,refs=groups(p)
    save(p+".json",dict(ids=[r["id"] for r in rows[16:]+h],arms=[x["arm"] for x in out]))
    print(p,len(out),flush=True)
    return out


def summarize(by):
    d=defaultdict(list)
    for v in by:
        d[v["arm"]].append(v)
    out=[]
    for name,data in d.items():
        assert [r["product"] for r in data]==list(P)
        row={}
        for k in data[0]:
            if k in ("arm","route","front","late","offset"):
                row[k]=data[0][k]
            elif k!="product":
                op=np.mean if k.startswith(("m14","roc")) or k.endswith(("_fpr","_ratio")) else np.sum
                row[k]=op([v[k] for v in data])
        out.append(row)
    return out


def main():
    key=sys.argv[1]
    if key=="native":
        jobs=[]
        base=parents()[:2]
    else:
        jobs=parents()[:5]
        base=[]
        assert {(read(r)["size"],read(r)["offset"]) for r in jobs}=={(8,0),(8,32),(32,0),(32,32),(64,0)}
        assert all(read(r)["key"]==key for r in jobs)
    engine=Review()
    by=[v for p in P for v in product(p,jobs,base,engine)]
    macro=summarize(by)
    table("by.csv",by)
    table("macro.csv",macro)
    dump_metrics([metric("DINO48b","six-dev",v["arm"],"m14_half",v["m14_half"],"ratio","macro.csv") for v in macro])
    save("summary.json",dict(key=key,jobs=jobs,base=base,arms=len(macro),engine=engine.meta,
        layout="front is count of reference images used for B3 priority. late for final nearest. Each uses first N starting at offset, wrapping at 64.",
        limits="Same opposite 32 for R30 and R30c. Cells involving 64 omit these metrics. All include T16."))


if __name__=="__main__":
    main()
