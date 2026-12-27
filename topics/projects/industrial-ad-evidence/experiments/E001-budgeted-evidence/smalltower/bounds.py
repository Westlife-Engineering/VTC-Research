"""DINO5. Expected work of exact spatial refinement, from paired dense maps.

Each candidate set is a subset of the global bank. Its distances upper-bound
the completed distances. Each original patch belongs to only one merged
cell. The top two distinct cell maxima are the deployed score, and the
second largest certified candidate is the threshold for exact localization.
"""
import numpy as np
from common import expired,save
from contrast.score import P
from evidence.verify import groups
from scorecard import parents,read,table,metric,dump_metrics
from smalltower.score import load as maps
from smalltower.resize import SIZES
from vision.analyze import reduce

MARGIN=.0002


def score(patch):
    return reduce(patch.max(-1),2)


def simulate(upper,truth,cut,unit,margin):
    assert np.all(upper>=truth) and truth.min()>-margin
    u=upper.astype(float)+margin
    target=score(truth)
    if unit=="cell":
        u=u.max(-1,keepdims=True)
        truth=truth.max(-1,keepdims=True)
    n,c,p=u.shape
    length=c*p
    order=np.argsort(-u.reshape(n,-1),axis=1,kind="stable")
    rank=np.empty_like(order)
    np.put_along_axis(rank,order,np.broadcast_to(np.arange(length),order.shape),axis=1)
    k2=np.partition(truth.max(-1),-2,axis=1)[:,-2]
    need=(u>=k2[:,None,None]).sum((1,2))
    cert=np.where(u>=k2[:,None,None],truth,-margin)
    assert np.array_equal(score(cert),target)
    assert np.array_equal(reduce_order(cert),reduce_order(truth))
    rank=rank.reshape(n,c,p)
    jobs=np.full(n,-1)
    read=np.full(n,-1)
    rounds=np.zeros(n,int)
    exact=np.zeros(n,int)
    for k in sorted({0,8,16,32,64,128,256,512,1024,2048,length}):
        if k>length:
            break
        sel=rank<k
        lower=score(np.where(sel,truth,-margin))
        higher=score(np.where(sel,truth,u))
        assert (lower<=target).all() and (target<=higher).all()
        decided=(lower>cut)|(higher<=cut)
        assert np.all((lower>cut)[decided]==(target>cut)[decided])
        rounds[jobs<0]+=1
        jobs[decided&(jobs<0)]=k
        read[(k>=need)&(read<0)]=k
        if k==min(64,length):
            exact=(lower==target).astype(int)
    assert np.all(jobs>=0) and np.all(jobs<=read) and np.all(read>=need)
    # Convert to original-patch queries for comparison across schedules.
    return dict(need=need*4//p,exact=read*4//p,binary=jobs*4//p,rounds=rounds,eq64=exact)


def reduce_order(x):
    return np.argsort(-x.max(-1),axis=1,kind="stable")[:,:2]


def main():
    curves=parents()[0]
    paths=read(curves)["index"]
    parts=[];raw=[]
    for p in P:
        rows,h,g,refs=groups(p)
        old=read(curves,p+".json")
        assert old["ids"]==[r["id"] for r in rows+h]
        for side in SIZES:
            expired()
            run=paths[p][str(side)]
            assert read(run,"design.json")["ids"]==old["ids"]
            a=maps(run,"half",side)[:len(rows),-1]
            t=score(a[:,2])
            assert t.tolist()==old["scores"][f"{side}.half.b12.global.cell2"][:len(rows)]
            n=(side//14)**2
            for j,source in enumerate(("cell","local")):
                for unit in ("patch","cell"):
                    k=f"{side}.{source}.{unit}"
                    out=simulate(a[:,j],a[:,2],max(t[:16]),unit,MARGIN)
                    for i in range(16,len(rows)):
                        raw.append(dict(product=p,id=rows[i]["id"],label=rows[i]["label"],arm=k,
                                        side=side,source=source,unit=unit,patches=n,**{k:v[i] for k,v in out.items()}))
    agg=[];metrics=[]
    for arm in dict.fromkeys(x["arm"] for x in raw):
        group=[x for x in raw if x["arm"]==arm]
        assert len(group)==506
        for p in (*P,"all"):
            v=[x for x in group if x["product"]==p or p=="all"]
            d={k:v[0][k] for k in ("arm","side","source","unit","patches")}
            d.update(product=p,n=len(v))
            for k in ("need","exact","binary","rounds","eq64"):
                z=np.asarray([r[k] for r in v])
                d[k]=z.mean()
                if k in ("need","exact","binary"):
                    d[k+"_p95"]=np.percentile(z,95)
                    d[k+"_max"]=z.max()
                    d[k+"_share"]=z.mean()/d["patches"]
                    d[k+"_zero"]=int((z==0).sum())
                    d[k+"_normal"]=z[np.array([r["label"] for r in v])==0].mean()
            if p=="all":
                agg.append(d)
                metrics.append(metric("DINO5","six-dev",arm,"refined_patch_share",d["exact_share"],"fraction","macro.csv"))
                if d["side"] in (336,672,896):
                    print(arm,*(round(d[k],4) for k in ("need","exact","binary","rounds","exact_share","eq64")))
            else:
                parts.append(d)
    table("macro.csv",agg)
    table("product.csv",parts)
    table("routes.csv",raw)
    dump_metrics(metrics)
    save("summary.json",dict(curves=curves,margin=MARGIN,products=P,n=506,
         metric="Number of patches subsequently compared with every global reference patch. Excludes the initial bound.",
         need="Retrospective sufficient prefix at the exact second distance including ties. Not an online action.",
         exact="Online rounds of 0,8,16,...,all patches or cells, stop when both peaks strictly exceed all unresolved bounds.",
         binary="Same schedule, decide when both score bounds agree with the strict trainfit decision.",
         eq64="Two-cell mean is correct using 64 units without a fallback. This indicator does not certify correctness."))


if __name__=="__main__":
    main()
