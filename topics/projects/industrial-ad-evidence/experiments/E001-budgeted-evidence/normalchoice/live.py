"""Apply frozen D31e allocation to matched D27c card event blocks."""
import csv
from itertools import permutations
import numpy as np
from common import save,expired,parent_file,sha
from normalchoice.project import P
from normalchoice.score import quantile
from scorecard import parents,read,table,dump_metrics,metric

PIN="23aab2f175c33d258f40f3c5716613bf0979694c084708faa539f8c0c5d0a209"
ORDER=np.array(list(permutations(range(6))))
NAMES=("half","cover","recall","fpr","half512","micro","fp","tp","n_half","joint")

def score(job,entry):
    info=read(job)
    family=info["family"]
    names=entry["keys"]+["shape50.need","shape50.positive"]
    cost=np.array(entry["prices"])
    logs={(p,k):[] for p in P for k in names}
    for r in csv.DictReader(parent_file(job,"all.csv").open()):
        key=r["product"],r["arm"]
        if key in logs:
            logs[key].append(r)
    by=[];raw=[];prices=[]
    for p in P:
        ds=[logs[p,k] for k in names]
        assert all([r["id"] for r in v]==[r["id"] for r in ds[0]] for v in ds)
        t=np.array([int(r["tiny"]) for r in ds[0]],bool)
        y=np.array([int(r["positive"]) for r in ds[0]],bool)
        flag=np.array([[int(r["alert"]) for r in v] for v in ds],bool)
        called=np.array([int(r["called"]) for r in ds[-2]],bool)
        assert np.array_equal(flag[-2],flag[-1])
        def areas(area):
            z=np.array([[float(r["cover"+str(area)] or 0.) for r in v] for v in ds])
            assert not np.any((z>0)&~(t[None]&flag))
            return z
        a=areas(2048)
        half=a>=.5
        small=areas(512)>=.5
        m=np.stack([half[:,t].mean(1),a[:,t].mean(1),flag[:,t].mean(1),flag[:,~y].mean(1),small[:,t].mean(1),
                    flag[:,t].sum(1),flag[:,~y].sum(1),flag[:,y].sum(1),half[:,t].sum(1),(a>0).sum(1)],1)
        times=np.array([[[float(r["forward"]),float(r["reverse"])] for r in v] for v in ds])
        raw.append((times,y,t,flag,called,half))
        by.append(m)
        prices.append(times)
    m=np.stack(by)
    times=np.concatenate(prices,axis=1)
    np.testing.assert_allclose(times[:-2].mean((1,2)),cost,atol=1.e-9,rtol=0)
    assert np.array_equal(m[:,-2,5:].sum(0),[160,16,221,87,149])
    scale=np.array([1/6]*5+[1]*5)
    out=[];details=[];pairs=[]
    for key,path in {**entry["policies"],"need":[18]*6,"positive":[19]*6}.items():
        expired()
        path=np.array(path)
        mass=m[np.arange(6),path]*scale
        measure=mass.sum(0)
        expected=m[:,path].mean(1).sum(0)*scale
        delta=measure-expected
        variants=(m[np.arange(6),path[ORDER],0]).mean(1)
        assert np.isclose(variants.mean(),expected[0])
        over=np.sum(variants>measure[0]+1.e-12)
        d=dict(family=family,method=key,**dict(zip(NAMES,measure)),
               **{"d_"+n:v for n,v in zip(NAMES,delta)},better=over/720,best=variants.max())
        if "_" in key:
            i,j,method=key.split("_")
            pairs.append(dict(**d,low=int(names[int(i)][:3]),high=int(names[int(j)][:3]),proxy=method))
            continue
        pool=[];w=[];rare=[]
        for i,(p,k) in enumerate(zip(P,path)):
            times,y,t,flag,called,half=raw[i]
            x=times[k].ravel()
            pool.extend(x)
            w.extend(np.repeat(1/len(x),len(x)))
            rare.extend(np.repeat(np.where(y,.01/y.sum(),.99/(~y).sum())/2,2))
            u=dict(family=family,method=key,product=p,arm=names[k],mean=x.mean(),**dict(zip(NAMES,m[i,k])))
            for tag,metric in (("alarm",flag&t),("review",half)):
                for label,mask in (("call",called),("stop",~called)):
                    for sign,selected,other in (("up",k,-2),("down",-2,k)):
                        name=tag+"_"+label+"_"+sign
                        u[name]=int((metric[selected]&~metric[other]&mask).sum())
                        d[name]=d.get(name,0)+u[name]
            details.append(u)
        pool,w,rare=map(np.asarray,(pool,w,rare))
        assert len(pool)==1012
        for tag,v,u in (("alarm","micro",160),("review","n_half",87)):
            assert d[v]-u==sum(d[tag+"_"+z+"_up"]-d[tag+"_"+z+"_down"] for z in ("call","stop"))
        d.update(allocation="/".join(names[i] for i in path),quote=cost[path].mean() if path[0]<18 else "",
             mean=np.average(pool,weights=w),p95=quantile(pool,w),pooled=pool.mean(),pooled95=np.percentile(pool,95),
             thin=np.average(pool,weights=rare),thin95=quantile(pool,rare))
        out.append(d)
    return out,details,pairs

def main():
    source,*jobs=parents()
    assert PIN==sha(parent_file(source,"menu.json").read_bytes())
    assert read(read(source)["source"])["ids"][:4]==jobs
    plans=read(source,"menu.json")
    out=[];by=[];pairs=[]
    for plan,job in zip(plans,jobs,strict=True):
        a,b,c=score(job,plan)
        out+=a;by+=b;pairs+=c
    per=[]
    for slot,job in enumerate(jobs):
        for avg in ("cv","mean"):
            for lo,hi in ((280,280),(336,336),(392,392),(420,896)):
                card=read(job)["family"]
                q=[r for r in pairs if lo<=r["low"]<=hi and r["proxy"]==avg and r["family"]==card]
                per.append(dict(card=card,proxy=avg,start=lo,n=len(q),positive=sum(r["d_half"]>1.e-10 for r in q),
                                **{"d_"+k:np.mean([r["d_"+k] for r in q]) for k in NAMES}))
    table("cost.csv",out);table("by.csv",by);table("pairs.csv",pairs);table("starts.csv",per)
    dump_metrics([metric("DINO31e2","six-dev",r["family"]+".cv","half",r["half"],"ratio","cost.csv") for r in out if r["method"]=="cv"])
    save("summary.json",dict(source=source,sha=PIN,jobs=jobs,armrows=len(out),byrows=len(by),pairs=len(pairs),
         boundary="D27c. Median offsets. Price table pooled, default estimates equal product. Same 506 IDs reused.",
         better="Strictly better quality proportion of 720 assignments, including permutations reusing fixed sizes."))
if __name__=="__main__":
    main()
