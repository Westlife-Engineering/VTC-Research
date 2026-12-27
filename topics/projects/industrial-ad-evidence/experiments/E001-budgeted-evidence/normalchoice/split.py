"""DINO31e3. Integrate independent productwise 8+8 allocations, not 12,870 pseudo trials."""
import csv
import itertools
import numpy as np
from common import expired,save,parent_file,sha
from normalchoice.live import PIN
from normalchoice.project import P
from normalchoice.join import probability
from scorecard import parents,read,table,roc_weights

FIELDS=("half","cover","hit","recall","fpr","half_n","micro","fp","tp")
ALLOC=np.array(list(itertools.combinations(range(16),8)))
assert np.array_equal(np.sort(np.hstack([ALLOC,ALLOC[::-1]]),1),np.arange(16)[None].repeat(len(ALLOC),0))

def weights(v):
    n,r=v.shape
    out=[]
    for i,x in enumerate(v):
        d=np.ones((1,r))
        for j,y in enumerate(v):
            if i==j: continue
            # Lower slot wins ties. Each competitor samples independently.
            h=1-np.searchsorted(np.sort(y),x,side="left" if j<i else "right")/r
            d=np.vstack((d*(1-h),np.zeros(r)))+np.vstack((np.zeros(r),d*h))
        assert np.allclose(d.sum(0),1)
        out.append(d[:3].sum(0))
    out=np.array(out)
    assert np.isclose(out.mean(1).sum(),3)
    return out

def selfcheck():
    for v in (np.ones((6,3)),np.arange(18).reshape(6,3)%5):
        trap=np.zeros_like(v,dtype=float)
        for sel in itertools.product(range(3),repeat=6):
            k=np.argsort(-v[np.arange(6),sel],kind="stable")[:3]
            trap[k,np.array(sel)[k]]+=1
        np.testing.assert_allclose(trap/(3**5),weights(v),atol=1.e-12)

def scores(a,z,y,frac):
    alerts=a[:,z]
    return np.stack([(alerts*(frac>=.5)).mean(1),(alerts*frac).mean(1),
         (alerts*(frac>0)).mean(1),alerts.mean(1),a[:,~y].mean(1),
         (alerts*(frac>=.5)).sum(1),alerts.sum(1),a[:,~y].sum(1),a[:,y].sum(1)],1)

def extract(run,prior,p,keys,linked):
    with np.load(parent_file(prior,p+".npz")) as f:
        y,z,ids=f["positive"],f["tiny"],f["ids"]
    assert read(run,p+".json")["ids"][:16+len(y)]==[*ids[:16],*ids[72:]]
    raw={}
    with np.load(parent_file(run,p+".npz")) as a:
        assert np.array_equal(a["tiny"],16+np.flatnonzero(z))
        for k in set(keys):
            b=k.replace("11_12","12")
            parts=[b.replace("b12","b11"),b] if "11_12" in k else [b]
            x=np.stack([a[j+".raw"][:16+len(y)] for j in parts],1)
            frac=a[b+".area"][:,1]/a["sizes"]
            s=a[k+".s"][:len(x)]
            np.testing.assert_allclose(((x-x[:16].mean(0))/x[:16].std(0)).mean(1),s,atol=1.e-11,rtol=0)
            for cut,flag in (("T",s[16:]>max(s[:16])),("m14",probability(s[16:],s[16:][~y],14)),
                             ("roc05",roc_weights(s[16:],~y))):
                raw[k,cut]=scores(flag[None],z,y,frac)[0]
            if k not in keys[:2]: continue
            # Independent check of anonymous setup and exact transfer of selected arm.
            np.testing.assert_allclose(x[:16],linked[k],atol=2.e-6,rtol=0)
            fit=x[ALLOC]
            mu=fit.mean(1);sd=fit.std(1)
            cv=np.log(sd/mu).mean(1)
            assert (sd>1.e-9).all()
            raw[k,"cv"]=cv
            value=sum((x[None,:,j]-mu[:,j,None])/sd[:,j,None] for j in range(len(parts)))/len(parts)
            for label,idx in (("A",ALLOC),("B",ALLOC[::-1])):
                t=np.take_along_axis(value,idx,axis=1).max(1)
                raw[k,label]=scores(value[:,16:]>t[:,None],z,y,frac)
    return raw

def main():
    selfcheck()
    menu,trace,fit,run,prior=parents()
    assert sha(parent_file(menu,"menu.json").read_bytes())==PIN==read(trace)["sha"]
    assert read(menu)["source"]==fit
    result=[];products=[]
    original={(r["family"],r["method"]):r for r in csv.DictReader(parent_file(trace,"cost.csv").open())}
    for i,v in enumerate(read(menu,"menu.json")):
        family=read(read(fit)["ids"][i])["family"]
        panel=read(fit,"anonymous.json")[i]
        actions=v["policies"]
        lo=v["keys"][0];hi=v["keys"][v["high"]]
        assert hi.startswith("728")
        names=("cv","mono","mean","multi")
        paths={k:[v["keys"][j] for j in actions[k]] for k in names}
        armdata=[]
        for j,p in enumerate(P):
            expired()
            keys=[lo,hi]+[path[j] for path in paths.values()]
            armdata.append(extract(run,prior,p,keys,panel["train"][j]["views"]))
        ratios=np.stack([d[lo,"cv"]-d[hi,"cv"] for d in armdata])
        prob=weights(ratios)
        def collect(name,cut,rows,assignment):
            a=np.array(rows)
            fields=np.r_[a[:,:5].mean(0),a[:,5:].sum(0)]
            output=dict(family=family,strategy=name,cut=cut,**dict(zip(FIELDS,fields)))
            if name in names and cut=="T":
                old=original[family,name]
                for k in ("half","recall","fpr","micro","fp","tp","cover"):
                    assert abs(output[k]-float(old[k]))<1e-10
            for j,p in enumerate(P):
                products.append(dict(family=family,strategy=name,cut=cut,product=p,high=assignment[j],
                                     **dict(zip(FIELDS,a[j]))))
            result.append(output)
        for cut in ("A","B"):
            a=np.stack([d[lo,cut] for d in armdata])
            b=np.stack([d[hi,cut] for d in armdata])
            for name,h in (("pick",prob),("shuffle",np.full_like(prob,.5)),("prior",prob.mean(1,keepdims=True))):
                collect(name,cut,(a+h[:,:,None]*(b-a)).mean(1),h.mean(1))
        for cut in ("T","m14","roc05"):
            for name in names:
                collect(name,cut,[d[k,cut] for d,k in zip(armdata,paths[name],strict=True)],
                        [float(k==hi) for k in paths[name]])
            collect("shuffle",cut,[.5*(d[lo,cut]+d[hi,cut]) for d in armdata],[.5]*6)
        print(family,flush=True)
    table("cuts.csv",result)
    table("by.csv",products)
    save("summary.json",dict(menu=menu,trace=trace,fit=fit,quality=run,prior=prior,per_product=len(ALLOC),
         integration="All C(16,8) each, competitors drawn independently. Prior breaks dependence within each product.",
         timing="No new service measurement. Fixed original median coordinates."))
if __name__=="__main__":
    main()
