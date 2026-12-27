"""DINO31c2. Fixed quota, fixed responses, timing on original ordinal supports only."""
import csv
from itertools import combinations
import numpy as np
from common import save,expired,parent_file,sha
from normalchoice.join import PIN
from normalchoice.project import P,index
from scorecard import parents,read,table,metric,dump_metrics
FIELDS=("half_r","cover","recall","fpr","geo","half","micro","fp","tp","joint")
OPT=np.array([[i in a for i in range(6)] for a in combinations(range(6),3)],float)
assert np.all(OPT.sum(1)==3) and np.all(OPT.sum(0)==10)

def quantile(x,w):
    order=np.argsort(x)
    return x[order[np.searchsorted(np.cumsum(w[order]),.95*w.sum())]]

def duration(by,group,sizes,kernel="tile"):
    m,j=map(int,group.split("x"))
    if j:
        return {}
    times=[];thin=[];uniform=[]
    for p,s in zip(P,sizes,strict=True):
        mode="group" if s==280 else "direct" if s==392 and m==8 else kernel
        d=by[p]
        t=d[f"s{s}.n{m}.{mode}"]
        y=d["y"]
        times.extend(t.flatten())
        thin.extend(np.repeat(np.where(y,.01/y.sum(),.99/(~y).sum()),2))
        uniform.extend(np.full(t.size,1/len(t)))
    x,w,v=map(np.array,(times,uniform,thin))
    assert abs(w.sum()-12)<1.e-10 and abs(v.sum()-12)<1.e-10
    return dict(mean=np.average(x,weights=w),p95=quantile(x,w),pooled=x.mean(),
                thin_mean=np.average(x,weights=v),thin_p95=quantile(x,v))

def areas(records,group,cut,s,methods):
    scale=np.array([1/6]*5+[1]*5)
    return np.stack([records[group,cut,s,p,t] for p,t in zip(P,methods,strict=True)])*scale

def main():
    job,=parents()
    cfg=read(job)
    locked=cfg["lock"]
    assert sha(parent_file(locked,"lock.json").read_bytes())==PIN
    rules=read(locked,"lock.json")
    criteria=read(locked)["criteria"]
    block=cfg["blocks"]
    sides=cfg["sides"]
    names={index(p):p for p in P}
    assert len(names)==6
    a={}
    for r in csv.DictReader(parent_file(job,"arms.csv").open()):
        a[r["group"],r["cut"],int(r["side"]),r["product"],r["method"]]=np.array([r[f] for f in FIELDS],float)
    times={}
    for p in P:
        with np.load(parent_file(job,p+".npz")) as x:
            times[p]={k:x[k] for k in x.files}
    choice={}
    for r in csv.DictReader(parent_file(locked,"choices.csv").open()):
        choice[r["group"],r["pair"],r["method"],int(r["drop"])]=set(names[k] for k in r["high"].split("/"))
    chosen=[];sensitivity=[];ready=[];effect=[];position=[];options=[]
    for g in block:
        expired()
        def policies(s):
            return [rules[g][str(s)][index(p)] for p in P]
        def assigned(pair,rule,source=g):
            match=choice[source,pair,rule,-1]
            assert match==set(names[k] for k in rules[source][pair][rule])
            return np.array([p in match for p in P])
        for cut in (["T","m14","B"] if g!="64x0" else ["T","m14"]):
            for s in sides:
                local=policies(s)
                for k in ("VH","median","chosen","opposite","best"):
                    if k=="best":
                        def score(p,t): return a[g,cut,s,p,t][0]
                        which=[max(("VH","median"),key=lambda t:score(p,t)) for p in P]
                    elif k=="opposite":
                        which=["VH" if x=="median" else "median" for x in local]
                    else:
                        which=local if k=="chosen" else [k]*6
                    x=areas(a,g,cut,s,which)
                    r=dict(group=g,cut=cut,side=s,strategy=k,vh=sum(t=="VH" for t in which),
                           **dict(zip(FIELDS,x.sum(0))))
                    if cut=="T" and k=="VH":
                        r.update(duration(times,g,[s]*6))
                    position.append(r)
            for low,high in combinations(sides,2):
                pair=f"{low}_{high}"
                args=dict(group=g,cut=cut,pair=pair)
                lo,hi=(areas(a,g,cut,s,["VH"]*6) for s in (low,high))
                v=lo.sum(0)+OPT@(hi-lo)
                base=v.mean(0)
                assert np.allclose(base,.5*(lo+hi).sum(0))
                optimal=OPT[v[:,0].argmax()].astype(bool)
                z=assigned(pair,"space")
                if cut=="T":
                    for rule in criteria:
                        target=assigned(pair,rule)
                        swap=[len(choice[g,pair,rule,j]-choice[g,pair,rule,-1]) for j in range(16)]
                        sensitivity.append(dict(group=g,pair=pair,rule=rule,
                          chosen="/".join(p for p,h in zip(P,target) if h),drop_changes=sum(x>0 for x in swap),
                          displaced=np.mean(swap),max_swap=max(swap),changed8=sum(target!=assigned(pair,rule,"8x0"))//2))
                for i,p in enumerate(P):
                    effect.append(dict(**args,product=p,selected=int(z[i]),
                       half_gain=(hi-lo)[i,0]*6,coverage_gain=(hi-lo)[i,1]*6,recall_gain=(hi-lo)[i,2]*6,
                       fpr_gain=(hi-lo)[i,3]*6,half_count=(hi-lo)[i,5],fp_count=(hi-lo)[i,7]))
                for rule in (*criteria,"opposite","frozen8","optimum","joint","expected"):
                    if rule=="opposite":
                        pick=~z
                    elif rule=="frozen8":
                        pick=assigned(pair,"space","8x0")
                    elif rule=="optimum":
                        pick=optimal
                    elif rule=="expected":
                        pick=.5*np.ones(6)
                    elif rule=="joint":
                        pick=z
                        lo,hi=(areas(a,g,cut,s,policies(s)) for s in (low,high))
                    else:
                        pick=assigned(pair,rule)
                    if rule!="joint":
                        lo,hi=(areas(a,g,cut,s,["VH"]*6) for s in (low,high))
                    cells=lo+(hi-lo)*pick[:,None]
                    value=cells.sum(0)
                    change=value-base
                    diff=cells[:,0]-.5*(lo+hi)[:,0]
                    r=dict(**args,rule=rule,**dict(zip(FIELDS,value)),
                           **{"d_"+k:c for k,c in zip(FIELDS,change)},
                           rank=1+(v[:,0]>value[0]+1e-12).sum(),loo_min=(diff.sum()-diff.max())*6/5,
                           loo_max=(diff.sum()-diff.min())*6/5)
                    if cut=="T" and rule not in ("joint","expected"):
                        r.update(duration(times,g,np.where(pick,high,low)))
                    chosen.append(r)
                if cut=="T" and g.endswith("x0"):
                    for ix,method in enumerate(OPT.astype(bool)):
                        vals=dict(zip(FIELDS,v[ix]))
                        for backend in (["tile","hybrid"] if g=="64x0" else ["tile"]):
                            t=duration(times,g,np.where(method,high,low),backend)
                            options.append(dict(**args,backend=backend,high="/".join(p for p,h in zip(P,method) if h),
                                 selected=int(np.array_equal(method,z)),**vals,**t))
    pooled=[]
    for cut in ("T","m14","B"):
        for l,h in combinations(sides,2):
            for method in (*criteria,"opposite","frozen8","optimum","joint","expected"):
                rows=[r for r in chosen if r["pair"]==f"{l}_{h}" and r["rule"]==method and r["cut"]==cut
                      and r["group"].startswith("8x") and r["group"]!="8x0"]
                assert len(rows)==7
                value=np.array([r["d_half_r"] for r in rows])
                pooled.append(dict(cut=cut,pair=f"{l}_{h}",rule=method,low=value.min(),high=value.max(),
                    above=(value>1e-12).sum(),**{k:np.mean([r[k] for r in rows]) for k in rows[0]
                    if k not in ("group","cut","pair","rule")}))
    table("by.csv",effect);table("choice.csv",chosen);table("timing.csv",options)
    table("other.csv",pooled);table("heads.csv",position);table("sensitivity.csv",sensitivity)
    focus=[r for r in chosen if r["pair"]=="392_784" and r["rule"] in ("space","expected","optimum")]
    table("focus.csv",focus)
    dump_metrics([metric("DINO31c2","six-dev",r["group"]+"."+r["cut"],"space_delta_half",r["d_half_r"],
      "ratio","focus.csv") for r in focus if r["rule"]=="space"])
    save("summary.json",dict(join=job,pin=PIN,candidates=20,groups=block,
         primary="Macro half of all tiny, T16 strict cutoff, 392 vs 784, VH reports",unit="product, conditional on T and library"))
if __name__=="__main__":
    main()
