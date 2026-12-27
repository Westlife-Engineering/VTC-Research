"""D50a. Evaluate locked actions against exact rank laws; a test half is its own service."""
from itertools import combinations
import numpy as np
import pandas as pd
from common import OUT,expired,parent_file,save
from contrast.score import P
from learnallocation.prepare import REPS,WIDTHS
from learnallocation.fit import NAMES,SETTINGS
from reexpand.stage import Route
from reexpand.allocation import margin
from reexpand.cutoffs import reroll
from reexpand.robust import chances
from scorecard import parents,read,table,dump_metrics,metric

ASSIGN=["product","fold","rep","loc","plan"]
KEYS=["fold","rep","loc","plan"]
RATIOS={"half":"tiny","fp":"neg","micro":"tiny","tp":"pos","cover":"tiny","pure":"tiny","hit":"tiny"}


def files(source,p,fold):
    with np.load(parent_file(source,f"{p}-{fold}.test.npz")) as f:
        return {k:f[k] for k in f.files}


def choices(model,p,fold,rep,h,names):
    with np.load(parent_file(model,f"{p}-{fold}.{rep}.{h}.npz")) as f:
        ix=f["ix"]
        plans={u+"."+k:f[u][16:,j] for u in SETTINGS for j,k in enumerate(names)}
        plans["online.high4"]=f["high4"][16:]
    return ix,plans


def panel(data,rep,loc,fixed=None):
    if fixed:
        pair=(fixed,fixed)
    else:
        pair=(rep+"98",rep+"392")
    xy=np.stack([margin(data[a+".s"])[16:] for a in pair],1)
    assert np.isfinite(xy).all()
    q=np.stack([data[a+"."+loc] for a in pair],1)
    routes=[Route(588,12) if a=="native" else Route(784,11,3,11,int(a[len(rep):]),rep) for a in pair]
    return xy,q,routes


def rate(scores,donors,k,sel):
    true=donors[np.arange(56),sel.astype(int)]
    return dict(R=chances(scores.ravel(),true,30,2).reshape(scores.shape),
                Rc=chances(scores.ravel(),true,30,1).reshape(scores.shape),
                T=(scores>0).astype(float),random=reroll(scores,donors,k,30,2))


def evaluate(data,ix,take,levels,plan,cache):
    xy,q,routes=levels
    y=xy[ix]; loc=q[ix]
    n=len(ix)
    active=take[:-56]; donors=take[-56:]
    assert len(active)==n and len(donors)==56
    hi=int(active.sum()); d=int(donors.sum())
    if donors.tobytes() not in cache:
        cache[donors.tobytes()]=rate(y,xy[-56:],d,donors)
    pr=cache[donors.tobytes()]
    pos,tiny=data["pos"][ix],data["tiny"][ix]
    weight=np.c_[~active,active].astype(float)
    uniform=np.array([1-hi/n,hi/n])
    strat=np.zeros_like(weight)
    for mask in (tiny,pos&~tiny,~pos):
        if mask.any():
            strat[mask]=weight[mask].mean(0)
    assert np.allclose(strat.sum(0),weight.sum(0))
    row=dict(plan=plan,n=n,pos=pos.sum(),tiny=tiny.sum(),neg=(~pos).sum(),
       k=hi,d=d,small_sel=active@tiny.astype(int),neg_sel=active@(~pos).astype(int),
       positions=weight.sum(0)@np.array([a.depth_cost for a in routes]),
       attention=weight.sum(0)@np.array([a.attention_cost for a in routes]))
    for t in ("R","T","Rc"):
        a=pr[t]
        for col,v in (("micro",tiny[:,None]),("tp",pos[:,None]),("fp",(~pos)[:,None]),
                      ("half",loc[:,:,1]),("hit",loc[:,:,0]),("cover",loc[:,:,2])):
            row[t+"_"+col]=(a*weight*v).sum()
            if t=="R":
                row["random_"+col]=(pr["random"]*uniform*v).sum()
                row["query_"+col]=(a*uniform*v).sum()
                row["strat_"+col]=(a*strat*v).sum()
                row["pool_"+col]=(pr["random"]*weight*v).sum()
            if t=="T" and col=="half":
                row["T_random"]=(a*uniform*v).sum()
    base=loc[:,:,1]*pr["R"]
    diff=base[:,1]-base[:,0]
    row["up"]=diff[active].clip(0).sum()
    row["down"]=(-diff[active]).clip(0).sum()
    row["best"]=base[:,0].sum()+np.sort(diff)[::-1][:hi].sum()
    row["worst"]=base[:,0].sum()+np.sort(diff)[:hi].sum()
    assert row["best"]+1.e-9>=row["R_half"]>=row["worst"]-1.e-9
    row["pure"]=(weight*loc[:,:,1]).sum()
    row["pure_random"]=(uniform*loc[:,:,1]).sum()
    row["pure_strat"]=(strat*loc[:,:,1]).sum()
    for col in ("random","query","pool","strat"):
        row[col+"_gain"]=row["R_half"]-row[col+"_half"]
    row["T_gain"]=row["T_half"]-row["T_random"]
    row["pure_gain"]=row["pure"]-row["pure_random"]
    return row


def batch(source,model,p,fold,rep,data,names):
    records=[]
    for h in (0,1):
        ix,plans=choices(model,p,fold,rep,h,names)
        assert plans["quota."+names[0]][:-56].sum()==round(len(ix)/3)
        for loc in ("center","vh"):
            levels=panel(data,rep,loc)
            cache={}
            for name,take in plans.items():
                r=evaluate(data,ix,take,levels,name,cache)
                records.append(dict(product=p,fold=fold,rep=rep,loc=loc,side=h,**r))
            for fixed in ("98","196","392","native"):
                key=rep+fixed if fixed!="native" else fixed
                take=np.full(len(ix)+56,fixed=="392",bool)
                r=evaluate(data,ix,take,panel(data,rep,loc,key),"fixed."+fixed,{})
                records.append(dict(product=p,fold=fold,rep=rep,loc=loc,side=h,**r))
    def cv(a):
        y=data[a+".s"][:16]
        return y.std()/y.mean()
    return records,cv(rep+"98")/cv(rep+"392")


def assign(frame,cvs):
    fixed=frame[frame.plan.isin(["fixed.98","fixed.392"])]
    out=[]
    for (fold,rep,loc),g in fixed.groupby(KEYS[:-1]):
        rank=sorted(P,key=lambda p:(-cvs[fold,rep,p],P.index(p)))
        both={(r["product"],r["plan"]):r for r in g.to_dict("records")}
        for a,h in enumerate(combinations(P,2)):
            selected=set(h)==set(rank[:2])
            for p in P:
                r=both[p,"fixed.392" if p in h else "fixed.98"]
                out.append(dict(r,plan=f"mix.{a:02}",cvflag=int(selected),high=int(p in h),cv=cvs[fold,rep,p]))
    return pd.DataFrame(out)


def macro(by):
    total=by.drop(columns=["product"]).groupby(KEYS).sum()
    g=by.groupby(KEYS)
    for col,den in (("R_half","tiny"),("R_micro","tiny"),("R_fp","neg"),("Rc_half","tiny"),
                    ("T_half","tiny"),("pure","tiny"),("random_half","tiny"),("random_fp","neg"),
                    ("query_half","tiny"),("strat_half","tiny"),("best","tiny"),("random_gain","tiny"),
                    ("strat_gain","tiny"),("k","n")):
        total["macro_"+col]=(by[col]/by[den]).groupby([by[k] for k in KEYS]).mean()
    assert (total.n==506).all() and (total.tiny==213).all() and (total.neg==231).all()
    for col in ("positions","attention"):
        total[col]/=506
    total["d"]/=12
    total["positive_products"]=g.random_gain.apply(lambda a:int((a>1.e-9).sum()))
    total["drop_one"]=total.random_gain-g.random_gain.max()
    return total.reset_index()


def main():
    model,source,prior=parents()[:3]
    assert read(model)["source"]==source
    names=read(model)["names"]
    node="DINO50a" if list(NAMES)==names else "DINO50b"
    allrows=[];cv={}
    for fold in range(8):
        for p in P:
            expired()
            data=files(source,p,fold)
            for rep in REPS:
                a,cv[fold,rep,p]=batch(source,model,p,fold,rep,data,names)
                allrows+=a
        print(fold,len(allrows),flush=True)
    f=pd.DataFrame(allrows)
    f.to_csv(OUT/"half.csv",index=False)
    by=f.drop(columns=["side"]).groupby(ASSIGN,as_index=False).sum()
    assert (by.tiny>0).all() and (by.neg>0).all()
    by.to_csv(OUT/"by.csv",index=False)
    out=macro(by)
    control=assign(by,cv)
    sets=macro(control.drop(columns=["cv","high","cvflag"]))
    sets["chosen"]=control.groupby(KEYS).cvflag.first().to_numpy()
    assert sets.chosen.sum()==32
    sets.to_csv(OUT/"mix.csv",index=False)
    control[control.cvflag==1].to_csv(OUT/"chosen.csv",index=False)
    # Fixed arms must recover every D43d endpoint under the same VH and alert rules.
    reference=pd.read_csv(parent_file(prior,"fixed-folds.csv")).set_index(["arm","fold"])
    reg=0
    for v in out[(out["loc"]=="vh")&out.plan.str.startswith("fixed.")].to_dict("records"):
        size=v["plan"].split(".")[-1]
        r=Route(588,12) if size=="native" else Route(784,11,3,11,int(size),v["rep"])
        old=reference.loc[(r.name,v["fold"])]
        for k,t in (("R_half","R30_half2048"),("R_fp","R30_fp"),("R_micro","R30_micro"),
                    ("Rc_half","R30c_half2048"),("T_half","T_half2048"),("pure","pure")):
            assert abs(v[k]-old[t])<1.e-9,(v[k],old[t])
        reg+=1
    assert reg==64
    out.to_csv(OUT/"macro.csv",index=False)
    combined=pd.concat([out,sets[sets.chosen==1].assign(plan="CV"),sets.groupby(KEYS[:-1],as_index=False).mean(numeric_only=True).assign(plan="CVrandom")],ignore_index=True)
    paired=combined.drop(columns=["fold","chosen"]).groupby(KEYS[1:])
    s=paired.mean()
    for key in ("random_gain","strat_gain","R_half","R_fp"):
        s[key+"_min"]=paired[key].min()
        s[key+"_max"]=paired[key].max()
        s[key+"_wins"]=paired[key].apply(lambda a:int((a>1.e-9).sum()))
    s=s.reset_index()
    s.to_csv(OUT/"summary.csv",index=False)
    dump_metrics([metric(node,"six-dev",r["rep"]+"."+r["plan"],"R30_half",r["R_half"],"items","summary.csv")
                  for r in s[s["loc"]=="vh"].to_dict("records")])
    save("summary.json",dict(inputs=parents(),checked=reg,arms=len(s),rows=len(f),random="preserve k within each test half plus d in the 56. query fixes 56. strat fixes 56 and label counts in test."))
if __name__=="__main__":
    main()
