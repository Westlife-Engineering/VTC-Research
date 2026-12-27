"""Conditional winner diagnostics. No refitting or searching over model hyperparameters."""
from itertools import combinations
import numpy as np
import pandas as pd
from common import OUT,expired,parent_file,save
from scorecard import read,parents,table
from selectioncost.prepare import RULES,SHORT,P

EPS=1.e-10
SIZES=(6,1,5,3)


def partition(n,k):
    """All ordered choices of k selection products. k=n holds products unchanged."""
    s=np.asarray(list(combinations(range(n),k)))
    use=np.zeros((len(s),n),bool)
    use[np.arange(len(s))[:,None],s]=True
    return use,~use if k<n else use.copy()


def aggregate(a,den,mask,equal=False):
    # input [.., product, arm, metric], output [.., split, arm, metric]
    if equal:
        a=a/den[:,None,:]
        norm=mask.sum(1)[:,None]
    else:
        norm=mask@den
    return 100*np.einsum("sp,...pam->...sam",mask.astype(float),a)/norm[:,None,:]


def choose(u,guard=False,allowed=None):
    v=u[...,0]
    eligible=(u[...,1]<=u[...,0:1,1]+EPS) if guard else np.ones_like(v,bool)
    if allowed is not None:
        assert allowed[0]
        eligible&=allowed
    peak=np.where(eligible,v,-np.inf).max(-1,keepdims=True)
    winners=eligible&(v>=peak-EPS)
    return winners/winners.sum(-1,keepdims=True)


def advantage(v):
    return v-v[...,:1,:]


def weighted(w,a):
    return (w*a).sum(-1)


def study(a,b,w,costs):
    y=advantage(a)
    z=advantage(b)
    x=weighted(w,y[...,0])
    d=weighted(w,z[...,0])
    regret=z[...,0].max(-1)-d
    assert np.min(regret)>-EPS
    selected=y[...,0]>EPS
    positive=weighted(w,selected)
    success=weighted(w,selected&(z[...,0]>EPS))
    fail=weighted(w,selected&(z[...,0]<-EPS))
    tie=positive-success-fail
    return dict(apparent=x,verified=d,decay=x-d,regret=regret,
        fp_apparent=weighted(w,y[...,1]),fp_verified=weighted(w,z[...,1]),
        fp_up=weighted(w,z[...,1]>EPS),pair_win=weighted(w,z[...,0]>EPS),
        pair_loss=weighted(w,z[...,0]<-EPS),win_mass=positive,
        keep=success,reverse=fail,tie=tie,baseline=w[...,0],
        uniform=z[...,0].mean(-1),quote=weighted(w,costs),top_again=weighted(w,z[...,0]>=z[...,0].max(-1,keepdims=True)-EPS))


def summarize(v):
    row={k:float(x.mean()) for k,x in v.items()}
    total=row["win_mass"]
    for key in ("keep","reverse","tie"):
        row[key+"_conditional"]=row[key]/total if total>EPS else np.nan
    return row


def main():
    job=parents()[0]
    assert tuple(read(job)["arms"])==SHORT
    with np.load(parent_file(job,"panel.npz")) as f:
        data,cost,den=f["counts"],f["costs"],f["denominators"]
    assert list(den.sum(0))==[213,231]
    # Every row is an average over the indicated selection/test split.
    pairs=[(x,x) for x in RULES]+[(r,"R30") for r in RULES if r!="R30"]+[("R30","R30c")]
    sheets=[];prob=[];detail=[];rank=[]
    for size in SIZES:
        expired()
        sel,test=partition(len(P),size)
        for case in ("pooled","macro","guard"):
            s,t=[aggregate(data,den,m,case=="macro") for m in (sel,test)]
            for r1,r2 in pairs:
                if case=="guard" and r1 in ("M14","pure"):
                    continue
                x=s[RULES.index(r1)]
                y=t[RULES.index(r2)]
                same=s[RULES.index(r2)]
                w=choose(x,case=="guard")
                for group,src in (("zero",[0]),("all",range(8))):
                    options=["bank"]+(["product","both"] if size<6 else [])
                    for change in options:
                        left,right=zip(*[(f,g) for f in src for g in range(8) if (g==f)==(change=="product")])
                        x1=x[list(left)]
                        y1=(same if change=="bank" else y)[list(right)]
                        w1=w[list(left)]
                        item=dict(size=size,selection=group,method=case,change=change,choose=r1,score=r2)
                        v=study(x1,y1,w1,cost)
                        sheets.append(dict(**item,splits=len(sel)*len(left),**summarize(v)))
                        if r1==r2=="R30" and case=="pooled":
                            for j,k in enumerate(SHORT):
                                votes=w1[...,j]
                                valid=votes.sum()>EPS
                                gp=advantage(y1)[...,j,0]
                                prob.append(dict(**item,arm=k,freq=votes.mean(),
                                    after=(gp*votes).sum()/votes.sum() if valid else None))
                if case=="pooled" and r1 in ("T","R30","R30c","M14") and r2=="R30":
                    for i,m in enumerate(sel):
                        chosen="/".join(SHORT[j] for j in np.flatnonzero(w[0,i]))
                        row=dict(size=size,choose=r1,pick=chosen,part="+".join(np.array(P)[m]))
                        for tag,a in (("selected",x[0:1,i]),("bank",same[1:,i]),("partonly",y[:1,i]),("both",y[1:,i])):
                            delta=advantage(a)
                            row[tag+"_gain"]=weighted(w[0,i],delta[...,0]).mean()
                            row[tag+"_fp"]=weighted(w[0,i],delta[...,1]).mean()
                        detail.append(row)
            if size==6 and case=="pooled":
                for ri,rule in enumerate(RULES):
                    for j,k in enumerate(SHORT):
                        u=s[ri,:,0,j]
                        delta=advantage(s[ri,:,0])[:,j]
                        rank.append(dict(rule=rule,arm=k,quote=cost[j],original=u[0,0],original_fp=u[0,1],
                                     gain=delta[0,0],other=u[1:,0].mean(),other_fp=u[1:,1].mean(),
                                     gain_other=delta[1:,0].mean(),positive_other=(delta[1:,0]>EPS).sum(),
                                     overall=u[:,0].mean(),all_fp=u[:,1].mean()))
    table("selection.csv",sheets)
    table("choice.csv",prob)
    table("initial.csv",detail)
    table("rank.csv",rank)
    save("summary.json",dict(inputs=parents(),rows=len(sheets),arms=SHORT,rules=pairs,seed=None,
         basis="Rates per 100 tiny and 100 normal. All ordered holdout groups, equal probability for tied winners."))


if __name__=="__main__":
    main()
