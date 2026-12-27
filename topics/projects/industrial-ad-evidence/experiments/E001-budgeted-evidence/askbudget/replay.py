"""NN01. Score existing generated answers under a fixed four-question budget."""
import csv
import numpy as np
from common import expired,parent_file,save,sha
from multitask.grade import collect,bootstrap
from multitask.release import SOURCES
from scorecard import metric,dump_metrics,parents,read,table
from askbudget.opportunity import restore,gather,tally,TASKS
from askbudget.learning import (strategies,permutations,fixed_null,target,cross,outcomes,
                                 design,ALPHA)


def inputs():
    score,mk,scope,tests=parents()[:4]
    assert read(scope)["go"] and read(scope)["inputs"]==[score] and read(tests)["tests"] in (6,11)
    assert read(score)["inputs"][1]==mk
    q3,q7=read(mk)["inputs"][:2]
    assert q7==read(score)["inputs"][2]
    x=restore(score)
    with parent_file(scope,"opportunity.csv").open() as f:
        for actual,r in zip(tally(x),csv.DictReader(f),strict=True):
            assert {k:str(v) for k,v in actual.items()}==r
    data,model=collect(read(q3)["inputs"][:-1])
    assert model=="3B" and len(data)==144
    teacher=gather(data)
    for field in ("image","src","tie","text"):
        assert np.array_equal(teacher[field],x[field]),field
    for d,name in ((x,"7B"),(teacher,"3B")):
        with parent_file(mk,"transitions.csv").open() as f:
            prior={z["level"]:z for z in csv.DictReader(f)
                    if z["arm"]=="mean" and z["model"]==name and z["kind"]=="task"}
        for j,k in enumerate(TASKS):
            for key,column in (("low","low"),("high","high"),("flip","changed")):
                assert d[key][:,j].sum()==int(prior[k][column])
    return teacher,x


def direct(x,k):
    d=dict(once49=("low",49),once98=("direct",98),once196=("high",196))
    var,width=d[k]
    return x[var],width*x[var].size,0,x[var+"_tokens"].sum()


def decisions(x,act):
    mask=np.arange(4)[None,:]==act[:,None]
    final=outcomes(x["low"],x["high"],act)
    return final,392*len(final),x["text"][mask].sum(),x["low_tokens"].sum()+x["high_tokens"][mask].sum()


def nulls(x,act,p):
    src=x["src"]
    d=target(x,"gain")
    total=x["low"].sum(1)
    whole=(total[:,None]+d==4).astype(int)
    row=np.arange(len(d))[None,:]
    options=act[p]
    net=d[row,options].sum(1)
    complete=whole[row,options].sum(1)
    y=fixed_null(src,act,d)
    z=fixed_null(src,act,whole)
    lo,hi=np.percentile(net,[2.5,97.5])
    return dict(shuffle=y.sum(),whole_shuffle=z.sum(),sh_low=lo,sh_high=hi,
                sampled=net.mean(),whole_sampled=complete.mean(),
                ge=np.mean(net>=d[np.arange(len(d)),act].sum()))


def replay(tag,t,x):
    actions,weights=strategies(t,x)
    src=x["src"]
    n=len(src)
    assert n in (72,96)
    p=permutations(src,4096,82041)
    idx=bootstrap(src.tolist())
    ledger=[]
    strata=[]
    deltas=[]
    prints={}
    ans={}
    for key in ("once49","once98","once196",*actions):
        mutable=key in actions
        act=actions.get(key,np.full(n,-1))
        final,vis,extra,generation=decisions(x,act) if mutable else direct(x,key)
        ans[key]=final
        mask=np.arange(4)[None,:]==act[:,None]
        if mutable:
            assert mask.sum()==n and vis==392*n and n>0
        low=x["low"]
        tot=final.sum(1)
        h=tot-low.sum(1)
        modal=dict(panel=tag,rule=key,images=n,n=4*n)
        hits=int(tot.sum())
        possible=target(x,"gain")
        null=nulls(x,act,p) if mutable else {}
        ledger.append(dict(**modal,calls=int(mask.sum()),hit=hits,all4=(tot==4).sum(),gain=(final>low).sum(),
             loss=(final<low).sum(),net=h.sum(),answer_changes=x["flip"][mask].sum() if mutable else "",
             change_vs98=hits-x["direct"].sum(),visual=vis,repeat=extra,text=x["text"].sum()+extra,
             prefill=vis+x["text"].sum()+extra,generated=generation,
             over_shuffle=(h.sum()-null["shuffle"]) if mutable else "",**null))
        if mutable:
            prints[key]=act.tolist()
        for kind,col in (("source",SOURCES),("task",TASKS)):
            for j,g in enumerate(col):
                if kind=="source" and not (src==g).any():
                    continue
                b=np.broadcast_to(((src==g)[:,None] if kind=="source" else np.arange(4)[None,:]==j),low.shape)
                strata.append(dict(panel=tag,rule=key,kind=kind,group=g,n=b.sum(),calls=mask[b].sum(),
                        first=low[b].sum(),end=final[b].sum(),gain=(final[b]>low[b]).sum(),
                        loss=(final[b]<low[b]).sum(),net=(final[b]-low[b]).sum(),
                        direct=x["direct"][b].sum(),delta=(final[b]-x["direct"][b]).sum()))
    assert ans["oracle"].sum()==x["low"].sum()+possible.max(1).sum()
    for key in ("transfer_gain","same_gain","low_gap","entropy"):
        for baseline,b in ans.items():
            if key==baseline:
                continue
            d=ans[key].sum(1)-b.sum(1)
            dc=ans[key].all(1).astype(int)-b.all(1).astype(int)
            lo,hi=np.percentile(d[idx].sum(1),[2.5,97.5])
            deltas.append(dict(panel=tag,rule=key,base=baseline,delta=d.sum(),lo=lo,hi=hi,
                      image_up=(d>0).sum(),image_down=(d<0).sum(),all4=dc.sum(),
                      unique=(ans[key]>b).sum(),lost=(ans[key]<b).sum(),
                      common_choice=(actions[key]==actions[baseline]).sum() if baseline in actions else ""))
    call=possible.sum()/4
    uniform=dict(panel=tag,n=n*4,images=n,net=call,hit=x["low"].sum()+call,
               all4=(x["low"].sum(1)[:,None]+possible==4).sum()/4,gain=(possible>0).sum()/4,
               loss=(possible<0).sum()/4,repeat=x["text"].sum()/4,generated=x["low_tokens"].sum()+x["high_tokens"].sum()/4)
    return ledger,strata,deltas,uniform,dict(choices=prints,weights=weights,images=x["image"].tolist())


def main():
    t,x=inputs()
    history={}
    metrics=[]
    groups={n:[] for n in ("ledger","strata","paired","uniform")}
    for tag in ("all","no_VisA"):
        ix=np.ones(len(x["src"]),bool) if tag=="all" else x["src"]!="VisA"
        subset=lambda d:{k:v[ix] for k,v in d.items()}
        a,b,c,d,state=replay(tag,subset(t),subset(x))
        history[tag]=state
        for k,r in zip(groups,(a,b,c,[d]),strict=True):
            groups[k].extend(r)
        for row in a:
            metrics.append(metric("mmad.NN01."+tag,"mmad","7B."+row["rule"],"correct",row["hit"],"count","ledger.csv"))
    for k,rows in groups.items():
        table(k+".csv",rows)
    save("state.json",history)
    dump_metrics(metrics)
    save("summary.json",dict(inputs=parents(),images=96,tasks=TASKS,alpha=ALPHA,bootstrap=4096,seed=2481,
                             shuffle_seed=82041,folds=SOURCES,models=["3B","7B"]))


if __name__=="__main__":
    main()
