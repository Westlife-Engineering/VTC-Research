"""NN01. Refit each source fold in image-stratified resamples. Never split an image."""
from collections import defaultdict
import numpy as np
from common import expired,save
from multitask.grade import bootstrap
from scorecard import parents,read,table
from askbudget.learning import strategies,design,cross,target,outcomes
from askbudget.replay import inputs
from askbudget.opportunity import TASKS


def sensitivity(panel,t,x,stored):
    choices,params=strategies(t,x)
    assert params==stored["weights"] and {a:v.tolist() for a,v in choices.items()}==stored["choices"]
    assert x["image"].tolist()==stored["images"]
    src=x["src"]
    draws=bootstrap(src.tolist())
    assert draws.shape==(4096,len(src))
    z=design(x["scores"],x["text"])
    bases={k:outcomes(x["low"],x["high"],choices[k]).sum(1) for k in ("entropy","low_gap")}
    bases.update(once49=x["low"].sum(1),once98=x["direct"].sum(1))
    summary=[]
    for key,d in (("transfer_gain",t),("same_gain",x)):
        y=target(d,"gain")
        w=design(d["scores"],d["text"])
        true=outcomes(x["low"],x["high"],choices[key]).sum(1)
        result=defaultdict(list)
        movement=[]
        for j,ix in enumerate(draws):
            if not j%128:
                expired()
            selected,_=cross(w,y,z,src,x["tie"],ix)
            move=outcomes(x["low"],x["high"],selected).sum(1)
            movement.append(np.mean(selected!=choices[key]))
            for ref,baseline in bases.items():
                result[ref].append((move[ix]-baseline[ix]).sum())
        for ref,v in result.items():
            lo,mid,hi=np.percentile(v,[2.5,50,97.5])
            summary.append(dict(panel=panel,rule=key,base=ref,point=(true-bases[ref]).sum(),
                                boot_mean=np.mean(v),median=mid,lo=lo,hi=hi,switch=np.mean(movement)))
    return summary


def main():
    t,x=inputs()
    run=parents()[4]
    assert read(run)["inputs"]==parents()[:4]
    saved=read(run,"state.json")
    summary=[]
    for panel in ("all","no_VisA"):
        ix=np.ones(len(x["src"]),bool) if panel=="all" else x["src"]!="VisA"
        subset=lambda d:{k:v[ix] for k,v in d.items()}
        summary+=sensitivity(panel,subset(t),subset(x),saved[panel])
    teacher=[]
    for model,v in (("3B",t),("7B",x)):
        for j,task in enumerate(TASKS):
            delta=target(v,"gain")[:,j]
            teacher.append(dict(model=model,task=task,n=len(delta),first=v["low"][:,j].sum(),
                   gain=(delta>0).sum(),loss=(delta<0).sum(),change=v["flip"][:,j].sum(),net=delta.sum()))
    table("refit.csv",summary)
    table("teachers.csv",teacher)
    save("summary.json",dict(inputs=parents(),models=["3B","7B"],bootstrap=4096,seed=2481,
                             repeated=True))


if __name__=="__main__":
    main()
