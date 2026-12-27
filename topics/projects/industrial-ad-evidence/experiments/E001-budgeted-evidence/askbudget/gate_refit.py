"""NN02. Bind reference-connected training images and refit without access to target labels."""
import numpy as np
from common import expired,save
from multitask.grade import bootstrap
from scorecard import parents,read,table
from askbudget.overlap import components,union
from askbudget.gates import choices,rules,bootstrap as resample,BOOT
from askbudget.layout import train,half,expected,TASKS
from askbudget.layout_data import grade,recover


def draws(scope,data):
    links=read(scope,"links.json")
    groups=np.array(components([union([links["matched"][im]]) for im in links["mf"]]))
    assert np.array_equal(data["task"],np.tile(TASKS,len(groups)))
    src=data["source"][::4]
    assert np.array_equal(data["source"],np.repeat(src,4))
    ix=[np.flatnonzero(groups==g) for g in sorted(set(groups))]
    assert all(len(set(src[i]))==1 for i in ix)
    matrix=bootstrap([src[i[0]] for i in ix])
    assert len(matrix)==BOOT
    return ix,matrix


def check(t,stored,data):
    raw,params=rules(data,t)
    act=choices(raw,t)
    assert stored["fits"]==params
    assert stored["target"]==t["tie"].tolist()
    assert {k:a.tolist() for k,a in raw.items()}==stored["predictions"]
    assert {k:a.tolist() for k,a in act.items()}==stored["actions"]
    return act


def main():
    ids=parents()
    assert read(ids[3])["inputs"]==ids[:3]
    data,t,_,batch=recover(ids)
    act=check(t,read(ids[3],"selected.json"),data)
    teacher=data["3B"]
    ix,matrix=draws(ids[1],teacher)
    grades=grade(batch)
    gain=grades["hit"][:,1].sum(1)-grades["hit"][:,0].sum(1)
    scale=grades["gap"][:,1].mean(1)-grades["gap"][:,0].mean(1)
    peak=act["peak.half"]
    shuffled=resample(t)
    out=[]
    for goal,mode in (("gain","all"),("gain","omit"),("detail","all")):
        stats={key:[] for key in ("positive","half")}
        for i,sample in enumerate(matrix):
            if i%128==0:
                expired()
            images=np.concatenate([ix[u] for u in sample])
            rows=(4*images[:,None]+np.arange(4)).ravel()
            score,_=train(teacher["x"][rows],teacher["task"][rows],teacher[goal][rows],t["x"],t["task"],mode)
            for rule,selected in (("positive",score>0),("half",half(score,t["group"],t["tie"]))):
                a=selected.astype(int)
                name=".".join(["3B",goal,mode,rule])
                v=a-1
                exp=expected(t["group"],a)
                stats[rule].append(dict(switch=(a!=act[name]).mean(),n=a.sum(),own=gain@v,peak=gain@(a-peak),
                     shuffle=gain@(a-exp),gap=scale@v/len(a),joint=(gain*v)@shuffled[i]))
        for rule,values in stats.items():
            name=".".join(["3B",goal,mode,rule])
            row=dict(rule=name,draws=BOOT,train_groups=len(ix),point=gain@(act[name]-1))
            for k in values[0]:
                v=np.array([u[k] for u in values])
                row[k]=v.mean()
                row[k+"_lo"],row[k+"_hi"]=np.percentile(v,[2.5,97.5])
            out.append(row)
    table("gaterefit.csv",out)
    save("summary.json",dict(inputs=ids,draws=BOOT,training_groups=len(ix),max_size=max(map(len,ix)),
                             seed_train=2481,seed_test=84247))


if __name__=="__main__":
    main()
