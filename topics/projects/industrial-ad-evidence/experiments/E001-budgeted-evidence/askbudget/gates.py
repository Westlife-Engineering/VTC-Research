"""NN02. Fit on MF, choose a single equal-length layout per MU image before regrading."""
import numpy as np

from common import expired,save
from scorecard import parents,table,metric,dump_metrics
from askbudget.learning import permutations
from askbudget.layout import train,half,expected,TASKS
from askbudget.layout_data import recover,grade

BOOT=4096
SEED=84247


def rules(data,target):
    predictions={}
    weights={}
    for model,goal,mode in [("3B","gain","all"),("7B","gain","all"),("3B","gain","omit"),
                  ("3B","gain","position"),("3B","absolute","all"),("3B","normal","all"),
                  ("3B","detail","all"),("3B","hit","all")]:
        t=data[model]
        k=".".join((model,goal,mode))
        predictions[k],weights[k]=train(t["x"],t["task"],t[goal],target["x"],target["task"],mode)
    predictions["peak"]=target["x"][:,0]
    return predictions,weights


def choices(pred,t):
    n=len(t["x"])
    actions=dict(mean=np.zeros(n,int),own=np.ones(n,int),switch=np.full(n,2))
    for name,score in pred.items():
        if name not in ("peak","3B.absolute.all"):
            actions[name+".positive"]=(score>0).astype(int)
        actions[name+".half"]=half(score,t["group"],t["tie"]).astype(int)
    return actions


def bootstrap(t):
    weight=np.zeros((BOOT,len(t["x"])))
    rng=np.random.default_rng(SEED)
    for src in sorted(set(t["source"])):
        idx=np.flatnonzero(t["source"]==src)
        groups,inverse=np.unique(t["cluster"][idx],return_inverse=True)
        nums=rng.multinomial(len(groups),np.full(len(groups),1/len(groups)),size=BOOT)[:,inverse]
        weight[:,idx]=nums*len(idx)/nums.sum(1,keepdims=True)
    assert np.allclose(weight.sum(1),len(t["x"])) and np.array_equal(weight[:,::2],weight[:,1::2])
    return weight


def apply(a,obs):
    return {k:v[np.arange(len(a)),a] for k,v in obs.items()}


def summary(t,obs,key,a,other):
    y=apply(a,obs)
    p=expected(t["group"],a)
    y0,y1=other
    sts=[]
    for name in ("all",*TASKS):
        pick=np.ones(len(a),bool) if name=="all" else t["task"]==name
        assert np.array_equal(pick[::2],pick[1::2])
        hit=y["hit"][pick]
        diff=hit-y1["hit"][pick]
        against=hit-y0["hit"][pick]
        row=dict(rule=key,task=name,images=len(hit),own=(a[pick]==1).sum(),hit=hit.sum(),
                 first=hit[:,0].sum(),valid=y["valid"][pick].sum(),tokens=y["tokens"][pick].sum(),
                 four=hit.reshape(-1,4).all(1).sum(),gap=y["gap"][pick].mean(),D=y["d"][pick].mean(),
                 win=(diff>0).sum(),loss=(diff<0).sum(),rescue=(against>0).sum(),drop=(against<0).sum())
        if key!="switch":
            for col in ("gap","hit","d"):
                exp=(y0[col]+p[:,None]*(y1[col]-y0[col]))[pick]
                x=y[col][pick]
                f=np.sum if col=="hit" else np.mean
                row["sh_"+col]=f(exp)
                row["net_"+col]=f(x-exp)
                if name=="all" and key.endswith(".half"):
                    assert np.isclose(f(exp),(f(y0[col])+f(y1[col]))*.5)
        sts.append(row)
    return sts


def compare(t,key,act,y,other,weight,perms):
    a,b=other
    prob=expected(t["group"],act)
    row=dict(rule=key)
    for k in ("hit","gap","d"):
        score=lambda v:v[k].sum(1) if k=="hit" else v[k].mean(1)/len(act)
        base,own,got=map(score,[a,b,y])
        expected_=base+prob*(own-base)
        random=base.sum()+act[perms]@(own-base)
        row[k+"_rand_lo"],row[k+"_rand_hi"]=np.percentile(random,[2.5,97.5])
        row[k+"_rand_ge"]=np.mean(random>=got.sum()-1.e-10)
        row[k+"_rand_mean"]=expected_.sum()
        for name,value in (("own",own),("sh",expected_)):
            delta=got-value
            v=k+"_"+name
            row[v]=delta.sum()
            row[v+"_lo"],row[v+"_hi"]=np.percentile(weight@delta,[2.5,97.5])
    return row


def main():
    ids=parents()
    data,t,overlap,batch=recover(ids)
    table("questions.csv",overlap)
    pred,w=rules(data,t)
    act=choices(pred,t)
    save("selected.json",dict(target=t["tie"].tolist(),fits=w,predictions={k:a.tolist() for k,a in pred.items()},
                               actions={k:a.tolist() for k,a in act.items()}))
    obs=grade(batch)
    other=[apply(act[k],obs) for k in ("mean","own")]
    ceilings={k:(obs[k][:,1]-obs[k][:,0]).mean(1) for k in ("hit","gap")}
    ceiling=choices({"perfect_"+k:v for k,v in ceilings.items()},t)
    act.update({k:a for k,a in ceiling.items() if k.startswith("perfect")})
    weight=bootstrap(t)
    perms=permutations(t["group"],BOOT,SEED+1)
    stats=[]
    paired=[]
    metrics=[]
    for key,a in act.items():
        expired()
        rows=summary(t,obs,key,a,other)
        stats.extend(rows)
        row=rows[0]
        if "." in key and not key.startswith("perfect"):
            paired.append(compare(t,key,a,apply(a,obs),other,weight,perms))
        if not key.startswith("perfect"):
            metrics.append(metric("mmad.gate","mmad",key,"hits",row["hit"],"count","gate.csv"))
    table("gate.csv",stats)
    table("gatepaired.csv",paired)
    teach=[]
    for k in ("all",*TASKS):
        idx=np.ones(len(t["task"]),bool) if k=="all" else t["task"]==k
        for model,trainset in data.items():
            mask=np.ones(len(trainset["task"]),bool) if k=="all" else trainset["task"]==k
            teach.append(dict(model=model,task=k,train=mask.sum(),train_gain=trainset["gain"][mask].mean(),
                         train_hit=trainset["hit"][mask].mean(),images=idx.sum(),
                         test_gain=ceilings["gap"][idx].mean(),test_hit=ceilings["hit"][idx].mean(),
                         pred=pred[model+".gain.all"][idx].mean()))
    table("gatelearn.csv",teach)
    dump_metrics(metrics)
    save("summary.json",dict(inputs=ids,draws=BOOT,seed=SEED,n=len(t["tie"]),train=len(data["3B"]["x"]),
                             groups=len(set(t["cluster"])),rules=list(act)))


if __name__=="__main__":
    main()
