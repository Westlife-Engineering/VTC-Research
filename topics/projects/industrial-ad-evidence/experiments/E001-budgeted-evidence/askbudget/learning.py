"""NN01. A fixed linear head on initial four-question reads. No teacher features at test."""
import numpy as np

from askbudget.opportunity import TASKS,choose

ALPHA=.2
GOALS=("gain","error","flip")


def initial(scores,text):
    a=np.asarray(scores,dtype=float)
    assert a.shape==(len(a),4,4) and text.shape==a.shape[:2]
    assert np.isfinite(a).all() and np.min(text)>0
    logits=np.sort(a,axis=2)
    gap=logits[:,:,3]-logits[:,:,2]
    exponent=np.exp(logits-logits[:,:,3:])
    p=exponent/exponent.sum(2,keepdims=True)
    entropy=-(p*np.log(p.clip(min=1.e-200))).sum(2)/np.log(4)
    return gap,entropy


def center(x):
    return x-x.mean(1,keepdims=True)


def design(scores,text):
    gap,entropy=initial(scores,text)
    u=center(np.stack((np.log1p(gap),entropy,np.log(text)),2))
    task=np.tile(np.eye(4),(len(scores),1,1))
    x=np.concatenate((u,task,task*u[:,:,:1],task*u[:,:,1:2]),2)
    assert x.shape==(len(scores),4,15)
    return center(x)


def target(sample,goal):
    if goal=="gain":
        return sample["high"]-sample["low"]
    if goal=="error":
        return 1-sample["low"]
    assert goal=="flip"
    return sample["flip"]


def fit(x,y):
    y=center(y)
    assert x.shape[:2]==y.shape and y.shape[1]==4
    std=np.sqrt(np.mean(x**2,axis=(0,1)))
    std[std<1e-12]=1.
    v=x.reshape(-1,x.shape[-1])/std
    beta=np.linalg.solve(v.T@v+ALPHA*len(v)*np.eye(v.shape[-1]),v.T@y.reshape(-1))
    return beta/std


def cross(x,y,z,sources,tie,idx=None):
    assert x.shape==z.shape and y.shape==tie.shape==z.shape[:2]
    if idx is None:
        idx=np.arange(len(y))
    folds={}
    decision=np.full(len(y),-1)
    for hold in sorted(set(sources)):
        train=idx[sources[idx]!=hold]
        test=np.flatnonzero(sources==hold)
        assert len(set(train)&set(test))==0 and len(train)>0
        beta=fit(x[train],y[train])
        folds[hold]=beta
        decision[test]=choose(z[test]@beta,tie[test])
    assert (decision>=0).all() and (decision<4).all()
    return decision,folds


def strategies(teacher,student):
    src=student["src"]
    tie=student["tie"]
    z=design(student["scores"],student["text"])
    g,e=initial(student["scores"],student["text"])
    out={"low_gap":choose(-g,tie),"entropy":choose(e,tie),"long":choose(student["text"],tie)}
    for j,key in enumerate(TASKS):
        out["always_"+key]=np.full(len(src),j)
    weights={}
    for label,d in (("transfer",teacher),("same",student)):
        assert np.array_equal(src,d["src"])
        x=design(d["scores"],d["text"])
        for goal in GOALS:
            y=target(d,goal)
            key=label+"_"+goal
            out[key],params=cross(x,y,z,src,tie)
            weights[key]={s:v.tolist() for s,v in params.items()}
        # Task-only baseline uses no candidate scores from the held source.
        out[label+"_task"]=choose(np.stack([target(d,"gain")[src!=s].mean(0) for s in src]),tie)
    out["oracle"]=choose(target(student,"gain"),tie)
    return out,weights


def outcomes(low,high,act):
    assert low.shape==high.shape==(len(act),4)
    use=np.arange(4)[None,:]==act[:,None]
    assert (use.sum(1)==1).all()
    return np.where(use,high,low)


def permutations(src,draws,seed):
    rng=np.random.default_rng(seed)
    p=np.empty((draws,len(src)),int)
    for s in sorted(set(src)):
        i=np.flatnonzero(src==s)
        p[:,i]=i[np.argsort(rng.random((draws,len(i))),axis=1)]
    assert np.all(src[p]==src[None,:])
    return p


def fixed_null(src,act,outcome):
    """Exact expectation per group for exchangeable assignment with action counts fixed."""
    expected=np.zeros(len(src))
    for s in sorted(set(src)):
        g=src==s
        probs=np.bincount(act[g],minlength=4)/g.sum()
        expected[g]=outcome[g]@probs
    return expected
