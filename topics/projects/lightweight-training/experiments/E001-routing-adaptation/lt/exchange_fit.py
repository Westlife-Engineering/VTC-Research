"""Y1. Cross-product holdout for frozen single-exchange utility. No development inputs."""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np

from .exchange import ARMS, FEATURES, FIELDS, N, ROUTE_SHA
from .locks import ROOT, digest

BUDGETS=(16,64)
ADAPTERS=("m512","e1_map")
RIDGE=.05
PRIOR=("in_rank","out_rank",*FEATURES[-4:])
SEED=20261228
VERSION="Y1-exchange-regression-v1"


def fold_ids(products):
    key=lambda x:sha256(("exchange/20261228/"+str(x)).encode()).digest()
    cats=sorted(set(products),key=key)
    if len(cats)<6:
        raise ValueError("need at least six products")
    mapping={name:j%6 for j,name in enumerate(cats)}
    return np.array([mapping[name] for name in products])


def scores(data, weights):
    """Predict at most eight mutually compatible changes with a pre-fitted linear head."""
    x=np.asarray(data,dtype=np.float64)
    if x.shape[-2:]!=(N,len(FEATURES)) or not np.isfinite(x).all():
        raise ValueError("bad exchange descriptors")
    beta=np.array(weights["beta"],dtype=np.float64)
    if beta.shape!=(len(FEATURES),) or not np.isfinite(beta).all():
        raise ValueError("bad exchange coefficients")
    y=x@beta+float(weights["bias"])
    if not np.isfinite(y).all():
        raise ValueError("nonfinite predicted gains")
    return y


def linear(x,y,feature_names=FEATURES,center=False):
    data=x.reshape(-1,x.shape[2])
    if tuple(x.shape[1:])!=(N,len(FEATURES)) or y.shape!=x.shape[:2]:
        raise ValueError("expected a utility for each training challenge")
    if not np.isfinite(data).all() or not np.isfinite(y).all() or len(y)==0:
        raise ValueError("invalid fitting data")
    idx=np.array([FEATURES.index(f) for f in feature_names])
    if center:
        # Relative ranking only. Absolute "stop" comes from the full model.
        data=(x-x.mean(1,keepdims=True)).reshape(-1,x.shape[2])
        y=y-y.mean(1,keepdims=True)
    v=data[:,idx]
    mean=v.mean(0)
    std=v.std(0)
    std[std<1e-6]=1.
    v=(v-mean)/std
    mat=v.T@v/len(v)+RIDGE*np.eye(len(idx))
    raw=np.linalg.solve(mat,v.T@(y.ravel()-y.mean())/len(v))
    theta=np.zeros(len(FEATURES))
    theta[idx]=raw/std
    return dict(beta=theta.tolist(),bias=float(y.mean()-mean@theta[idx]))


def models(x,y,permuted):
    if not np.array_equal(np.sort(permuted,axis=1),np.sort(y,axis=1)):
        raise ValueError("negative control must preserve the eight gains of each object")
    fixed=np.zeros(len(FEATURES))
    # An index-specific mean is stored separately. Index is the fixed challenge number.
    return dict(full=linear(x,y),within=linear(x,y,center=True),
                rank=linear(x,y,PRIOR),random_labels=linear(x,permuted),
                fixed=dict(index_mean=y.mean(0).tolist(),beta=fixed.tolist(),bias=0.))


def estimates(x, model):
    if "index_mean" in model:
        return np.broadcast_to(np.asarray(model["index_mean"]),x.shape[:2])
    return scores(x,model)


def oof(x,y,products):
    x,y=np.asarray(x,float),np.asarray(y,float)
    fold=fold_ids(products)
    if len(fold)!=len(x) or x.shape[:2]!=y.shape:
        raise ValueError("misaligned workpieces")
    rng=np.random.default_rng(SEED)
    shuffled=np.take_along_axis(y,np.stack([rng.permutation(N) for _ in y]),axis=1)
    output={}
    for j in range(6):
        test=fold==j
        fitted=models(x[~test],y[~test],shuffled[~test])
        for name,model in fitted.items():
            output.setdefault(name,np.full_like(y,np.nan))[test]=estimates(x[test],model)
    for array in output.values():
        if not np.isfinite(array).all():
            raise ValueError("incomplete holdout")
    return fold,output,models(x,y,shuffled)


def decision(p,*,stop):
    if p.ndim!=2 or p.shape[1]!=N or not np.isfinite(p).all():
        raise ValueError("invalid predicted gain")
    j=p.argmax(1)+1
    if stop:
        j[p.max(1)<=0]=0
    return j


def resample(groups,draws,seed):
    names,index=np.unique(groups,return_inverse=True)
    rng=np.random.default_rng(seed)
    return rng.multinomial(len(names),np.full(len(names),1./len(names)),draws),index


def mean_ci(x,boot):
    counts,index=boot
    x=np.asarray(x,float)
    if len(x)!=len(index) or x.ndim!=1 or not np.isfinite(x).any() or np.isinf(x).any():
        raise ValueError("bad intervals")
    used=np.isfinite(x)
    total=counts@np.bincount(index[used],weights=x[used],minlength=counts.shape[1])
    n=counts@np.bincount(index[used],minlength=counts.shape[1])
    q=np.quantile(total[n>0]/n[n>0],[.025,.975])
    return dict(n=int(used.sum()),mean=float(x[used].mean()),lo=float(q[0]),hi=float(q[1]),
                up=int((x[used]>0).sum()),down=int((x[used]<0).sum()))


def correlation(x,y):
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("nonfinite pairs")
    centered=lambda a:a-a.mean(axis=1,keepdims=True)
    def rho(a,b):
        a,b=a.ravel(),b.ravel()
        return float(np.corrcoef(a,b)[0,1]) if a.std()>1e-10 and b.std()>1e-10 else None
    return dict(raw=rho(x,y),within=rho(centered(x),centered(y)),
                mean=rho(x.mean(1),y.mean(1)),mae=float(abs(x-y).mean()),
                same_sign=float(((x*y)>0).mean()),tie=float(((x==0)|(y==0)).mean()))


def evaluations(raw,positive):
    # All values have shape [workpiece, arm, presentation, field].
    ce,hit=raw["ce"],raw["hits"]
    none=~positive
    m=dict(utility=-ce.mean((2,3)),accuracy=hit.mean((2,3)),
           both_complete=hit.min((2,3)),singles=hit.min(3).mean(2))
    for f,field in enumerate(FIELDS):
        m["utility_"+field]=-ce[...,f].mean(2)
        m["hit_"+field]=hit[...,f].mean(2)
        if f:
            m["specific_"+field]=raw["specific_hits"][...,f].mean(2)
            m["spec_utility_"+field]=-raw["specific_ce"][...,f].mean(2)
            m["visible_hit_"+field]=np.where(positive[:,None],m["hit_"+field],np.nan)
        for sub,mask in (("visible",positive),("nonvisible",none)):
            m[sub+"_alarm_"+field]=np.where(mask[:,None],raw["alarm"][...,f].mean(2),np.nan)
    return m


def gain(u):
    return u[:,1:]-u[:,[0]]


def policies(prediction,g):
    m=dict(parent=np.zeros(len(g),dtype=np.int64))
    for name,p in prediction.items():
        m[name]=decision(p,stop=False)
        if name!="within":
            m[name+"_stop"]=decision(p,stop=True)
    m["upper"]=decision(g,stop=True)
    return m


def impacts(key,values,chosen,ref,boot):
    use=np.arange(len(boot[1]))
    out=[]
    for name,js in chosen.items():
        for base in ref:
            if base==name:
                continue
            j0=chosen[base]
            for metric,measurement in values.items():
                a=measurement[use,j0].astype(float)
                b=measurement[use,js].astype(float)
                delta=mean_ci(b-a,boot)
                out.append(dict(**key,policy=name,base=base,metric=metric,edits=int((js>0).sum()),
                                baseline=float(np.nanmean(a)),value=float(np.nanmean(b)),**delta))
    return out


def analyze(values,rows,draws=2000):
    products=np.asarray([r["category"] for r in rows])
    positive=np.asarray([r["visibility"]=="visible" for r in rows])
    boot=resample(products,draws,SEED)
    observed,utility,models_by_arm={},{},{}
    results,associations=[],[]
    details={}
    for i,k in enumerate(BUDGETS):
        for j,ad in enumerate(ADAPTERS):
            key=f"{k}_{ad}"
            raw={name:arr[i,j] for name,arr in values.items() if name!="features"}
            metrics=evaluations(raw,positive)
            utility[key]=g=gain(metrics["utility"])
            train_x=values["features"][i]
            fold,prediction,weights=oof(train_x,g,products)
            assert len({p for p,f in zip(products,fold,strict=True) if f==0})>0
            models_by_arm[key]=weights
            observed[key]=prediction
            details[key+"_gain"]=g
            details["fold"]=fold
            for label,p in prediction.items():
                details[key+"_"+label]=p
                associations.append(dict(target=key,source="oof_"+label,**correlation(p,g)))
            ce=-raw["ce"].mean(3)
            associations.append(dict(target=key,source="order_corr",
                                     **correlation(gain(ce[:,:,0]),gain(ce[:,:,1]))))
            for f,field in enumerate(FIELDS):
                a=-raw["ce"][...,f]
                associations.append(dict(target=key,source=field+"_order_corr",
                                         **correlation(gain(a[:,:,0]),gain(a[:,:,1]))))
            comparison=policies(prediction,g)
            # One swap optimizes the first presentation and gets evaluated on the other.
            for side in (0,1):
                best=decision(gain(ce[:,:,side]),stop=True)
                other=ce[:,:,1-side]
                results.append(dict(target=key,policy="upper_order_"+str(side),base="parent",
                                    metric="opposite_order_utility",edits=int((best>0).sum()),
                                    baseline=float(other[:,0].mean()),value=float(other[np.arange(len(best)),best].mean()),
                                    **mean_ci(other[np.arange(len(best)),best]-other[:,0],boot)))
            results.extend(impacts(dict(target=key),metrics,comparison,
                                   ("parent","fixed","rank","random_labels"),boot))
            # Descriptive unselected, post-hoc fixed challenges. Never use for fitting.
            choices={"parent":comparison["parent"],**{arm:np.full(len(rows),i)
                       for i,arm in enumerate(ARMS[1:],1)}}
            results.extend(impacts(dict(target=key),metrics,choices,("parent",),boot))
    for key,g in utility.items():
        other=key.split("_",1)[0]+("_m512" if key.endswith("_map") else "_e1_map")
        associations.append(dict(target=key,source="measured_"+other,**correlation(utility[other],g)))
        associations.append(dict(target=key,source="oof_other_"+other,**correlation(observed[other]["full"],g)))
    return results,associations,details,models_by_arm


def read_audit(directory):
    folder=directory.resolve()
    if folder.parent!=(ROOT/"scores").resolve() or not folder.name.startswith("exchange-audit-"):
        raise ValueError("expected registered Y1 exchange audit")
    meta=json.loads((folder/"summary.json").read_bytes())
    cfg=Path(__file__).resolve().parents[1]/"configs/y1.json"
    assert not meta["preflight"] and meta["route"]==ROUTE_SHA and meta["scope"]=="route"
    assert meta["config"]==digest(cfg) and meta["budgets"]==list(BUDGETS) and meta["fields"]==list(FIELDS)
    assert meta["adapters"]==list(ADAPTERS) and meta["arms"]==list(ARMS) and meta["features"]==list(FEATURES)
    assert meta["orders"]==["original","shift"] and meta["audit"]["predictions"]==165888
    assert meta["outputs"]["arrays.npz"]==digest(folder/"arrays.npz")
    from .routes_map_extract import panel
    rows=panel()
    with np.load(folder/"arrays.npz",allow_pickle=False) as archive:
        value=dict(archive.items())
    assert value["features"].shape==(2,768,8,len(FEATURES))
    for name in ["ce","hits","specific_ce","specific_hits","alarm"]:
        assert value[name].shape==(2,2,768,9,2,3)
    return value,rows


def run(directory,out,draws):
    if (os.environ.get("CUDA_VISIBLE_DEVICES")!="" or out.parent.resolve()!=(ROOT/"scores").resolve()
            or not out.name.startswith("exchange-fit-") or draws<=0):
        raise ValueError("invalid training screen")
    raw,rows=read_audit(directory)
    out.mkdir(exist_ok=False)
    effects,associations,details,weights=analyze(raw,rows,draws)
    for name,table in (("changes",effects),("associations",associations)):
        with (out/(name+".csv")).open("x",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(table[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(table)
    np.savez_compressed(out/"holdout.npz",**details)
    with (out/"models.json").open("x") as f:
        json.dump(dict(version=VERSION,source=digest(directory/"summary.json"),fits=weights,
                       features=FEATURES,ridge=RIDGE),f,allow_nan=False,indent=2)
    outputs={p.name:digest(p) for p in sorted(out.iterdir())}
    info=dict(command=sys.argv,source=digest(directory/"summary.json"),seed=SEED,draws=draws,outputs=outputs,
              files={p:digest(Path(__file__).with_name(p+".py")) for p in ("exchange","exchange_fit")},
              products_by_fold=[sorted({r["category"] for j,r in enumerate(rows)
                                         if details["fold"][j]==f}) for f in range(6)])
    with (out/"summary.json").open("x") as f:
        json.dump(info,f,allow_nan=False,indent=2)
    print(digest(out/"summary.json"))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--bootstrap",type=int,default=2000)
    args=parser.parse_args()
    run(args.audit,args.out,args.bootstrap)

