"""W2. Direction confidence of W1 shape_q, measured only on held products in training panels."""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np
import torch

from . import spatial_readout as w1
from .locks import digest
from .quadrant_signal import PATH, SHA as HEAD
from .score_io import check

LOCK = "6f3bcf253d0f01bd1ccb08750a344d4c01db3fd20c9c6545906993815d207633"
SOURCE = "1e0e1d650543bf15339f859b9baa44a4bec06248673b5d22e64673b46d0ced51"
PLAN = "07f0f2c3c5687b2acddd26ef3aa459e243a8bf0eca97405350b0ff819dab7413"
CANDIDATES = ("gap","angle")
SEED = 20261228
DRAWS = 2000


def continuous(scores):
    x=np.asarray(scores,dtype=np.float64)
    check(x.shape[-1:]==(4,) and np.isfinite(x).all(),"four finite directional scores required")
    rank=np.sort(x,axis=-1)
    gap=rank[...,3]-rank[...,2]
    radius=np.linalg.norm(x-x.mean(axis=-1,keepdims=True),axis=-1)
    return dict(gap=gap/(gap+.25),angle=np.clip(np.sqrt(.75)*gap/np.maximum(radius,1e-9),0.,1.))


def config(rule):
    """Readout identity and fixed coefficient. No learned or data-dependent threshold."""
    check(rule in CANDIDATES,"unknown W2 rule")
    return dict(version="w2-v1",rule=rule,head="shape_q",head_sha256=HEAD,
                labels="route",quad_ids=list(w1.QUADS),gap_offset=.25 if rule=="gap" else None,
                radius_floor=1e-9 if rule=="angle" else None)


@torch.no_grad()
def coefficient(pair,slot,rule):
    """One image, one reference. Call continuous(raw)[rule] instead if W1 raw scores are in hand."""
    config(rule)
    head=w1.load_head(PATH,HEAD,len(slot["idx"]),"shape_q")
    scores,_=w1.readout(pair,slot,"shape_q",head)
    return float(continuous(scores)[rule])


def signals(scores,shape):
    check(shape.shape==(len(scores),4,13),"W1 shape block")
    chosen=scores.argmax(1)
    rows=np.arange(len(scores))
    mass=shape[:,:,8]
    neighbor=shape[:,:,6]
    support=mass[rows,chosen]
    c=continuous(scores)
    return dict(alarm=scores.max(1),**c,
                consensus=((shape[:,:,0].argmax(1)==chosen).astype(float)+
                           (shape[:,:,2].argmax(1)==chosen).astype(float))/2.,
                support=support,count=shape[rows,chosen,9],concentration=(mass**2).sum(1),
                neighbor=neighbor[rows,chosen]-np.where(np.arange(4)==chosen[:,None],-np.inf,
                                                       neighbor).max(1),
                supported_gap=c["gap"]*support)


def load():
    """Reconstruct fold weights from only the 768 route labels and compare to the locked products."""
    source=PATH.parent
    check(tuple(w1.SHA)==("route","warm","tune") and digest(Path(w1.__file__))==SOURCE and
          digest(source/"locked.json")==LOCK and digest(PATH)==HEAD,"W1 lock")
    expected=json.loads((source/"locked.json").read_bytes())
    for name,h in w1.SHA.items():
        check(expected[name]==dict(features=digest(source/f"{name}.npz"),
              inputs=digest(source/f"{name}-inputs.jsonl"),manifest=h),"input drift")
    check(digest(source/"readouts.npz")==expected["readouts.npz"] and expected["heads.npz"]==HEAD,
          "W1 readout drift")
    rows,fold,features,_=w1._load(source)
    check(len(rows)==1920 and all(len({r["category"] for r,f in zip(rows,fold) if f==k})==6
                                  for k in range(4)),"fold structure")
    y=w1._target(rows[:768])
    check(len(y)==768 and (y>=0).sum()==384,"route only")
    fits=[]
    result={}
    with np.load(source/"readouts.npz",allow_pickle=False) as frozen:
        for k in (64,16):
            blocks={f:features[f+str(k)] for f in ("shape","q")}
            expected_scores=frozen[f"{k}_shape_q"][:,:4]
            for f in range(4):
                train=fold[:768]!=f
                kept=fold==f
                check(train.sum()==576 and kept[:768].sum()==192,"route training exposure")
                coef=w1._fit({n:v[:768] for n,v in blocks.items()},y,train,"shape_q")
                pred=w1._apply({n:v[kept] for n,v in blocks.items()},"shape_q",coef)
                error=float(np.max(np.abs(pred-expected_scores[kept])))
                check(error<1e-8 and np.array_equal(pred.argmax(1),expected_scores[kept].argmax(1)),
                      f"refit discrepancy k={k} f={f} err={error}")
                fits.append(dict(k=k,fold=f,max_abs=error,fit_n=576,coef=sha256(coef.tobytes()).hexdigest(),
                                 held=sorted({r["category"] for r,m in zip(rows,kept) if m})))
            result[k]=(expected_scores,signals(expected_scores,blocks["shape"]))
    return rows,fold,result,fits


def acceptance(z,rate):
    """Fractional tie sharing, using only the empirical score distribution for evaluation."""
    z=np.asarray(z,float)
    check(z.ndim==1 and len(z)>0 and np.isfinite(z).all() and 0<rate<=1,"coverage")
    goal=rate*len(z)
    boundary=np.sort(z)[-int(np.ceil(goal))]
    above=z>boundary
    tie=z==boundary
    return above.astype(float)+tie*(goal-above.sum())/tie.sum()


def alarm_bins(z):
    """Within each fold's visible views, rank by predicted alarm. Preserve exact ties."""
    _,inv,count=np.unique(z,return_counts=True,return_inverse=True)
    return np.minimum(3,(4*(count.cumsum()-.5*count)/len(z)).astype(int))[inv]


def populations(pred,target,state):
    visible=target>=0
    check(np.array_equal(visible,state=="visible"),"visibility mismatch")
    c=pred==target
    w=visible&~c
    n=~visible
    check(np.array_equal(n,np.isin(state,("normal","invisible"))),"negative state")
    return dict(C=c,W=w,N=n,V=visible,normal=state=="normal",invisible=state=="invisible")


def risk(z,masks,rate):
    a=acceptance(z,rate)
    counts={k:float(a[v].sum()) for k,v in masks.items()}
    n=len(z)
    c,w,neg=(counts[k] for k in ("C","W","N"))
    return dict(rate=rate,n=n,accepted=a.sum(),correct=c,wrong=w,negative=neg,precision=c/a.sum(),
                cost1=100*(c-w-neg)/n,cost2=100*(c-2*w-.25*neg)/n,
                **{"rate_"+k:v/float(masks[k].sum()) if masks[k].any() else None for k,v in counts.items()})


def ranks(z,left,right,pid,weights,strata=None,same_product=False,tolerance=0.):
    """Each draw reweights product-pair counts. First row of weights is all ones."""
    a,b=np.nonzero(left[:,None]&right[None,:])
    if strata is not None:
        keep=abs(strata[a]-strata[b])<=tolerance
        a,b=a[keep],b[keep]
    check(len(a)>0,"no eligible pairs")
    n=weights.shape[1]
    p=pid[a]*n+pid[b]
    d=z[a]-z[b]
    wins=(d>0)+.5*(d==0)
    counts=np.bincount(p,minlength=n*n)
    sums=np.column_stack([np.bincount(p,w,minlength=n*n) for w in wins.T])
    joint=(weights[:,:,None]*weights[:,None,:]).reshape(len(weights),-1)
    if same_product:
        # Each resampled product contributes its internal pairs once per appearance.
        check(np.array_equal(pid[a],pid[b]),"internal comparison")
        joint[:,::n+1]=weights
    den=joint@counts
    ratio=np.divide(joint@sums,den[:,None],where=den[:,None]>0,
                    out=np.full((len(den),z.shape[1]),np.nan))
    return len(a),ratio


def interval(v):
    valid=v[1:][np.isfinite(v[1:])]
    lo,hi=np.percentile(valid,[2.5,97.5])
    return dict(estimate=float(v[0]),lo=float(lo),hi=float(hi),valid=len(valid))


def report(data,masks,products,fold,tag,files):
    keys=list(data)
    check(keys[0]=="alarm","alarm is the baseline")
    z=np.column_stack(list(data.values()))
    check(np.isfinite(z).all(),"signal")
    contrasts=("C_W","C_N","W_N","C_rest","V_N","C_normal","C_invisible","W_normal",
               "W_invisible","V_normal","V_invisible","C_W_alarm","C_W_product","C_W_close")
    by_fold={k:[] for k in contrasts}
    for f in range(4):
        ids=fold==f
        g={k:v[ids] for k,v in masks.items()}
        prefix=dict(**tag,fold=f)
        cats,pid=np.unique(products[ids],return_inverse=True)
        check(len(cats)==6,"products")
        w=np.random.default_rng(SEED+f).multinomial(6,np.full(6,1./6),size=DRAWS)
        w=np.vstack((np.ones(6,dtype=int),w))
        block=z[ids]
        bins=np.full(len(block),-1)
        bins[g["V"]]=alarm_bins(block[g["V"],0])
        strata=dict(alarm=bins,product=pid,close=block[:,0])
        for j,key in enumerate(keys):
            for view,rates in [("V",(.5,)),("all",(.25,.5,.75,1.))]:
                select=g["V"] if view=="V" else np.ones(len(block),dtype=bool)
                for rate in rates:
                    r=risk(block[select,j],{k:v[select] for k,v in g.items()},rate)
                    files["risk"].append(dict(**prefix,rule=key,scope=view,**r))
        g["rest"]=~g["C"]
        for name in contrasts:
            a,b,*extra=name.split("_")
            n,est=ranks(block,g[a],g[b],pid,w,strata[extra[0]] if extra else None,
                        same_product=extra==["product"],tolerance=.01 if extra==["close"] else 0.)
            by_fold[name].append(est)
            for key,value in zip(keys,est[0]):
                files["folds"].append(dict(**prefix,rule=key,contrast=name,n_a=g[a].sum(),
                                           n_b=g[b].sum(),pairs=n,auc=value))
    passed={}
    for name,values in by_fold.items():
        macro=np.mean(values,axis=0)
        for j,key in enumerate(keys):
            fold_auc=[float(v[0,j]) for v in values]
            estimate=interval(macro[:,j])
            vs=interval(macro[:,j]-macro[:,0])
            files["ranking"].append(dict(**tag,rule=key,contrast=name,**estimate,
                                         vs_alarm=vs["estimate"],diff_lo=vs["lo"],diff_hi=vs["hi"]))
            if name=="C_W" and key in CANDIDATES:
                passed[key]=dict(folds=fold_auc,**estimate)
    for key,v in data.items():
        files["levels"].append(dict(**tag,rule=key,**{s:float(v[m].mean()) for s,m in masks.items()}))
    return dict(n={k:int(m.sum()) for k,m in masks.items()},candidates=passed)


def analyze(out):
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="","CPU only")
    check(len(os.sched_getaffinity(0))<=4,"limit CPU to four cores")
    check(__debug__,"W1 requires assertions enabled")
    rows,fold,results,fits=load()
    y=w1._target(rows)
    products=np.asarray([r["category"] for r in rows])
    state=np.asarray([r["visibility"] for r in rows])
    check(len(set(products))==24 and all(len(set(fold[products==p]))==1 for p in set(products)),
          "training and transfer folds")
    files={k:[] for k in ("risk","levels","folds","ranking")}
    summary=dict(readout=str(PATH.parent),locked=LOCK,head=HEAD,source=SOURCE,preregistration=PLAN,
                 script=digest(Path(__file__)),seed=SEED,draws=DRAWS,fits=fits,results={})
    for k,(scores,data) in results.items():
        tests=summary["results"][k]={}
        for panel,ix in [("route",slice(0,768)),("transfer",slice(768,None))]:
            masks=populations(scores[ix].argmax(1),y[ix],state[ix])
            tests[panel]=report({key:v[ix] for key,v in data.items()},masks,products[ix],
                                fold[ix],dict(k=k,panel=panel),files)
    main=summary["results"][64]
    summary["passed"]=[key for key in CANDIDATES
                       if all(sum(v>.5 for v in part["candidates"][key]["folds"])>=3
                              for part in main.values())
                       and main["transfer"]["candidates"][key]["estimate"]>=.6]
    out.mkdir()
    summary["outputs"]={}
    for name,records in files.items():
        path=out/(name+".csv")
        with path.open("w",newline="") as file:
            writer=csv.DictWriter(file,fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        summary["outputs"][path.name]=digest(path)
    (out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    print(json.dumps(dict(main=main,passed=summary["passed"]),indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",required=True,type=Path)
    analyze(parser.parse_args().out)
