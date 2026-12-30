"""K8. Conditional changes in label evidence for I instead of O.

Within a product-camera permute the four labels in sync for N and V,
both menus and both contexts. Marginal expectation suffices because
the estimand is additive across images. No hybrid is scored for accuracy.
"""
import argparse
from collections import defaultdict
import csv
from itertools import product
from pathlib import Path

import numpy as np

from .config import digest
from .inc_account import table
from .inc_label_inputs import read, require
from .inc_label_stats import CODES, MENU, MODELS, ROLE, NONE
from .inc_stats import bootstrap
from .runlog import write_json

METRICS = ("f","net","net125","first","response")
DOSES = ("angle","l2","norm")
AUX = ("gate","none","invalid","bf16_tie","library_changed")
DIRECTIONS = ("next","prev")
LABELS = np.array(CODES)


def load(root):
    folder = root/"summary/region"
    audit = read(folder/"audit.json")
    require(audit["schema"]=="e002/region-checked-v1" and audit["source"]==str(root/"dataset")
            and audit["nonanchors"]==20288 and all(digest(folder/name)==audit["sha"][name]
            for name in ("cases.csv","design.csv")),"K8 inputs")
    with (folder/"design.csv").open() as f:
        items = sorted(csv.DictReader(f),key=lambda z:z["pair_id"])
    valid = {z["pair_id"]:z["code"] for z in items if int(z["count"])}
    require(len(items)==len({z["pair_id"] for z in items})==360 and len(valid)==317, "cohort")
    cases = {}
    with (folder/"cases.csv").open() as f:
        for row in csv.DictReader(f):
            if int(row["anchor"]):
                continue
            key = tuple(row[k] for k in ("model","direction","pair_id","menu","role","arm"))
            require(key not in cases and row["code"]==valid[key[2]],"wrong key or code")
            cases[key] = row
    require(len(cases)==20288,"missing cases")
    return items,cases,digest(folder/"audit.json")


def arrays(items,cases,model,d,u):
    shape = (len(items),2,2,2)
    scores = np.zeros((*shape,8))
    responses = np.full(shape,"",dtype="U24")
    aux = np.zeros((*shape,len(AUX)))
    dose = np.zeros((len(items),2,2,3))
    for i,item in enumerate(items):
        if not int(item["count"]):
            continue
        for j,k,l in product(range(2),repeat=3):
            arm = ("10","01")[l]+u
            r = cases[model,d,item["pair_id"],MENU[j],ROLE[k],arm]
            idx = i,j,k,l
            scores[idx] = [float(r["logp_"+name]) for name in CODES]
            responses[idx] = r["actual"]
            aux[idx] = [float(r["gate"]),int(r["actual"]==NONE),*[int(r[name]) for name in AUX[2:]]]
            if not j and not l:
                dose[i,k] = [[float(r[name+"_"+g]) for name in DOSES] for g in "io"]
    eligible = np.array([bool(int(z["count"])) for z in items])
    require(np.allclose(np.exp(scores[eligible]).sum(-1),1.,rtol=0,atol=1e-8)
            and np.isin(responses[eligible],(*CODES,NONE,"invalid")).all(), "semantic readouts")
    return scores,responses,aux,dose


def signed(scores,responses):
    """Return I minus O by label. Net crossings require strict wins on both ends."""
    inside,outside = scores[...,0,:],scores[...,1,:]
    f = (inside-outside)
    f = (8*f-f.sum(-1,keepdims=True))/7
    a = inside[..., :,None]-inside[...,None,:]
    b = outside[..., :,None]-outside[...,None,:]
    def net(t):
        return ((a>t)&(b< -t)).sum(-1)-((a< -t)&(b>t)).sum(-1)
    first = ((a>0).sum(-1)==7).astype(float)-((b>0).sum(-1)==7)
    target = (responses[...,None]==LABELS).astype(float)
    return np.stack([f,net(0.),net(.125),first,target[...,0,:]-target[...,1,:]],axis=-1)


def assignments(items):
    labels = np.array([CODES.index(t["code"]) for t in items])
    groups = defaultdict(list)
    for i,r in enumerate(items):
        groups[r["product"],r["camera"]].append(i)
    peers = np.empty((len(items),4),int)
    for g in groups.values():
        require(len(g)==4,"incomplete stratum")
        peers[g] = labels[g]
    return labels,peers


def corrected(values,labels,peers):
    # Every label slot appears 6 times for each receiver among 24 permutations.
    # Keeping duplicates also preserves strata where all four labels coincide.
    delta = values[:,:,0]-values[:,:,1]
    y = delta.transpose(0,2,1,3)
    ids = np.arange(len(labels))
    observed = y[ids,labels]
    null = y[ids[:,None],peers].mean(axis=1)
    return observed,null,observed-null


def strata(items,dose):
    def col(name):
        return np.array([float(i[name]) if i[name]!="" else np.nan for i in items])
    margin = abs(dose[:,:,0]-dose[:,:,1])
    denom = dose.mean(axis=2)
    relative = np.divide(margin,denom,out=np.zeros_like(margin),where=denom>0)
    eligible = col("count")>0
    first,lead,gap = col("top"),col("lead"),col("gap")
    masks = {"all":np.ones(len(items),bool),"matched":eligible,"has_top":first==1,
             "without_top":eligible&(first==0),"vote_right":eligible&(col("vote_ok")==1),
             "vote_wrong":eligible&(col("vote_ok")==0),"no_QS":np.array([i["code"]!="QS" for i in items]),
             "tight_h24":eligible&(abs(gap)<.005),"h24_I_higher":eligible&(gap>0),
             "h24_O_higher":eligible&(gap<0),"raster_balanced":eligible&(lead==0),
             "raster_I_first":eligible&(lead>0),"raster_O_first":eligible&(lead<0),
             "dose_close":eligible&(relative[:,:,:2].max((1,2))<=.1)}
    return masks,relative


def draws_for(items):
    products,inv = np.unique([z["product"] for z in items],return_inverse=True)
    require(len(products)==18 and np.all(np.bincount(inv)==20),"not X")
    return products,inv,bootstrap(len(products),4000,42)


def aggregate(values,mask,inv,draws):
    """Equal workpiece weights, resample whole products, retain subset denominator."""
    totals = np.zeros((draws.shape[1],values.shape[1]))
    np.add.at(totals,inv[mask],values[mask])
    denominator = draws@np.bincount(inv[mask],minlength=len(totals))
    valid = denominator>0
    require(valid[0],"empty stratum")
    est = (draws[valid]@totals)/denominator[valid,None]
    lo,hi = np.quantile(est[1:],[.025,.975],axis=0)
    return est[0],lo,hi,len(est)-1


def components(values,labels,peers,aux):
    observed,null,adjusted = corrected(values,labels,peers)
    raw = values.transpose(0,3,1,2,4)[np.arange(len(values)),labels]
    columns = {}
    for j,k in enumerate(METRICS):
        columns[k] = adjusted[...,j]
        columns[k+"_observed"] = observed[...,j]
        columns[k+"_null"] = null[...,j]
        for l,side in enumerate(ROLE):
            columns[k+"_"+side] = raw[...,l,j]
    for j,k in enumerate(AUX):
        for l,side in enumerate(ROLE):
            columns[k+"_"+side] = aux[:,:,l,0,j]-aux[:,:,l,1,j]
        columns[k] = columns[k+"_V"]-columns[k+"_N"]
    return columns


def transitions(items,scores,responses,labels):
    """Observed target and gate changes. Unmatched items have no measured endpoints."""
    ids = np.arange(len(labels))
    eligible = np.array([bool(int(t["count"])) for t in items])
    ok = (responses==LABELS[labels,None,None,None])
    rank = scores.transpose(0,4,1,2,3)
    strict = (rank[ids,labels][:,None]>rank).sum(axis=1)==7
    for tag,x in (("response",ok),("first",strict),("none",responses==NONE),("invalid",responses=="invalid")):
        for k,side in enumerate(ROLE):
            obs = x[eligible,:,k]
            for menu,z in zip((*MENU,"both"),(obs[:,0],obs[:,1],obs.all(axis=1))):
                i,o = z.T
                yield dict(menu=menu,metric=tag,role=side,n=len(i),inside=int(i.sum()),outside=int(o.sum()),
                           gained=int((i&~o).sum()),lost=int((o&~i).sum()))


def summarize(items,cases):
    labels,peers = assignments(items)
    products,inv,draws = draws_for(items)
    effects,changes,units,groups = [],[],[],[]
    for model,d,u in product(MODELS,DIRECTIONS,"01"):
        spec = dict(model=model,direction=d,u=u)
        scores,resp,aux,dose = arrays(items,cases,model,d,u)
        columns = components(signed(scores,resp),labels,peers,aux)
        names = list(columns)
        values = np.stack(list(columns.values()),axis=-1)
        masks,residuals = strata(items,dose)
        require(np.isfinite(values).all() and not np.any(values[~masks["matched"]]),"unmatched effect")
        changes.extend(dict(**spec,**z) for z in transitions(items,scores,resp,labels))
        for menu,mat in zip(("mean",*MENU),(values.mean(1),values[:,0],values[:,1])):
            for key,mask in masks.items():
                if not mask.any() or (menu!="mean" and key!="all"):
                    continue
                est,lo,hi,n = aggregate(mat,mask,inv,draws)
                for j,name in enumerate(names):
                    effects.append(dict(**spec,menu=menu,subset=key,metric=name,n=int(mask.sum()),
                                        products=len(np.unique(inv[mask])),value=est[j],lo=lo[j],hi=hi[j],
                                        valid_draws=n,positive=int((mat[mask,j]>1e-9).sum()),
                                        negative=int((mat[mask,j]<-1e-9).sum())))
            if menu!="mean":
                continue
            for idx,t in enumerate(items):
                diag = {f"rel_{s}_{k}":residuals[idx,j,l] if masks["matched"][idx] else None
                        for j,s in enumerate(ROLE) for l,k in enumerate(DOSES)}
                units.append(dict(**spec,pair_id=t["pair_id"],product=t["product"],code=t["code"],
                                  count=t["count"],**diag,**dict(zip(names,mat[idx]))))
            for k,name in enumerate(products):
                groups.append(dict(**spec,product=name,n=int((inv==k).sum()),
                                   **dict(zip(names,mat[inv==k].mean(0)))))
    return {"effects.csv":effects,"transitions.csv":changes,"units.csv":units,"product.csv":groups}


def run(root,out):
    root,out = root.resolve(strict=True),out.resolve()
    require(not out.exists() and out.parent==root/"summary","unsafe output")
    items,cases,sha = load(root)
    tables = summarize(items,cases)
    out.mkdir()
    for name,rows in tables.items():
        table(out/name,rows)
    write_json(out/"audit.json",dict(schema="e002/region-stats-v1",root=str(root),inputs=sha,
        code=digest(__file__),dependencies={m:digest(Path(__file__).with_name(m+".py"))
                                          for m in ("inc_label_stats","inc_qs","inc_stats","inc_account")},
        sha={n:digest(out/n) for n in tables},seed=42,draws=4000,
        main="Each model separately. All 360 pairs, zeros for 43 unmatched, menus averaged. "
             "I minus O, indexed V minus N, subtract four-label permutation expectation. "
             "No comparisons of absolute score scales across models.",
        conditioning="All subset analyses keep the original four-label null. without_top excludes items with "
                     "the top rank pair assigned. dose_close requires both roles within 10% of mean for angle "
                     "and L2. Positive raster lead means I precedes O more often within matched pairs.",
        semantics="f is target minus seven-class mean. net counts strict crossings against these seven. "
                  "net125 requires 0.125 on both sides. first is unique top target. response is actual "
                  "target output even on N. Gate, none, invalid and tie contrasts are unpermuted.",
        transitions="Counts among 317 matched items. both requires both menus. Gained relative to O. "
                    "Counterfactual responses, never task accuracy."))
    print(out,{k:len(v) for k,v in tables.items()})


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    run(**vars(parser.parse_args()))
