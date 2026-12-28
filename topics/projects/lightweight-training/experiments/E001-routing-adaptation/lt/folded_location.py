"""Z3b. Retrospective location probe with locked Z3 and Z2 endpoints. CPU only."""
import argparse
from collections import Counter, defaultdict
import gzip
from itertools import combinations
import os
from pathlib import Path
import sys

import numpy as np

from . import selection_audit as selection, tile_factor_audit as z3
from .control_score import digest, read, stable
from .score import bootstrap
from .score_io import check, FIELDS, NONE, QUADS

Q=tuple(QUADS)
IDS=("bedeba037a844f618633492181b185d4","a2c0e754158c4f7e8251e937aadbbaba",
     "306f80b2da3a4926a1d720493004d404","2d85e4ae59fd4e5e8ecb1002f2f4c94e",
     "7162d1436b6844a8929796f8b4d2b084","3539bdb10ba74bfdb0d767fc07f93b21")


def target(grid):
    grid=np.asarray(grid).reshape(16,16)
    check(np.issubdtype(grid.dtype,np.integer) and grid.min()>=0 and grid.sum()>0,"empty or invalid mask")
    blocks=grid.reshape(2,8,2,8)
    g=blocks.sum((1,3)).ravel()
    l=blocks.sum((0,2)).reshape(2,4,2,4).sum((1,3)).ravel()
    def label(x):
        return Q[x.argmax()] if (x==x.max()).sum()==1 else None
    return dict(g=label(g),local=label(l),blocks=int((g>0).sum()),global_mass=g.tolist(),local_mass=l.tolist())


def inputs(root):
    exp=z3.z2.EXP
    dirs=[root/"runs"/("20261228T023021Z-gpu41-"+s) for s in IDS]
    cfg=read(exp/"configs/z3.json")
    parents=[root/"runs"/s for s in sorted({p for j in cfg["jobs"] for p in j["parents"]})]
    check(digest(exp/"configs/z3.json")==z3.CONFIG,"configuration")
    for d in dirs+parents:
        reg=read(exp/"results/runs"/(d.name+".json"))
        check(reg["status"]=="passed" and reg["evidence"][0]["sha256"]==digest(d/"evidence.json"),"registry")
    panels,values,replay,meta=z3.collect(root,dirs)
    rows=sum(panels.values(),[])
    # collect has already verified all questions and evidence, including the Z2 pool routes.
    locks=defaultdict(dict)
    for d in parents:
        c,ad,view,routes=z3.z2.job(root,d,False)
        check(view in ("WW","TW") and digest(d/"pred.jsonl")==read(d/"evidence.json")["pred.jsonl"]["sha256"],
              "Z2 anchor")
        with gzip.open(d/"layouts.jsonl.gz") as stream:
            for r in rows:
                for route in routes:
                    t=z3.rs.parse(next(stream))
                    vid=r["view_id"]
                    check((t["view_id"],t["route"])==(vid,route),"Z2 layout")
                    ref,q=t["slots"]
                    stable(locks["ref"],vid,ref,"Z2 reference")
                    if route=="pool":
                        z3.z2.geometry(q,ad,route)
                        stable(locks["pool"],vid,t["positions"],"pool RoPE")
                        stable(locks["input"],(vid,view),q["feature_sha256"],"pool embedding")
        with (d/"pred.jsonl").open("rb") as stream:
            ps=[z3.rs.parse(line) for line in stream]
        ps={p["question_id"]:p for p in ps if p["route"]=="pool"}
        check(len(ps)==1536,"Z2 pool coverage")
        values[ad][view]={r["view_id"]:z3.px.decode(r,{f:ps[r["questions"][f]["question_id"]]
                           for f in FIELDS},"identity") for r in rows}
    print("registered Z3 replay",replay,flush=True)
    items=[]
    for panel,subset in panels.items():
        for r in subset:
            if r["visibility"]!="visible":
                continue
            t=target(selection.mask(r))
            check(t["g"]==r["loc"]==r["questions"]["loc"]["semantic_answer"],"nonunique or shifted global truth")
            items.append(dict(panel=panel,view_id=r["view_id"],product=r["category"],camera=r["camera"],
                mask_sha256=r["mask_sha256"],prompt=r["questions"]["loc"]["prompt"],**t))
    check(len(items)==len({v["view_id"] for v in items})==192,"visible groups")
    print("geometry",Counter((t["blocks"],t["local"]==t["g"],t["local"] is None) for t in items),flush=True)
    return rows,items,values,replay,meta


def normalized(scores,g):
    """Drop the true global item and normalize the three wrong scores per image and arm."""
    wrong=np.arange(4)!=g
    out=np.zeros_like(scores,dtype=float)
    x=scores[...,wrong]
    x=x-x.mean(-1,keepdims=True)
    norm=np.linalg.norm(x,axis=-1,keepdims=True)
    out[...,wrong]=np.divide(x,norm,out=np.zeros_like(x),where=norm>0)
    return out


def responses(rows,items,by,a,b):
    # Estimate position-dependent offsets from negative examples only. Include no-defect
    # in the five-letter menu; exclude it when contrasting concrete directions.
    lookup={r["view_id"]:r for r in rows}
    def scores(r,p):
        q=r["questions"]["loc"]
        s=by[p][r["view_id"]]["loc"]["scores"]
        return np.asarray([s[q["option_ids"][letter]] for letter in q["letters"]])
    neg=np.array([[scores(r,p) for p in (a,b)] for r in rows if r["visibility"]!="visible"])
    shift=neg.mean(0)
    shift-=shift.mean(1,keepdims=True)
    out=[]
    for t in items:
        r=lookup[t["view_id"]]
        obs=[by[p][r["view_id"]]["loc"] for p in (a,b)]
        q=r["questions"]["loc"]
        order=[q["option_ids"][letter] for letter in q["letters"]]
        x=np.array([[v["scores"][s] for s in Q] for v in obs])
        forced=np.array([[v["forced"]==s for s in Q] for v in obs],float)
        actual=np.array([[v["raw"]==s for s in Q] for v in obs],float)
        best=x==x.max(1,keepdims=True)
        g=Q.index(t["g"])
        out.append(dict(**t,original_hit=int(forced[0,g]),none_pos=order.index(NONE),true_pos=order.index(Q[g]),
              score=x,unit=normalized(x,g),letter=x-shift[:,[order.index(s) for s in Q]],
              forced=forced,actual=actual,fraction=best/best.sum(1,keepdims=True),
              none=np.array([v["raw"]==NONE for v in obs],float),
              raw=[v["raw"] for v in obs],pick=[v["forced"] for v in obs]))
    return out,shift


def interval(x,labels,draws,seed):
    b=bootstrap(x,labels,draws,seed)
    return np.percentile(b,[2.5,97.5],axis=0) if b is not None else [[None]*x.shape[1]]*2


def measures(t):
    g=Q.index(t["g"])
    data=dict(none=t["none"])
    for name in ("forced","actual","fraction"):
        data[name+"_global"]=t[name][:,g]
    if t["local"] is None:
        return data
    l=Q.index(t["local"])
    for name in ("forced","actual","fraction"):
        data[name+"_local"]=t[name][:,l]
    if g!=l:
        rest=[j for j in range(4) if j not in (g,l)]
        s=t["score"]
        data.update(local_global=s[:,l]-s[:,g],local_strongest_other=s[:,l]-s[:,rest].max(1))
        for name in ("score","letter","unit","forced","actual"):
            data[name+"_others"]=t[name][:,l]-t[name][:,rest].mean(1)
        if g^l in (1,2):
            data["other_adjacent"]=s[:,l]-s[:,l^3]
    return data


def slices(t):
    yield "all"
    if t["local"] is None:
        return
    if t["g"]==t["local"]:
        yield "agree"
        return
    yield "conflict"
    yield "single" if t["blocks"]==1 else "cross"
    if Q.index(t["g"])^Q.index(t["local"])!=3:
        yield "adjacent"
    yield ("same","horizontal","vertical","diagonal")[Q.index(t["g"])^Q.index(t["local"])]


def by_group(items,info,draws,seed):
    subsets=defaultdict(list)
    for t in items:
        for s in slices(t):
            subsets[s].append(t)
    for subset,ts in subsets.items():
        obs=[measures(t) for t in ts]
        keys=sorted(set.intersection(*(set(o) for o in obs)))
        x=np.asarray([[o[k] for k in keys] for o in obs])
        delta=x[:,:,1]-x[:,:,0]
        labels=[v["product"] for v in ts]
        lo,hi=interval(delta,labels,draws,seed)
        for j,k in enumerate(keys):
            yield dict(**info,subset=subset,metric=k,n=len(ts),products=len(set(labels)),
                       before=x[:,j,0].mean(),after=x[:,j,1].mean(),delta=delta[:,j].mean(),
                       low=lo[j],high=hi[j],up=int((delta[:,j]>0).sum()),down=int((delta[:,j]<0).sum()))


def paired(ts,fields,draws,perms,seed,info):
    """Crossed local directions. Count each different-direction pair once within cell."""
    keys=("score","unit","letter","actual","forced","fraction")
    x=np.asarray([[t[k] for k in keys] for t in ts]) # image × metric × endpoint × quadrant
    l=np.array([Q.index(t["local"]) for t in ts])
    groups=defaultdict(list)
    for i,t in enumerate(ts):
        groups[tuple(t[k] for k in fields)].append(i)
    groups=[np.asarray(g) for g in groups.values() if len(set(l[g]))>=2]
    pairs=[(i,j) for g in groups for i,j in combinations(g,2) if l[i]!=l[j]]
    count=Counter(i for p in pairs for i in p)
    labels=[ts[i]["product"] for i,j in pairs]
    detail=dict(**info,match="+".join(fields),pairs=len(pairs),items=len(count),
                products=len(set(labels)),max_reuse=max(count.values(),default=0),cells=len(groups))
    if not pairs:
        yield dict(**detail,metric="no_pairs",before=None,after=None,delta=None,low=None,high=None,
                   null_low=None,null_high=None,p_two=None,post_low=None,post_high=None,post_p=None)
        return
    i,j=np.asarray(pairs).T
    contrast=(x[i,:,:,l[i]]-x[i,:,:,l[j]]+x[j,:,:,l[j]]-x[j,:,:,l[i]])/2
    delta=contrast[:,:,1]-contrast[:,:,0]
    lo,hi=interval(delta,labels,draws,seed)
    post_lo,post_hi=interval(contrast[:,:,1],labels,draws,seed)
    # Under permutation the eligible pairs can change. Within each cell the sum
    # over unordered pairs equals half the sum of all directed differences.
    # Equal-label differences are zero, so their counts can be omitted exactly.
    rng=np.random.default_rng(seed)
    d=np.concatenate((x[:,:,1]-x[:,:,0],x[:,:,1]),axis=1)
    null=np.zeros((perms+1,len(keys)*2))
    for group in groups:
        n=len(group)
        shuffled=np.vstack((l[group],l[group][rng.random((perms,n)).argsort(1)]))
        aligned=d[group[None,:],:,shuffled].sum(1)
        total=d[group][:,:,l[group]].sum((0,2))
        null+=n*aligned-total
    null/=2*len(pairs)
    check(np.allclose(null[0],np.r_[delta.mean(0),contrast[:,:,1].mean(0)]),"null reconstruction")
    low,high=np.percentile(null[1:],[2.5,97.5],axis=0)
    p=(1+np.sum(np.abs(null[1:])>=np.abs(null[0])-1e-10,axis=0))/(perms+1)
    for k,name in enumerate(keys):
        yield dict(**detail,metric=name,before=contrast[:,k,0].mean(),after=contrast[:,k,1].mean(),
                   delta=delta[:,k].mean(),low=lo[k],high=hi[k],null_low=low[k],null_high=high[k],p_two=p[k],post_low=post_lo[k],post_high=post_hi[k],post_p=p[k+len(keys)])


def summarize(rows,items,values,draws,perms,seed):
    tables=dict(geometry=items,effects=[],matched=[],transitions=[],offsets=[])
    for ad,by in values.items():
        edges=[(p,p[0]+"1"+p[2]) for p in sorted(by) if len(p)==3 and p[1]=="0"]+[("WW","TW")]
        for a,b in edges:
            data,shift=responses(rows,items,by,a,b)
            edge=dict(adapter=ad,a=a,b=b)
            for idx,s in enumerate(shift.T):
                tables["offsets"].append(dict(**edge,letter=chr(65+idx),before=s[0],after=s[1]))
            for panel in ("pooled","dev1","dev2"):
                ts=[t for t in data if panel=="pooled" or panel==t["panel"]]
                info=dict(**edge,panel=panel)
                tables["effects"].extend(by_group(ts,info,draws,seed))
                conflict=[t for t in ts if t["local"] and t["g"]!=t["local"]]
                for extra in ((),("camera",),("prompt",),("true_pos","none_pos"),("original_hit",)):
                    tables["matched"].extend(paired(conflict,("product","g",*extra),draws,perms,seed,info))
                # Additional diagnostics after inspecting the skew towards opposite quadrants.
                for name in ("adjacent","single","cross"):
                    sub=[t for t in conflict if name in slices(t)]
                    tables["matched"].extend(paired(sub,("product","g"),draws,perms,seed,dict(info,panel=panel+"_"+name)))
                for key in ("raw","pick"):
                    def classify(t,y):
                        return ("global" if y==t["g"] else "local" if y==t["local"] else
                                "none" if y==NONE else "invalid" if y not in Q else "other")
                    transitions=Counter(tuple(classify(t,y) for y in t[key]) for t in conflict)
                    for (left,right),n in sorted(transitions.items()):
                        tables["transitions"].append(dict(**info,mode=key,before=left,after=right,n=n))
    return tables


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--seed",type=int,default=20261228)
    parser.add_argument("--bootstrap",type=int,default=2000)
    parser.add_argument("--permutations",type=int,default=4999)
    a=parser.parse_args()
    root=Path(os.environ["LT_ROOT"])
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and a.out.resolve().parent==root/"scores"
          and a.out.name.startswith("folded-location-") and not a.out.exists()
          and min(a.bootstrap,a.permutations)>0,"new CPU-only output required")
    rows,items,values,replay,meta=inputs(root)
    tables=summarize(rows,items,values,a.bootstrap,a.permutations,a.seed)
    modules=("folded_location","tile_factor_audit","tile_audit","selection_audit","field_order",
             "reference_score","score","pixel_audit","tile_factor","tile_views","control_score","score_io")
    meta.update(code={m:digest(z3.z2.EXP/"lt"/(m+".py")) for m in modules},command=sys.argv,
                config=z3.CONFIG,bootstrap=a.bootstrap,permutations=a.permutations,seed=a.seed,
                groups=len(rows),visible=len(items),cluster="category")
    z3.px.save(a.out,dict(**tables,replay=replay),meta)
    print(a.out,digest(a.out/"summary.json"))


if __name__=="__main__":
    main()
