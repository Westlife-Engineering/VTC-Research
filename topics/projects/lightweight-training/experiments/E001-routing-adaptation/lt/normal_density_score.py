"""Post-hoc N1 evaluation. Only read masks after verifying all training predictions."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .locks import digest
from . import normal_density as nd
from .routes_geometry_score import _mask
from .routes_map_extract import panel,SHA
from .routes_map_score import fields,folds,auc

SEED=20261228
DRAWS=10000


def compare_groups(positive,negative,product,camera,scores):
    groups={}
    for p,c in sorted(set(zip(product,camera))):
        idx=(product==p)&(camera==c)
        a,b=idx&positive,idx&negative
        if not a.any() or not b.any():
            continue
        groups[str(p),str(c)]=dict(npos=int(a.sum()),nneg=int(b.sum()),
                                  pairs=int(a.sum()*b.sum()),auc=auc(scores[a],scores[b]))
    return groups


def estimate(values,ids,weights):
    """First row is the entire panel. Other rows resample products, never views or pairs."""
    n=weights.shape[1]
    sums=np.bincount(ids,weights=values,minlength=n)
    counts=np.bincount(ids,minlength=n)
    denom=weights@counts
    assert (denom>0).all()
    return (weights@sums)/denom


def transitions(before,after,sel):
    return dict(n=int(sel.sum()),hit=int((after&sel).sum()),
                rescued=int((sel&~before&after).sum()),lost=int((sel&before&~after).sum()))


def assess(rows,maps,diag):
    state=np.array([r["visibility"] for r in rows])
    product=np.asarray([r["category"] for r in rows])
    camera=np.asarray([r["camera"] for r in rows])
    code=np.asarray([r["code"] for r in rows])
    v,n,h=[state==k for k in ("visible","normal","invisible")]
    small=np.array([0<r["mask_pixels"]<=1048 for r in rows])
    tiny=np.array([0<r["mask_pixels"]*400<1024**2 for r in rows])
    quads=("upper-left","upper-right","lower-left","lower-right")
    truth=np.array([quads.index(r["loc"]) if ok else -1 for r,ok in zip(rows,v)])
    masks=np.stack([_mask(r) if ok else np.zeros(256) for r,ok in zip(rows,v)])
    names,pid=np.unique(product,return_inverse=True)
    assert len(names)==24 and (v.sum(),n.sum(),h.sum(),small.sum(),tiny.sum())==(384,192,192,192,295)
    weights=np.random.default_rng(SEED).multinomial(24,[1./24]*24,size=DRAWS)
    weights=np.vstack([np.ones(24,dtype=int),weights])
    folder=folds(rows)
    stats,draws,raw={},{},{}
    parts=dict(visible=v,normal=n,invisible=h,small=small,tiny=tiny)
    strata={"all":v,"small":small,"tiny":tiny,**{c:v&(code==c) for c in sorted(set(code[v]))}}
    base_loc=fields(maps["wide"])[0]==truth
    base_order=np.argsort(-maps["wide"],kind="stable",axis=1)
    for name,x in maps.items():
        loc,conf=fields(x)
        score=conf["top"]
        order=np.argsort(-x,kind="stable",axis=1)
        hit=loc==truth
        result=stats[name]=dict(counts={k:transitions(base_loc,hit,m) for k,m in strata.items()},
                                match={},coverage={},same_top=int((order[:,0]==base_order[:,0]).sum()))
        raw[name]={}
        data=draws[name]={}
        for label,negative in (("normal",n),("invisible",h)):
            groups=compare_groups(v,negative,product,camera,score)
            raw[name][label]=[dict(product=p,camera=c,**d) for (p,c),d in groups.items()]
            vec=[g["auc"] for g in groups.values()]
            ids=np.searchsorted(names,[p for p,c in groups])
            data[label]=estimate(vec,ids,weights)
            result["match"][label]=dict(groups=len(groups),pairs=sum(g["pairs"] for g in groups.values()),
                                        positive=sum(g["npos"] for g in groups.values()),
                                        negative=sum(g["nneg"] for g in groups.values()))
        data["primary"]=(data["normal"]+data["invisible"])/2
        for label,subset in (("all",v),("small",small),("tiny",tiny)):
            data["loc_"+label]=estimate(hit[subset],pid[subset],weights)
        for k in (16,64):
            mass=np.take_along_axis(masks,order[:,:k],axis=1).sum(1)
            base=np.take_along_axis(masks,base_order[:,:k],axis=1).sum(1)
            same=np.take_along_axis(np.argsort(base_order,axis=1),order[:,:k],axis=1)<k
            for label,subset in (("all",v),("small",small),("tiny",tiny)):
                key=f"k{k}_{label}"
                data[key]=estimate(mass[subset],pid[subset],weights)
                result["coverage"][key]=dict(touch=transitions(base>0,mass>0,subset),
                        gain=int(((mass>base+1e-9)&subset).sum()),loss=int(((mass<base-1e-9)&subset).sum()),
                        changed=float(k-same[subset].sum(1).mean()))
        result["fold_tail"]=[auc(score[v&(folder==f)],np.sort(score[n&(folder==f)])[-5:]) for f in range(4)]
        result["estimates"]={k:float(z[0]) for k,z in data.items()}
    contrasts={}
    for name in nd.ARMS:
        if name=="tangent":
            continue
        changes=contrasts[name]={}
        for key,d in draws["tangent"].items():
            delta=d-draws[name][key]
            changes[key]=dict(delta=float(delta[0]),ci=np.percentile(delta[1:],[2.5,97.5]).tolist())
    high=np.array([a["high"] for a in diag])
    severity=np.array([a["reduction"] for a in diag])
    old_score=fields(maps["wide"])[1]["top"]
    hard=np.zeros(len(rows),bool)
    for f in range(4):
        ids=np.flatnonzero(n&(folder==f))
        hard[ids[np.argsort(-old_score[ids],kind="stable")[:5]]]=True
    diagnostic={}
    for name,subset in dict(parts,correct=base_loc,wrong=v&~base_loc,hard_normal=hard).items():
        diagnostic[name]=dict(n=int(subset.sum()),high=int((subset&high).sum()),
                 reduction=float(severity[subset].mean()),
                 high_reduction=float(severity[subset&high].mean()) if (subset&high).any() else None,
                 rest_reduction=float(severity[subset&~high].mean()) if (subset&~high).any() else None,
                 loc_high=transitions(base_loc,fields(maps["tangent"])[0]==truth,subset&high))
    diff={k:d["delta"] for k,d in contrasts["wide"].items()}
    passed=(diff["primary"]>=.005 and min(diff[k] for k in ("normal","invisible","loc_all","k16_small"))>=0
            and min(contrasts[k]["primary"]["delta"] for k in ("shift","channel","roll"))>0)
    return dict(stats=stats,tangent_minus=contrasts,diagnostic=diagnostic,passed=passed),raw


def main(out):
    nd.cpu()
    lock=json.loads((out/"locked.json").read_text())
    assert lock==dict(maps=digest(out/"maps.jsonl"),plan=nd.PLAN,source=digest(Path(nd.__file__)),
                      manifest=SHA,count=768,refs=120)
    assert digest(out/"plan.md")==nd.PLAN
    rows=panel()
    records=[json.loads(s) for s in (out/"maps.jsonl").read_text().splitlines()]
    refs={}
    for r,item in zip(rows,records,strict=True):
        assert (item["group"],item["view"])==(r["group_id"],r["view_id"])
        key=r["category"],r["camera"]
        val=r["support_group_ids"][0],item["ref"],item["rsha"]
        assert refs.setdefault(key,val)==val and tuple(item["maps"])==nd.ARMS
    assert len(refs)==120
    maps={k:np.array([r["maps"][k] for r in records],dtype=np.float64) for k in nd.ARMS}
    assert all(m.shape==(len(rows),256) and np.isfinite(m).all() for m in maps.values())
    result,raw=assess(rows,maps,[r["diag"] for r in records])
    with (out/"pairs.json").open("x") as f:
        json.dump(raw,f,indent=2,allow_nan=False)
    result.update(locked=lock,script=digest(Path(__file__)),seed=SEED,draws=DRAWS,pairs=digest(out/"pairs.json"))
    with (out/"summary.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
    print("passed",result["passed"])
    for name,r in result["stats"].items():
        print(name,r["estimates"],r["counts"]["all"])
    print("tangent vs wide",result["tangent_minus"]["wide"])


if __name__=="__main__":
    import sys
    main(Path(sys.argv[1]))
