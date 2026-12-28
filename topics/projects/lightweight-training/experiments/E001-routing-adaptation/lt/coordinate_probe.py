"""Fit image-agnostic linear coordinate probes on the whole route query grid only."""
from __future__ import annotations

import json
import os
from pathlib import Path
import resource
import time

import numpy as np
import torch
from torch.nn import functional as F

from .locks import digest
from .routes_map_extract import load,panel,SHA
from .routes_map_score import folds

SEED=20261228
PLAN="009afa9eaad7e7c3fc848422e8a88fd843fe2a1cb68edc2b44ca51c2d9f4e6d3"


def cpu():
    if (not __debug__ or os.environ.get("CUDA_VISIBLE_DEVICES")!="" or
            not set(os.sched_getaffinity(0))<=set(range(8,12)) or torch.get_num_threads()>4):
        raise RuntimeError("requires CPU 8-11 only and assertions")


def coordinates(n):
    """x first then y, both increasing in raster order."""
    if n not in (8,16):
        raise ValueError("expected 8 or 16")
    i=np.arange(n*n)
    xy=np.column_stack((i%n,i//n))
    local=xy%(n//2)
    g=2*(xy+.5)/n-1
    b=np.sign(g)
    l=4*(local+.5)/n-1
    inner=((local>0)&(local<n//2-1)).all(1)
    return dict(G=g,B=b,L=l,R=(l-1)/2,swap=(l-b)/2,inner=inner)


def sample(products):
    """Exactly one visit per cell x child per product, independent of outcomes."""
    values=np.asarray(products)
    out=np.empty((len(values),32),dtype=np.int64)
    rng=np.random.default_rng(SEED)
    for cat in np.unique(values):
        indices=np.flatnonzero(values==cat)
        if len(indices)!=32:
            raise ValueError("expected 32 training views per product")
        children=np.stack([rng.permutation(4) for _ in range(256)])
        for rep in range(4):
            local=rng.permutation(64).reshape(8,8)
            base=local//8*16+local%8
            cells=(base[:,:,None]+np.array([0,8,128,136])).reshape(8,-1)
            out[indices[8*rep:8*(rep+1)]]=4*cells+children[cells,rep]
        assert np.array_equal(np.sort(out[indices].ravel()),np.arange(1024))
    return out


def design(x):
    u=F.normalize(x.float(),dim=-1)
    return F.pad(u,(0,1),value=1.)


def fit(grams,crosses,exclude):
    """Pooled normal equations for the other products. No statistics from the held-out fold."""
    def combine(src):
        keep=[a for f,a in enumerate(src) if f!=exclude]
        return sum(keep[1:],keep[0].clone())
    gram=combine(grams)
    cross=combine(crosses)
    gram.diagonal()[:-1].add_(1.)
    return torch.cholesky_solve(cross,torch.linalg.cholesky(gram))


@torch.no_grad()
def train(out):
    cpu()
    assert digest(out/"plan.md")==PLAN
    rows=panel()
    fold=folds(rows)
    products=np.asarray([r["category"] for r in rows])
    selected=sample(products)
    assert len(rows)==768 and len(np.unique(products))==24
    xy=torch.from_numpy(coordinates(16)["G"])
    orient=torch.tensor([[-1,-1],[1,-1],[-1,1],[1,1]],dtype=torch.float64)
    groups={str(p):int(i) for p,i in zip(products,fold)}
    assert all(groups[p]==i for p,i in zip(products,fold))
    start=time.monotonic()
    with (out/"train.jsonl").open("x") as stream:
        # Hold only one product fold of sub-sampled vectors at a time.
        grams={key:[] for key in ("z","h16")}
        cross={key:[] for key in grams}
        for f in range(4):
            subset=np.flatnonzero(fold==f)
            assert len(subset)==192
            feats={k:[] for k in grams}
            for i in subset:
                row=rows[i]
                data,key,sha=load(row["view_id"],row["image_sha256"])
                idx=torch.from_numpy(selected[i])
                feats["z"].append(data["z"][idx//4])
                feats["h16"].append(data["h16"].flatten(0,1)[idx])
                print(json.dumps(dict(group=row["group_id"],fold=f,key=key,sha=sha,indices=idx.tolist())),
                      file=stream)
            idx=torch.from_numpy(selected[subset].ravel())
            for name,batches in feats.items():
                x=design(torch.cat(batches)).double()
                y=xy[idx//4]
                if name=="h16":
                    y=torch.cat((y,orient[idx%4]),dim=1)
                assert x.shape[0]==6144 and y.sum(0).abs().max()==0
                grams[name].append(x.T@x)
                cross[name].append(x.T@y)
                del x
            print("fold",f,"elapsed",round(time.monotonic()-start,2),flush=True)
    heads={}
    for name in grams:
        for f in range(4):
            solution=fit(grams[name],cross[name],f)
            assert torch.isfinite(solution).all()
            heads[f"{name}{f}"]=solution.numpy()
        grams[name].clear()
    with (out/"heads.npz").open("xb") as stream:
        np.savez(stream,**heads)
    info=dict(plan=PLAN,source=digest(Path(__file__)),manifest=SHA,folds=groups,seed=SEED,
              train=digest(out/"train.jsonl"),heads=digest(out/"heads.npz"),n_fit=18432,
              torch=str(torch.__version__),numpy=np.__version__,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    with (out/"train.json").open("x") as stream:
        print(json.dumps(info,indent=2),file=stream)
    print("complete",round(time.monotonic()-start,2),"rss_kib",info["rss_kib"],"heads",info["heads"])


if __name__=="__main__":
    import sys
    train(Path(sys.argv[1]))
