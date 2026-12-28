"""Stress test product transfer, unavailable classes and training-prior dependence."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch

from .regions_compact import CANDIDATES
from .regions_probe import labels, read, targets, attention, _inputs, _ridge, TYPES
from .regions_score import _products, _paired
from .routes_map_extract import panel
from .routes_map_score import folds


def _balanced(blocks, target, keep):
    """Equal total squared-error weight per represented class. Preserve feature scaling."""
    y = target[keep].double()
    counts = y.sum(0)
    weight = (y/counts.clamp_min(1)).sum(1)
    weight = weight / weight.mean()
    z = []
    for x in blocks.values():
        frozen = x.double()
        delta = frozen - frozen[keep].mean(0)
        scale = delta[keep].square().sum(1).mean().sqrt().clamp_min(1e-5)
        z.append(delta/(scale*np.sqrt(len(blocks))))
    z = torch.cat(z,dim=1)
    xbar = (weight[:,None]*z[keep]).mean(0)
    ybar = (weight[:,None]*y).mean(0)
    design = weight.sqrt()[:,None]*(z[keep]-xbar)
    gram = design @ design.T
    gram.diagonal().add_(1.)
    coef = design.T @ torch.linalg.solve(gram, weight.sqrt()[:,None]*(y-ybar))
    return (z-xbar) @ coef + ybar


def _fit(data, y, name, block):
    weights = attention(data["peak"])
    scores = torch.empty((len(y),13),dtype=torch.double)
    balanced = torch.empty((len(y),8),dtype=torch.double)
    for task, section in zip(("vis","type","loc"), (slice(0,1),slice(1,9),slice(9,13))):
        blocks = {k:_inputs(data[k], weights, task) for k in CANDIDATES[name]}
        x = torch.cat(list(blocks.values()), dim=1).double()
        for f in torch.unique(block):
            train = block!=f
            keep, target = targets(y, train, task)
            coef,bias = _ridge(blocks,target,keep,1.)
            scores[~train,section] = (x @ coef+bias).reshape(len(y),-1)[~train]
            if task == "type":
                balanced[~train] = _balanced(blocks,target,keep)[~train]
    assert torch.isfinite(scores).all() and torch.isfinite(balanced).all()
    alt = scores.clone()
    alt[:,1:9] = balanced
    return scores.numpy(),alt.numpy()


def _tally(score, y, product):
    v = y[:,0]==1
    t = score[:,1:9].argmax(1)==y[:,1]
    l = score[:,9:].argmax(1)==y[:,2]
    yes = score[:,0]>.5
    by_class = [int(t[y[:,1]==i].sum()) for i in range(8)]
    macro = np.mean([t[y[:,1]==i].mean() for i in range(8)])
    rare = np.isin(y[:,1],[1,2,4,6])
    stats = dict(type=int(t.sum()),loc=int(l.sum()),joint=int((l&t).sum()),
                 three=int((l&t&yes).sum()),macro=float(macro),by_class=by_class,
                 rare=int(t[rare].sum()), by_product={str(p):int(t[product==p].sum()) for p in np.unique(product)})
    return stats,{"type":(t,v),"joint":(t&l,v),"rare":(t,rare)}


@torch.inference_mode()
def run(out):
    rows = panel()
    y = labels(rows)
    product = np.array([r["category"] for r in rows])
    block = folds(rows)
    setup = _products(product, block)
    data = read(out, rows)
    four = json.loads((out/"compact-1.json").read_text())
    results = {}
    for scheme,idx in (("fold",block),("lopo",np.unique(product,return_inverse=True)[1])):
        events,stats,pred = {},{},{}
        for name in ("compact","merger_peak","peak"):
            raw, balanced = _fit(data,y,name,torch.as_tensor(idx))
            if scheme == "fold":
                np.testing.assert_array_equal(raw, four["pred"][name])
            for suffix,scores in (("",raw),("_equal",balanced)):
                a = name+suffix
                stats[a],events[a] = _tally(scores,y.numpy(),product)
                pred[a] = scores.tolist()
                print(scheme,a,{k:v for k,v in stats[a].items() if k!="by_product"},flush=True)
        pairs = {}
        for a,b in (("compact","merger_peak"),("compact","peak"),("compact_equal","compact")):
            pairs[a+"-"+b] = {k:_paired(hit,events[b][k][0],mask,product,setup)
                               for k,(hit,mask) in events[a].items() if k!="rare"}
        results[scheme] = dict(stats=stats,pairs=pairs)
        with (out/f"challenge-{scheme}.json").open("x") as stream:
            json.dump(dict(ids=[r["group_id"] for r in rows],pred=pred),stream,allow_nan=False)
            stream.write("\n")
    with (out/"challenge.json").open("x") as stream:
        json.dump(dict(order=TYPES,results=results),stream,allow_nan=False,indent=2)
        stream.write("\n")


if __name__ == "__main__":
    import sys
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "" and len(os.sched_getaffinity(0)) <= 4
    run(Path(sys.argv[1]))
