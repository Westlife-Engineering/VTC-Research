"""M4. A 16-root quadtree cut with an exact, fixed number of leaves."""
from __future__ import annotations

import argparse
from functools import lru_cache
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from .routes import Routes, _means

# Frozen positive medians over the 61,440 training nodes. No runtime file access.
Z_MEDIAN = 5355.581115722656
D_MEDIAN = 0.013050658248026092
NORMALIZATION_SHA = "c3828f300facd692c1f2a78ad7258dbed970c6b9f376a2540b21782955a48f8a"
BUDGETS = (16,34,64,70)
COSTS = ("z","d","joint","guard","shift")
TREE_NAMES = tuple(f"tree_{cost}_{mode}" for cost in COSTS for mode in ("mean","peak"))
# One cell index per [root in raster order, child in raster order, pixel in raster order].
GRID = np.arange(256).reshape(4,2,2,4,2,2).transpose(0,3,1,4,2,5).reshape(16,4,4)
GRID.setflags(write=False)


def _wide(routes):
    if routes.hw!=(16,16) or len(routes.refs)!=1:
        raise ValueError("M4 expects one support and 16x16 merged cells")
    d = np.asarray(routes.wide,dtype=np.float64)
    if d.shape!=(256,) or not np.isfinite(d).all():
        raise ValueError("expected finite wide scores")
    return d


def _residuals(z):
    """Per-cell squared L2 to parent and child means. One host transfer per image."""
    cells = z.reshape(4,2,2,4,2,2,-1).permute(0,3,1,4,2,5,6).reshape(16,4,4,-1).float()
    errs = [(cells-cells.mean(dims,keepdim=True)).square_().sum(-1) for dims in ((1,2),(2,))]
    out = torch.stack(errs).cpu().numpy().astype(np.float64)
    if not np.isfinite(out).all():
        raise ValueError("nonfinite merger residual")
    return out


def _aggregate(sse):
    return np.column_stack((sse[0].sum((1,2)),sse[1].sum(2)))


def _deviation(d):
    values = d[GRID]
    return _aggregate([(values-values.mean(dims,keepdims=True))**2 for dims in ((1,2),(2,))])


def _weights(d):
    med = np.median(d)
    w = np.maximum(0.,d-med)
    return 1.+15.*w/w.max() if w.max()>0 else np.ones(256)


def _median(costs):
    values = np.asarray(costs)
    if not np.isfinite(values).all() or np.any(values<0) or not np.any(values>0):
        raise ValueError("expected positive training costs")
    return float(np.median(values[values>0]))


def calibrate(out):
    """Freeze all visual costs before reading any annotations or masks."""
    from .routes_map_extract import load, panel, SHA
    from .locks import digest
    rows = panel()
    support = lru_cache(maxsize=120)(load)
    z_costs,d_costs = [],[]
    archive = out/"costs.jsonl"
    start = time.monotonic()
    with archive.open("x") as stream:
        for i,r in enumerate(rows):
            q,qkey,qsha = load(r["view_id"],r["image_sha256"])
            ref,rkey,rsha = support(r["support_view_ids"][0],r["support_sha256s"][0])
            routes = Routes(q,[ref])
            d = _wide(routes)
            sse = _residuals(routes.z)
            z_costs.append(_aggregate(sse))
            d_costs.append(_deviation(d))
            record = dict(group=r["group_id"],query_key=qkey,query_sha=qsha,reference_key=rkey,
                          reference_sha=rsha,d=d.tolist(),sse=sse.tolist())
            print(json.dumps(record,allow_nan=False,separators=(",",":")),file=stream)
            if (i+1)%128==0:
                print(i+1,round(time.monotonic()-start,3),flush=True)
    values = dict(train=SHA,groups=len(rows),archive=digest(archive),
                  nodes=len(rows)*80,rule="positive-node-median-v1",
                  z_median=_median(z_costs),d_median=_median(d_costs),
                  z_positive=int(np.count_nonzero(z_costs)),d_positive=int(np.count_nonzero(d_costs)))
    with (out/"normalization.json").open("x") as stream:
        print(json.dumps(values,allow_nan=False,indent=2,sort_keys=True),file=stream)
    print(values,digest(out/"normalization.json"))


def node_costs(name,d,sse):
    """One root cost and four child costs per row. Single-cell leaves always cost zero."""
    if name=="z":
        return _aggregate(sse)
    if name=="d":
        return _deviation(d)
    if name=="joint":
        return _aggregate(sse)/Z_MEDIAN+_deviation(d)/D_MEDIAN
    if name in ("guard","shift"):
        w = _weights(d)
        if name=="shift":
            w = np.roll(w.reshape(16,16),(8,8),axis=(0,1)).ravel()
        return _aggregate(sse*w[GRID])
    raise ValueError("unknown cost")


@lru_cache(maxsize=16)
def _predecessors(budget):
    # Reverse choice order: prefer more splits at the earliest raster root on equal costs.
    prev = np.arange(budget+1)[None,:]-np.arange(5,-1,-1)[:,None]
    prev[prev<0] = budget+1
    return prev


def solve(costs,n_splits):
    """Exact minimum over a forest. Ties use raster order of roots, then of children."""
    costs = np.asarray(costs,dtype=np.float64)
    if (costs.ndim!=2 or costs.shape[1]!=5 or not len(costs) or not np.isfinite(costs).all()
            or np.any(costs<0) or type(n_splits)!=int or not 0<=n_splits<=len(costs)*5):
        raise ValueError("invalid tree costs or split budget")
    # At fixed child split count, remove the highest child costs and retain the others.
    child = costs[:,1:]
    rank = np.argsort(-child,axis=1,kind="stable")
    ordered = np.take_along_axis(child,rank,axis=1)
    # Columns correspond to split counts 5,4,3,2,1,0 respectively.
    options = np.column_stack((np.zeros(len(costs)),ordered[:,::-1].cumsum(1),costs[:,0]))
    previous = _predecessors(n_splits)
    dp = np.full(n_splits+2,np.inf)
    dp[0] = 0.
    back = np.empty((len(costs),n_splits+1),dtype=np.int8)
    for root in range(len(costs)-1,-1,-1):
        candidates = options[root,:,None]+dp[previous]
        back[root] = 5-candidates.argmin(0)
        dp[:-1] = candidates.min(0)
    remaining = n_splits
    levels = []
    for row in back:
        take = int(row[remaining])
        remaining -= take
        levels.append(take)
    assert remaining==0 and np.isfinite(dp[n_splits])
    # A split mask marks precisely the non-leaves replaced by their four children.
    split = np.zeros_like(costs,dtype=bool)
    split[:,0] = np.asarray(levels)>0
    split[np.arange(len(costs))[:,None],rank+1] = np.arange(4)<np.asarray(levels)[:,None]-1
    return split,float(dp[n_splits])


def _cut(split,d):
    leaves = []
    for block,m in zip(GRID,split,strict=True):
        if not m[0]:
            leaves.append(sorted(block.ravel().tolist()))
            continue
        for quadrant,open_child in zip(block,m[1:],strict=True):
            if open_child:
                leaves.extend([j] for j in quadrant.tolist())
            else:
                leaves.append(quadrant.tolist())
    ordered = sorted((max(g,key=d.__getitem__),g) for g in leaves)
    return [g for i,g in ordered],[i for i,g in ordered]


@torch.no_grad()
def tree_slot(routes,name,k):
    """One compressed query slot. Only the split objective may see shifted anomaly scores."""
    if name not in TREE_NAMES or type(k)!=int or k not in BUDGETS:
        raise ValueError("unsupported M4 route or budget")
    _,cost,mode = name.split("_")
    d = _wide(routes)
    sse = _residuals(routes.z) if cost!="d" else None
    split,loss = solve(node_costs(cost,d,sse),(k-16)//3)
    groups,anchors = _cut(split,d)
    idx = torch.tensor(anchors,dtype=torch.long,device=routes.z.device)
    values = _means(routes.z,groups) if mode=="mean" else routes.z.index_select(0,idx)
    meta = dict(name=name,hw=[16,16],k=k,peaks=anchors,area=list(map(len,groups)),
                reduction=mode,selected_wide=d[anchors].tolist(),cost=cost,objective=loss,
                split_nodes=np.flatnonzero(split).tolist())
    if cost=="joint":
        meta["normalization_sha256"] = NORMALIZATION_SHA
    return dict(z=values,idx=idx,sources=groups,meta=meta)


def _cost_rows(out):
    from .locks import digest
    from .routes_map_extract import SHA
    p = out/"normalization.json"
    if digest(p)!=NORMALIZATION_SHA:
        raise ValueError("expected locked training normalization")
    meta = json.loads(p.read_text())
    expected = (Z_MEDIAN,D_MEDIAN,SHA,digest(out/"costs.jsonl"))
    if (meta["z_median"],meta["d_median"],meta["train"],meta["archive"])!=expected:
        raise ValueError("cost archive changed")
    with (out/"costs.jsonl").open() as stream:
        for line in stream:
            yield json.loads(line)


def _fixed(k,d):
    """Uniform roots, the 8x8 grid, or the B5 primary + second opening with peak anchors."""
    split = np.zeros((16,5),bool)
    if k>16:
        split[:,0] = True
    if k==70:
        from .routes_action import _candidate_plan, GROUPS
        # The primary/second choice only inspects wide. Boundary and seed are unused here.
        plan = _candidate_plan(d,np.zeros(64),42)["cells"]
        for action in ("primary","second"):
            first = GROUPS[plan[action]][0]
            r,c = np.argwhere(GRID[:,:,0]==first)[0]
            split[r,c+1] = True
    return split


def _leaf_cost(c,split):
    left = np.column_stack((~split[:,0],split[:,0,None]&~split[:,1:]))
    return float(c[left].sum())


def _freeze(out):
    from .locks import digest
    target = out/"cuts.jsonl"
    with target.open("x") as stream:
        for r in _cost_rows(out):
            d,sse = np.asarray(r["d"]),np.asarray(r["sse"])
            costs = {key:node_costs(key,d,sse) for key in COSTS}
            cuts = []
            for k in BUDGETS:
                masks = {}
                for key,c in costs.items():
                    split,loss = solve(c,(k-16)//3)
                    assert np.isclose(_leaf_cost(c,split),loss,rtol=1e-12)
                    masks[key] = split
                if k in (16,64,70):
                    masks["second" if k==70 else "uniform"] = _fixed(k,d)
                for key,split in masks.items():
                    groups,peaks = _cut(split,d)
                    assert len(groups)==k and sorted(sum(groups,[]))==list(range(256))
                    assert all(_leaf_cost(costs[m],masks[m])<=_leaf_cost(costs[m],split)+1e-6 for m in COSTS)
                    cuts.append(dict(k=k,key=key,split=np.flatnonzero(split).tolist(),peaks=peaks))
                wide = np.argsort(-d,kind="stable")[:k]
                cuts.append(dict(k=k,key="wide",peaks=sorted(wide.tolist())))
            print(json.dumps(dict(group=r["group"],cuts=cuts),separators=(",",":")),file=stream)
    receipt = dict(normalization=NORMALIZATION_SHA,cuts=digest(target))
    with (out/"frozen.json").open("x") as stream:
        print(json.dumps(receipt),file=stream)
    print(receipt)


def _exposure(d,cut,costs):
    """Linear contribution of each original cell. Responsibility and value source differ."""
    k,key = cut["k"],cut["key"]
    peaks = cut["peaks"]
    peak = np.zeros(256)
    peak[peaks] = 1.
    stats = {}
    if key=="wide":
        mean = peak.copy()
        single = peak.copy()
    else:
        split = np.zeros((16,5),bool)
        split.flat[cut["split"]] = True
        groups,indices = _cut(split,d)
        assert indices==peaks and len(groups)==k
        mean = np.zeros(256)
        for g in groups:
            mean[g] = 1./len(g)
        single = (mean==1.).astype(float)
        stats.update({"loss_"+m:_leaf_cost(c,split) for m,c in costs.items()})
        stats.update(roots=int((~split[:,0]).sum()),singles=int(single.sum()))
    top = np.argsort(-d,kind="stable")[:8]
    stats.update(top1_mean=mean[top[0]],top8_mean=mean[top].mean(),
                 top8_peak=peak[top].mean(),top8_single=single[top].mean())
    return stats,mean,peak,single


def _score(out):
    """Mask access is confined to this final stage and is never needed by tree_slot."""
    from collections import defaultdict
    from .locks import digest
    from .routes_map_extract import panel
    from .routes_geometry_score import _mask
    from .score import bootstrap,interval
    frozen = json.loads((out/"frozen.json").read_text())
    if frozen!=dict(normalization=NORMALIZATION_SHA,cuts=digest(out/"cuts.jsonl")):
        raise ValueError("cut archive changed")
    records = [json.loads(s) for s in (out/"cuts.jsonl").read_text().splitlines()]
    rows = panel()
    assert [r["group"] for r in records]==[r["group_id"] for r in rows]
    stats = defaultdict(list)
    for rec,row,r in zip(records,rows,_cost_rows(out),strict=True):
        assert rec["group"]==r["group"]
        d,sse = np.asarray(r["d"]),np.asarray(r["sse"])
        costs = {m:node_costs(m,d,sse) for m in COSTS}
        mask = _mask(row) if row["visibility"]=="visible" else np.zeros(256)
        for cut in rec["cuts"]:
            values,mean,peak,single = _exposure(d,cut,costs)
            values.update(mean=mean@mask,peak=peak@mask,single=single@mask,
                          touch=float(peak@mask>0),half=float(peak@mask>=.5))
            stats[cut["k"],cut["key"]].append(values)
    categories = np.asarray([r["category"] for r in rows])
    pixels = np.asarray([r["mask_pixels"] for r in rows])
    slices = dict(visible=pixels>0,tiny=(pixels>0)&(pixels<=1048))
    results,paired = {},{}
    for (k,key),values in stats.items():
        assert len(values)==768
        name = str(k)+"_"+key
        metrics = ("mean","peak","single","touch","half")
        results[name] = {f:float(np.mean([r[f] for r in values])) for f in values[0] if f not in metrics}
        for tag,sel in slices.items():
            sample = np.asarray([[r[f] for f in metrics] for r in values])[sel]
            results[name][tag] = dict(n=len(sample),**dict(zip(metrics,sample.mean(0))))
            if key not in ("guard","joint","d"):
                continue
            for ref in ("z","shift","uniform","second","wide"):
                if (k,ref) not in stats:
                    continue
                prior = np.asarray([[r[f] for f in metrics] for r in stats[k,ref]])[sel]
                diff = sample-prior
                reps = bootstrap(diff,categories[sel],2000,20261228)
                paired[name+"-"+ref+"-"+tag] = {
                    f:dict(delta=diff[:,i].mean(),up=int((diff[:,i]>1e-9).sum()),
                           down=int((diff[:,i]<-1e-9).sum()),**interval(reps[:,i]))
                    for i,f in enumerate(metrics)}
    with (out/"diagnostics.json").open("x") as stream:
        json.dump(dict(**frozen,groups=len(rows),results=results,paired=paired),stream,allow_nan=False,indent=2)
    print(digest(out/"diagnostics.json"))


def _timing(out):
    """CPU route only. Reuse precomputed wide and cached CPU z for all measured calls."""
    from .routes_map_extract import panel,load
    from .locks import digest
    from .routes_merge import merge_slot
    if digest(out/"cuts.jsonl")!=json.loads((out/"frozen.json").read_text())["cuts"]:
        raise ValueError("not the frozen cuts")
    cuts = [json.loads(x) for x in (out/"cuts.jsonl").read_text().splitlines()]
    rows = panel()
    order = np.random.default_rng(42).permutation(len(rows))
    sample = set()
    cats = set()
    for i in order:
        p = rows[i]["category"]
        if p not in cats:
            cats.add(p)
            sample.add(i)
    assert len(sample)==24
    results = []
    rng = np.random.default_rng(42)
    names = [("merge_anchor",64),("merge_peak",64)]
    names.extend((n,k) for k in (64,70) for n in TREE_NAMES)
    for i,(r,row,rec) in enumerate(zip(_cost_rows(out),rows,cuts,strict=True)):
        if i not in sample:
            continue
        q,qid,qsha = load(row["view_id"],row["image_sha256"])
        ref,rid,rsha = load(row["support_view_ids"][0],row["support_sha256s"][0])
        assert (qid,qsha,rid,rsha)==(r["query_key"],r["query_sha"],r["reference_key"],r["reference_sha"])
        pair = Routes(q,[ref])
        pair.wide = r["d"]
        anchors = {(cut["key"],cut["k"]):cut["peaks"] for cut in rec["cuts"]}
        for rep in range(4):
            for j in rng.permutation(len(names)):
                name,k = names[j]
                fn = tree_slot if name.startswith("tree_") else merge_slot
                start = time.perf_counter_ns()
                slot = fn(pair,name,k)
                elapsed = (time.perf_counter_ns()-start)*1e-6
                cost = name.split("_")[1] if fn==tree_slot else "uniform"
                assert slot["idx"].tolist()==anchors[cost,k]
                if rep:
                    results.append(dict(group=r["group"],route=name,k=k,rep=rep,ms=elapsed))
    with (out/"cpu.jsonl").open("x") as stream:
        for row in results:
            print(json.dumps(row,allow_nan=False),file=stream)
    print(digest(out/"cpu.jsonl"))
    for name,k in names:
        x = [r["ms"] for r in results if (r["route"],r["k"])==(name,k)]
        print(name,k,len(x),*np.percentile(x,[50,90]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("calibrate","freeze","score","timing"))
    parser.add_argument("out",type=Path)
    a = parser.parse_args()
    if (not __debug__ or os.environ.get("CUDA_VISIBLE_DEVICES")!="" or len(os.sched_getaffinity(0))>4
            or a.out.resolve().parent!=(Path(os.environ["LT_ROOT"])/"scores").resolve()
            or not a.out.name.startswith("tree-pool-")):
        raise ValueError("expected CPU-only work in dedicated score directory")
    {"calibrate":calibrate,"freeze":_freeze,"score":_score,"timing":_timing}[a.stage](a.out)


if __name__=="__main__":
    main()
