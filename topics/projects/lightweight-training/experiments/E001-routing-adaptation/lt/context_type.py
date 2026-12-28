"""Read type information at unchanged wide anchors. No labels or file reads at deployment."""
from __future__ import annotations

import argparse
from collections import defaultdict
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

SHA = {"route":"0d34b6ea2ae1b87f2a7548a88be6148354255776f19f73f456517dc433c0e43a",
       "warm":"4556302aed5a38f9cdbd1a5b3267716c6e4ef7b5e4e697242a3dbd722f3c6632",
       "tune":"05c72685647a7a05b99b97b0e51de083bfb8ef204669fca346fa280e1f5b447d"}
TYPES = ("AK","BX","CH","HS","PS","QS","YW","ZW")
KINDS = ("peak","near","ring","wrong","local","center","white","self","rolled","normal","constant")
FEATURES = tuple("ctx_"+name for name in (*KINDS,"uniform","gate_roll","merger","unordered","reverse"))
SHIFTS = tuple((dy,dx) for dy in (-1,0,1) for dx in (-1,0,1) if dy or dx)
GAIN = 32.


@lru_cache(maxsize=4)
def _grid(device):
    """Eight oriented adjacent 14px subpatches, indexed in Qwen raster-after-merge order."""
    grid = torch.arange(1024,device=device).view(16,16,2,2).permute(0,2,1,3).reshape(32,32)
    y,x = torch.where(grid>=0)
    order = grid.flatten().argsort()
    y,x = y[order],x[order]
    pad = F.pad(grid,(1,1,1,1),value=-1)
    return torch.stack([pad[y+1+i,x+1+j] for i,j in SHIFTS])


def _ring(sim,child,grid,ordering="aligned"):
    """Predict a normal counterpart from neighbors only. Never use center similarity here."""
    around = grid[:,child]
    valid = around>=0
    # All available query offsets must also exist around a candidate normal patch.
    if ordering=="unordered":
        # Mean of all n*n cross-offset dot products over exactly the same n valid offsets.
        # Query and reference offsets are still both masked at the query boundary.
        block=sim[around.clamp_min(0)[:,None,:,None],grid.clamp_min(0)[None,:,None,:]]
        use=valid[:,None,:] & valid[None,:,:]
        score=(block*use[:,:,:,None]).sum((0,1))/valid.sum(0).square()[:,None]
    else:
        if ordering=="reverse":
            # Reverse only the valid query offsets. Opposite directions in an interior window.
            ranks=valid.long().cumsum(0)-1
            target=(valid.sum(0)-1-ranks).clamp_min(0)
            source=((ranks[:,None,:]==target[None,:,:]) & valid[:,None,:]).long().argmax(0)
            around=around.gather(0,source)
        elif ordering!="aligned":
            raise ValueError("unknown neighborhood ordering")
        score = sim[around.clamp_min(0)[:,:,None],grid.clamp_min(0)[:,None,:]]
        score = (score*valid[:,:,None]).sum(0)/valid.sum(0)[:,None]
    score.masked_fill_((valid[:,:,None] & (grid[:,None,:]<0)).any(0),-torch.inf)
    ids = score.argsort(dim=1,descending=True,stable=True)[:,:4]
    weights = (score.gather(1,ids)*20.).softmax(1)
    return ids,weights


def _contrast(x,background):
    """Standardize each channel against support texture. Half-RMS floor limits flat channels."""
    var,mean = torch.var_mean(background,dim=0,correction=0)
    return (x-mean)/(var+.25*var.mean()).clamp_min(1e-12).sqrt()


@torch.no_grad()
def _vectors(pair,idx,kinds):
    if pair.hw!=(16,16) or len(pair.refs)!=1 or idx.ndim!=1 or not 1<=len(idx)<=256:
        raise ValueError("one 448 query, one normal support and a non-empty anchor list required")
    q,r = pair.q["h16"],pair.refs[0]["h16"]
    if q.shape!=r.shape or q.shape!=(256,4,1280):
        raise ValueError("expected post-window h16[256,4,1280]")
    q,r = [F.normalize(t.float().flatten(0,1),dim=1) for t in (q,r)]
    grid = _grid(idx.device)
    sim = q@r.T
    high,best = sim.view(256,4,1024).max(2)
    d,child = (1-high).max(1)
    at = idx*4+child[idx]
    peak = q[at]
    anchors = best.flatten()[at]
    outputs = {}
    if any(k in kinds for k in ("ring","wrong","normal")):
        donors,w = _ring(sim,at,grid)
        normal = (r[donors]*w[:,:,None]).sum(1)
    for mode in kinds:
        if mode=="peak":
            v = peak
        elif mode=="near":
            v = peak-r[anchors]
        elif mode=="ring":
            v = peak-normal
        elif mode in ("unordered","reverse"):
            points,mix = _ring(sim,at,grid,ordering=mode)
            v = peak-(r[points]*mix[:,:,None]).sum(1)
        elif mode=="wrong":
            # Same predicted counterpart vectors, incompatible receiving positions.
            v = peak-normal.roll(len(idx)//2,0)
        elif mode=="normal":
            v = normal
        elif mode=="local":
            around = grid[:,at]
            nb = (q[around.clamp_min(0)]*(around>=0)[:,:,None]).sum(0)/(around>=0).sum(0)[:,None]
            v = peak-nb
        elif mode=="center":
            v = peak-r.mean(0)
        elif mode=="white":
            v = _contrast(peak,r)
        elif mode=="self":
            v = _contrast(peak,q)
        elif mode=="constant":
            v = torch.ones_like(peak)
        elif mode=="rolled":
            v = peak.roll(len(idx)//2,0)
        else:
            raise ValueError(mode)
        outputs[mode] = F.normalize(v,dim=-1)
    return d,at,outputs


@torch.no_grad()
def content(pair,slot,feature):
    """Gate followed by RMS-normalized content, 1280 channels or 3584 for ctx_merger."""
    if feature not in FEATURES or slot["meta"]["name"]!="wide":
        raise ValueError("requires fixed wide positions and a context feature")
    idx = slot["idx"]
    mode = feature.removeprefix("ctx_")
    with torch.autocast(device_type=idx.device.type,enabled=False):
        kind = "peak" if mode in ("uniform","gate_roll") else mode
        if pair.hw!=(16,16) or len(pair.refs)!=1 or not len(idx):
            raise ValueError("expected a 448 grid and one normal support")
        if kind=="merger":
            vector = F.normalize(pair.z[idx].float(),dim=1)
        else:
            _,_,vectors = _vectors(pair,idx,(kind,))
            vector = vectors[kind]
        d = torch.as_tensor(pair.wide,dtype=torch.float32,device=idx.device)[idx]
        gate = ((d-d.max())*GAIN).exp()
        if mode=="gate_roll":
            gate = gate.roll(len(idx)//2,0)
        elif mode=="uniform":
            gate = gate.mean().expand_as(gate)
        return torch.cat((gate[:,None],math.sqrt(vector.size(1))*vector),dim=1)


@torch.no_grad()
def perturb(slot,policy):
    """Post-training intervention. Return a copy, leaving the original slot and map untouched."""
    x = slot["extra"]
    if (slot["meta"].get("evidence") not in FEATURES or slot["meta"].get("name")!="wide"
            or x.ndim!=2 or x.size(1) not in (1289,3593) or x.size(0)!=len(slot["idx"])):
        raise ValueError("expected a combined map + gate + context layout")
    if policy not in ("gate_roll","vector_roll","both_roll","uniform","off"):
        raise ValueError("unknown context intervention")
    y = x.clone()
    shift = len(x)//2
    if policy in ("gate_roll","both_roll"):
        y[:,8] = x[:,8].roll(shift,0)
    if policy in ("vector_roll","both_roll"):
        y[:,9:] = x[:,9:].roll(shift,0)
    if policy=="uniform":
        y[:,8] = x[:,8].mean()
    if policy=="off":
        y[:,8] = 0.
    return {**slot,"extra":y,"meta":dict(slot["meta"],context_control=policy)}


def _panel(names):
    from .data import load_rows
    from .locks import ROOT,digest
    rows = []
    for name in names:
        p = ROOT/"manifests"/(name+".jsonl")
        assert digest(p)==SHA[name]
        source = load_rows(p)
        assert all(r["role"]==r["support_role"]=="train" for r in source)
        rows.extend(r for r in source if r["questions"]["vis"]["semantic_answer"]=="Yes")
    assert len({r["group_id"] for r in rows})==len(rows)
    assert not {r["group_id"] for r in rows}&{r["support_group_ids"][0] for r in rows}
    return rows


def extract(out,names):
    """Fixed image descriptors; visibility restricts the diagnostic cohort before extraction."""
    from .routes import Routes
    from .routes_map_extract import load
    from .locks import digest
    support = lru_cache(maxsize=120)(load)
    results = defaultdict(list)
    prefix = "-".join(names)
    start = time.monotonic()
    with (out/f"{prefix}-inputs.jsonl").open("x") as stream:
        for i,row in enumerate(_panel(names)):
            q,qid,qsha = load(row["view_id"],row["image_sha256"])
            r,rid,rsha = support(row["support_view_ids"][0],row["support_sha256s"][0])
            pair = Routes(q,[r])
            slot = pair.route("wide",64)
            idx = slot["idx"]
            d,at,v = _vectors(pair,idx,KINDS)
            assert torch.equal(d,torch.tensor(pair.wide))
            v["merger"] = F.normalize(slot["z"].float(),dim=1)
            w = (GAIN*d[idx]).softmax(0)
            results["score"].append(d[idx].sort(descending=True).values)
            results["single"].append(v["peak"][w.argmax()])
            for key,x in v.items():
                results[key].append(w@x)
            results["uniform"].append(v["peak"].mean(0))
            info = dict(group=row["group_id"],query=qid,qsha=qsha,ref=rid,rsha=rsha,
                        selected=idx.tolist(),child=at.tolist(),effective=float(w.square().sum().reciprocal()))
            print(json.dumps(info,allow_nan=False),file=stream)
            if (i+1)%96==0:
                print(i+1,round(time.monotonic()-start,2),flush=True)
    file = out/f"{prefix}.npz"
    with file.open("xb") as stream:
        np.savez(stream,**{key:torch.stack(xs).numpy() for key,xs in results.items()})
    print(digest(file))


def fit_predict(x,y,fold,balanced=False):
    """Train a distinct linear eight-class map for each held-out product block."""
    x = np.asarray(x,np.float64)
    out = np.empty((len(x),len(TYPES)),np.float64)
    for f in np.unique(fold):
        train = fold!=f
        yfit = y[train]
        t = np.eye(len(TYPES))[yfit]
        z = x-x[train].mean(0)
        z /= max(np.linalg.norm(z[train])/np.sqrt(train.sum()),1e-8)
        weights = np.ones(len(t))
        if balanced:
            weights /= np.bincount(yfit)[yfit]
            weights /= weights.mean()
        z -= np.average(z[train],axis=0,weights=weights)
        center = np.average(t,axis=0,weights=weights)
        a = z[train]*np.sqrt(weights[:,None])
        b = (t-center)*np.sqrt(weights[:,None])
        gram = a@a.T
        gram.flat[::len(gram)+1] += 1.
        out[~train] = (z[~train]@a.T)@np.linalg.solve(gram,b)+center
    return out


def _data(out,names):
    from .locks import digest
    from .routes_map_score import folds
    rows = _panel(names)
    y = np.array([TYPES.index(r["questions"]["type"]["semantic_answer"]) for r in rows])
    fold = folds(rows)
    prefix = "-".join(names)
    info = [json.loads(s) for s in (out/f"{prefix}-inputs.jsonl").read_text().splitlines()]
    assert [r["group"] for r in info]==[r["group_id"] for r in rows]
    raw = out/f"{prefix}.npz"
    with np.load(raw) as blob:
        data = {key:blob[key] for key in blob.files}
    assert all(len(a)==len(rows) and np.isfinite(a).all() for a in data.values())
    x = np.eye(5)[[int(r["camera"][1:])-1 for r in rows]]
    # The constant control is exact. FP32 pooling noise must not act as a hidden score.
    data["constant"] = np.ones((len(rows),1))
    # For K=64, rolling the gate or rolling the values by 32 has identical pooled readout.
    data["gate_roll"] = data["rolled"]
    data["camera"] = x
    return rows,fold,y,data,dict(features=digest(raw),inputs=digest(out/f"{prefix}-inputs.jsonl"),
             effective=np.percentile([r["effective"] for r in info],[10,50,90]).tolist())


def _pairs(rows,y,ratio):
    """Score-time only. Every unordered cross-type pair with the same product and camera."""
    p = np.array([r["category"] for r in rows])
    c = np.array([r["camera"] for r in rows])
    area = np.array([r["mask_pixels"] for r in rows])
    i,j = np.triu_indices(len(rows),1)
    keep = (p[i]==p[j])&(c[i]==c[j])&(y[i]!=y[j])
    keep &= np.maximum(area[i],area[j])<=ratio*np.minimum(area[i],area[j])
    return i[keep],j[keep]


def assignment(scores,y,i,j):
    """Two-item assignment, cancelling any common class-specific score offset."""
    a,b = y[i],y[j]
    margin = (scores[i,a]-scores[j,a])-(scores[i,b]-scores[j,b])
    return (margin>0).astype(float)+.5*(margin==0)


def _difference(a,b,products):
    from .score import bootstrap,interval
    delta = a.astype(float)-b.astype(float)
    reps = bootstrap(delta[:,None],products,2000,20261228)
    return dict(n=len(a),products=len(set(products)),delta=delta.mean(),
                up=int((delta>0).sum()),down=int((delta<0).sum()),
                **interval(None if reps is None else reps[:,0]))


def assess(rows,fold,y,scores):
    p = np.array([r["category"] for r in rows])
    tests = {"all":_pairs(rows,y,np.inf),"similar":_pairs(rows,y,2.)}
    result,detail = {},{}
    for key,s in scores.items():
        guess = s.argmax(1)
        ok = guess==y
        other = s.copy()
        other[np.arange(len(y)),y] = -np.inf
        margin = s[np.arange(len(y)),y]-other.max(1)
        bins = np.bincount(y,minlength=len(TYPES))
        hits = np.bincount(y[ok],minlength=len(TYPES))
        info = dict(correct=int(ok.sum()),macro=float(np.mean(hits[bins>0]/bins[bins>0])),
                    margin=margin.mean(),by_type=hits.tolist(),
                    by_fold=[int(ok[fold==f].sum()) for f in range(4)])
        testscores = {}
        for name,(i,j) in tests.items():
            x = assignment(s,y,i,j)
            testscores[name] = x
            info[name] = dict(n=len(x),groups=len(set(i)|set(j)),products=len(set(p[i])),
                              accuracy=x.mean(),per_product=np.mean([x[p[i]==k].mean() for k in sorted(set(p[i]))]))
        result[key] = info
        detail[key] = dict(correct=ok,margin=margin,**testscores)
    for key,v in detail.items():
        result[key]["vs"] = {}
        for base in ("peak","near","wrong","merger","score","uniform"):
            if base not in detail or key==base:
                continue
            result[key]["vs"][base] = {
                f:_difference(x,detail[base][f],p[tests[f][0]] if f in tests else p)
                for f,x in v.items()}
    return dict(n=len(y),support=bins.tolist(),results=result)


def probe(out,names):
    from .locks import digest
    rows,fold,y,data,meta = _data(out,names)
    prefix = "-".join(names)
    for fit in ("ridge","balanced"):
        raw = out/f"{prefix}-{fit}-v2.npz"
        pred = {k:fit_predict(x,y,fold,fit=="balanced") for k,x in data.items()}
        with raw.open("xb") as stream:
            np.savez(stream,**pred)
        report = assess(rows,fold,y,pred)
        report.update(**meta,predictions=digest(raw),manifest={k:SHA[k] for k in names},fit=fit)
        with (out/f"{prefix}-{fit}-v2.json").open("x") as stream:
            json.dump(report,stream,indent=2,allow_nan=False)
        print(fit,report["n"],report["support"],meta["effective"])
        for key,m in report["results"].items():
            print(key,m["correct"],round(m["macro"],4),round(m["margin"],4),m["by_fold"],
                  round(m["all"]["accuracy"],4),round(m["similar"]["accuracy"],4))


HEADS = ("ridge","balanced","within")


def _fit_head(x,y,groups,mode):
    """The eight preference scores depend only on h16 at deployment."""
    if mode not in HEADS:
        raise ValueError("unknown readout")
    x = np.asarray(x,np.float64)
    onehot = np.eye(len(TYPES))[y]
    weight = np.ones(len(y))
    if mode=="balanced":
        weight /= np.bincount(y)[y]
        weight /= weight.mean()
    x0 = np.average(x,axis=0,weights=weight)
    y0 = np.average(onehot,axis=0,weights=weight)
    scale = max(np.linalg.norm(x-x.mean(0))/np.sqrt(len(x)),1e-8)
    a = (x-x0)/scale
    b = onehot-y0
    if mode=="within":
        ids = np.unique(groups,return_inverse=True)[1]
        def residual(data):
            means = np.zeros((ids.max()+1,data.shape[1]))
            np.add.at(means,ids,data)
            means /= np.bincount(ids)[:,None]
            return np.vstack((data,data-means[ids]))
        a,b = residual(a),residual(b)
    else:
        a,b = a*np.sqrt(weight[:,None]),b*np.sqrt(weight[:,None])
    gram = a@a.T
    gram.flat[::len(gram)+1] += 1.
    w = (a.T@np.linalg.solve(gram,b))/scale
    return np.vstack((w,y0-x0@w))


def transfer(out):
    """Fit on route, predict on warm+tune with each destination product absent from the fit."""
    from .locks import digest
    rows,f,y,x,meta = _data(out,["route"])
    test,ff,yy,xx,other = _data(out,["warm","tune"])
    assert {r["group_id"] for r in test}.isdisjoint(r["group_id"] for r in rows)
    for key in ("group_id","view_id"):
        assert {r[key] for r in rows+test}.isdisjoint(r["support_"+key+"s"][0] for r in rows+test)
    groups = np.array([r["category"]+"/"+r["camera"] for r in rows])
    out_scores = {}
    for feat in ("peak","merger","ring","near","uniform","rolled","score"):
        for head in (HEADS if feat=="peak" else ("ridge",)):
            scores = np.empty((len(test),8))
            for block in range(4):
                src,dst = f!=block,ff==block
                picked = [r for r,ok in zip(rows,src) if ok]
                held = [r for r,ok in zip(test,dst) if ok]
                for key in ("category","support_group_ids"):
                    def group(r):
                        return r[key] if key=="category" else r[key][0]
                    assert {group(r) for r in picked}.isdisjoint(group(r) for r in held)
                w = _fit_head(x[feat][src],y[src],groups[src],head)
                scores[dst] = xx[feat][dst]@w[:-1]+w[-1]
            out_scores[feat if head=="ridge" else head] = scores
    file = out/"route-to-warm-tune.npz"
    with file.open("xb") as stream:
        np.savez(stream,**out_scores)
    result = assess(test,ff,yy,out_scores)
    result.update(source=meta,target=other,predictions=digest(file))
    with (out/"transfer.json").open("x") as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
    for key,m in result["results"].items():
        print(key,m["correct"],m["macro"],m["by_fold"],m["by_type"],m["similar"])
    # Released matrices use only route. They are distinct from the cross-fitted diagnostic.
    file = out/"heads.npz"
    with file.open("xb") as stream:
        np.savez(stream,classes=TYPES,role=SHA["route"],source=meta["features"],n=len(rows),
                 **{m:_fit_head(x["peak"],y,groups,m).astype(np.float32) for m in HEADS})
    print("heads",digest(file))


@lru_cache(maxsize=6)
def load_head(path,sha,mode="ridge"):
    """Read one immutable CPU matrix. Move it once to the feature device outside the row loop."""
    from .locks import digest
    path = Path(path)
    if mode not in HEADS or digest(path)!=sha:
        raise ValueError("unverified type projection")
    with np.load(path,allow_pickle=False) as f:
        if tuple(f["classes"])!=TYPES or str(f["role"])!=SHA["route"] or int(f["n"])!=384:
            raise ValueError("wrong training panel or class order")
        w = torch.from_numpy(f[mode])
    if w.shape!=(1281,8) or w.dtype!=torch.float32 or not torch.isfinite(w).all():
        raise ValueError("invalid type coefficients")
    return w


@torch.no_grad()
def project(extra,head):
    """Transform gate | RMS q to gate | eight uncalibrated type scores. The map is separate."""
    if extra.ndim!=2 or extra.size(1)!=1281 or head.shape!=(1281,8):
        raise ValueError("expected ctx_peak content and a frozen type projection")
    with torch.autocast(device_type=extra.device.type,enabled=False):
        scores = (extra[:,1:].float()/math.sqrt(1280))@head[:-1]+head[-1]
        return torch.cat((extra[:,:1],scores),dim=1)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    cli.add_argument("stage",choices=("extract","probe","transfer"))
    args = cli.parse_args()
    if (not __debug__ or os.environ.get("CUDA_VISIBLE_DEVICES")!="" or len(os.sched_getaffinity(0))>5
            or args.out.resolve().parent!=(Path(os.environ["LT_ROOT"])/"scores").resolve()
            or not args.out.name.startswith("context-type-")):
        raise ValueError("expected isolated CPU score directory")
    if args.stage=="transfer":
        transfer(args.out)
    else:
        for names in (["route"],["warm","tune"]):
            (extract if args.stage=="extract" else probe)(args.out,names)


if __name__=="__main__":
    main()
