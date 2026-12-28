"""W1. Attribute a visible defect to quadrants of a fixed wide selection without re-routing."""
from __future__ import annotations

import argparse
from collections import defaultdict
from functools import lru_cache
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from .context_type import SHA

QUADS = ("upper-left","upper-right","lower-left","lower-right")
BUDGETS = (16,64)
RULES = ("peak","pair","mass","centroid","excess","neighbor","contrast","relative","roll")
HEADS = {"shape":("shape",),"q":("q",),"shape_q":("shape","q"),
         "shape_z":("shape","z"),"shape_roll":("shape","roll")}
GAIN = 32.


def _panel(names):
    from .data import load_rows
    from .locks import digest,ROOT
    rows = []
    for name in names:
        path = ROOT/"manifests"/(name+".jsonl")
        assert digest(path)==SHA[name]
        rows.extend(load_rows(path))
    assert all(r["role"]==r["support_role"]=="train" for r in rows)
    assert len({r["group_id"] for r in rows})==len(rows)
    assert {r["group_id"] for r in rows}.isdisjoint(r["support_group_ids"][0] for r in rows)
    return rows


@torch.no_grad()
def _anchors(pair,idx):
    """Most deviant child of each retained cell. No matching of labels or region hints."""
    q,r = [F.normalize(x["h16"].flatten(0,1).float(),dim=1) for x in (pair.q,pair.refs[0])]
    sim = q.view(256,4,-1)[idx].flatten(0,1)@r.T
    child = (1.-sim.amax(1)).reshape(-1,4).argmax(1)
    return q[4*idx+child],F.normalize(pair.z[idx].float(),dim=1)


def _scalar(idx,d,med,mad):
    """Read the selected positions plus the two global background scalars already used by E1."""
    idx = np.asarray(idx,dtype=np.int64)
    d = np.asarray(d,dtype=np.float64)
    if (len(idx) not in BUDGETS or d.shape!=idx.shape or idx.ndim!=1 or not np.isfinite(d).all()
            or idx.min()<0 or idx.max()>=256 or not (np.diff(idx)>0).all()):
        raise ValueError("expected sorted unique wide positions")
    # Positive y is down. Cell centers are in units of a half-image.
    y,x = idx//16,idx%16
    coords = (np.column_stack((y,x))+.5-8.)/8.
    quad = 2*(y>=8)+(x>=8)
    belongs = (np.arange(4)[:,None]==quad)
    top = np.where(belongs,d[None,:],med).clip(min=med)
    top = np.sort(top,axis=1)[:,::-1]
    peak = top[:,0]
    pair = top[:,:2].mean(1)
    w = np.exp(GAIN*(d-d.max()))
    mass = belongs@w
    log_mass = d.max()+np.log(mass.clip(min=1e-25))/GAIN
    log_mass = np.maximum(log_mass,med)
    contrast = log_mass-np.partition(log_mass,2)[2]
    relative = (peak-med)/max(mad,1e-4)
    excess = np.sqrt(belongs@np.maximum(0.,d-med)**2)
    # A high peak corroborated by another selected neighbor, including across a quadrant boundary.
    adj = np.maximum(abs(y[:,None]-y),abs(x[:,None]-x))==1
    partner = np.where(adj,d,med).max(1)
    joint = (d+partner)/2
    neighbor = np.where(belongs,joint,med).max(1)
    weight = w/w.sum()
    centroid = weight@coords
    signs = np.asarray([[-1,-1],[-1,1],[1,-1],[1,1]])
    # The axis signs choose the quadrant, magnitude describes distance from the center.
    center_scores = signs@centroid
    shifted = np.where(belongs,np.roll(d,len(d)//2),med).max(1)
    stats = dict(peak=peak,pair=pair,mass=log_mass,centroid=center_scores,
                 excess=excess,neighbor=neighbor,contrast=contrast,relative=relative,roll=shifted)
    # The peak and shifted controls retain the historical image-level two-cell mean.
    top_two = np.sort(d)[-2:].mean()
    alarm = {name:float(s.max()) for name,s in stats.items()}
    alarm["peak"] = alarm["roll"] = float(top_two)
    # Standardized spatial readout. Do not provide quadrant identity or product metadata.
    shape = np.column_stack((peak,pair,log_mass,contrast,relative,excess,neighbor,center_scores,
                             mass/w.sum(),belongs.mean(1),np.tile([top_two,med,mad],(4,1))))
    return stats,alarm,shape,belongs*weight


def _summary(pair,idx,q,z):
    d = np.asarray(pair.wide)
    med = float(np.partition(d,127)[127])
    mad = float(max(np.partition(abs(d-med),127)[127],1e-4)*1.4826)
    stats,alarm,shape,weights = _scalar(idx,d[idx],med,mad)
    w = torch.as_tensor(weights,device=q.device,dtype=torch.float32)
    feats = dict(shape=shape,q=(w@q).cpu().numpy(),z=(w@z).cpu().numpy(),
                 roll=(w@q.roll(len(idx)//2,0)).cpu().numpy())
    return stats,alarm,feats


def extract(out):
    from .routes import Routes
    from .routes_map_extract import load
    from .locks import digest
    start = time.monotonic()
    support = lru_cache(maxsize=120)(load)
    for name in SHA:
        rows = _panel([name])
        records = defaultdict(list)
        with (out/f"{name}-inputs.jsonl").open("x") as stream:
            for i,row in enumerate(rows):
                q,qkey,qsha = load(row["view_id"],row["image_sha256"])
                ref,rkey,rsha = support(row["support_view_ids"][0],row["support_sha256s"][0])
                pair = Routes(q,[ref])
                idx = pair.route("wide",64)["idx"]
                h,z = _anchors(pair,idx)
                info = dict(group=row["group_id"],query=qkey,qsha=qsha,ref=rkey,rsha=rsha)
                for k in BUDGETS:
                    ids = pair.route("wide",k)["idx"]
                    pos = torch.searchsorted(idx,ids)
                    assert torch.equal(idx[pos],ids)
                    loc,vis,features = _summary(pair,ids.numpy(),h[pos],z[pos])
                    records[f"loc{k}"].append(np.stack([loc[r] for r in RULES]))
                    records[f"vis{k}"].append([vis[r] for r in RULES])
                    for key,x in features.items():
                        records[f"{key}{k}"].append(x)
                    info[f"idx{k}"] = ids.tolist()
                print(json.dumps(info),file=stream)
                if (i+1)%192==0:
                    print(name,i+1,round(time.monotonic()-start,2),flush=True)
        with (out/f"{name}.npz").open("xb") as stream:
            np.savez(stream,**{key:np.stack(xs) for key,xs in records.items()})
        print(name,digest(out/f"{name}.npz"),digest(out/f"{name}-inputs.jsonl"),flush=True)


def _target(rows):
    """Only two existing training answers. No defect area or object type."""
    truth = []
    for r in rows:
        visible = r["questions"]["vis"]["semantic_answer"]=="Yes"
        loc = r["questions"]["loc"]["semantic_answer"]
        assert visible==(loc in QUADS)
        truth.append(QUADS.index(loc) if visible else -1)
    return np.asarray(truth)


def _load(out):
    from .locks import digest
    from .routes_map_score import folds
    rows = _panel(SHA)
    parts,files = defaultdict(list),{}
    ids = []
    for name in SHA:
        p = out/f"{name}.npz"
        index = out/f"{name}-inputs.jsonl"
        ids.extend(json.loads(s)["group"] for s in index.read_text().splitlines())
        files[name] = dict(features=digest(p),inputs=digest(index),manifest=SHA[name])
        with np.load(p) as file:
            for key,item in file.items():
                parts[key].append(item)
    assert ids==[r["group_id"] for r in rows] and len(rows)==1920
    return rows,folds(rows),{k:np.concatenate(x) for k,x in parts.items()},files


def _fit(blocks,target,train,mode):
    """Shared response across all four positions. Each component normalized on fitting products."""
    keys = HEADS[mode]
    y = (target[train,None]==np.arange(4)).astype(np.float64).ravel()
    means,scales,features = [],[],[]
    for key in keys:
        raw = blocks[key][train]
        x = torch.from_numpy(raw.reshape(-1,raw.shape[-1])).double()
        m = x.mean(0)
        centered = x-m
        sq = centered.square().mean(0)
        norm = (sq*x.shape[1]).sqrt() if key=="shape" else sq.sum().sqrt().expand_as(m)
        scale = norm.clamp_min(1e-6)*np.sqrt(len(keys))
        means.append(m)
        scales.append(scale)
        features.append(centered/scale)
    a = torch.cat(features,dim=1)
    b = torch.from_numpy(y-y.mean())
    if a.shape[1]<=len(y):
        gram = a.T@a
        gram.diagonal().add_(1.)
        coef = torch.linalg.solve(gram,a.T@b)
    else:
        gram = a@a.T
        gram.diagonal().add_(1.)
        coef = a.T@torch.linalg.solve(gram,b)
    coef = coef/torch.cat(scales)
    return np.append(coef.numpy(),y.mean()-float(torch.cat(means)@coef))


def _apply(blocks,mode,coef):
    pos = 0
    score = coef[-1]
    for key in HEADS[mode]:
        x = blocks[key]
        score = score+x@coef[pos:pos+x.shape[-1]]
        pos += x.shape[-1]
    assert pos+1==len(coef)
    return score


def train(out):
    from .locks import digest
    rows,fold,data,files = _load(out)
    is_fit = np.arange(len(rows))<768
    # Only route labels enter fitting. The target collection is never an argument of _fit.
    y = _target(rows[:768])
    arrays,heads = {},{}
    for k in BUDGETS:
        feats = {f:data[f+str(k)] for f in ("shape","q","z","roll")}
        for i,r in enumerate(RULES):
            arrays[f"{k}_{r}"] = np.column_stack((data[f"loc{k}"][:,i],data[f"vis{k}"][:,i]))
        for name in HEADS:
            key = f"{k}_{name}"
            pred = np.empty((len(rows),4))
            for f in range(4):
                keep = is_fit&(fold!=f)
                assert keep.sum()==576
                h = _fit({n:x[:768] for n,x in feats.items()},y,keep[:768],name)
                pred[fold==f] = _apply({n:x[fold==f] for n,x in feats.items()},name,h)
            arrays[key] = np.column_stack((pred,pred.max(1)))
            heads[key] = _fit({n:x[:768] for n,x in feats.items()},y,is_fit[:768],name)
            print(key,len(heads[key]),flush=True)
    for file,values in (("readouts.npz",arrays),("heads.npz",dict(train=SHA["route"],**heads))):
        with (out/file).open("xb") as stream:
            np.savez(stream,**values)
        files[file] = digest(out/file)
    with (out/"locked.json").open("x") as stream:
        print(json.dumps(files),file=stream)
    print(files)


@lru_cache(maxsize=16)
def load_head(path,sha,k,name):
    from .locks import digest
    if digest(Path(path))!=sha or k not in BUDGETS or name not in HEADS:
        raise ValueError("invalid W1 head request")
    with np.load(path,allow_pickle=False) as f:
        if str(f["train"])!=SHA["route"]:
            raise ValueError("wrong fit exposure")
        coeff = f[f"{k}_{name}"]
    if not np.isfinite(coeff).all():
        raise ValueError("nonfinite weights")
    return k,name,coeff


@torch.no_grad()
def readout(pair,slot,name="peak",head=None):
    """Four logit-like preferences and an alarm score. Read-only, with no option or label access."""
    if pair.hw!=(16,16) or len(pair.refs)!=1 or slot["meta"]["name"]!="wide":
        raise ValueError("requires an unmodified one-shot wide selection")
    idx = slot["idx"]
    ids = idx.detach().cpu().numpy()
    d = np.asarray(pair.wide)
    if name in RULES and head is None:
        med = float(np.partition(d,127)[127])
        mad = float(max(np.partition(abs(d-med),127)[127],1e-4)*1.4826)
        loc,vis,_,_ = _scalar(ids,d[ids],med,mad)
        return loc[name],vis[name]
    if head is None or head[:2]!=(len(idx),name):
        raise ValueError("head mismatch")
    if name=="shape":
        med = float(np.partition(d,127)[127])
        mad = float(max(np.partition(abs(d-med),127)[127],1e-4)*1.4826)
        feats = dict(shape=_scalar(ids,d[ids],med,mad)[2])
    else:
        with torch.autocast(device_type=idx.device.type,enabled=False):
            _,_,feats = _summary(pair,ids,*_anchors(pair,idx))
    response = _apply(feats,name,head[2])
    return response,float(response.max())


def _assignment(s,y,i,j):
    """How often do two fixed outputs prefer the correct pairing to the two known quadrant labels?"""
    a,b = y[i],y[j]
    margin = (s[i,a]-s[j,a])-(s[i,b]-s[j,b])
    return (margin>0).astype(float)+.5*(margin==0)


def _win(a,b):
    return (a>b).astype(float)+.5*(a==b)


def _paired(delta,products):
    from .score import bootstrap,interval
    reps = bootstrap(delta[:,None],products,2000,20261228)
    return dict(n=len(delta),products=len(set(products)),delta=delta.mean(),
                up=int((delta>0).sum()),down=int((delta<0).sum()),
                **interval(None if reps is None else reps[:,0]))


def _assess(rows,fold,pred):
    y = _target(rows)
    p = np.asarray([r["category"] for r in rows])
    cam = np.asarray([r["camera"] for r in rows])
    state = np.asarray([r["visibility"] for r in rows])
    n,h,v = (state==s for s in ("normal","invisible","visible"))
    assert np.array_equal(v,y>=0)
    # Post hoc ambiguity and size only, after saved predictions have been locked.
    area = np.asarray([r["mask_pixels"] for r in rows])
    tiny = v&(area<=1048)
    masses = np.asarray([r["quadrant_counts"] if ok else [0]*4 for r,ok in zip(rows,v)])
    assert np.array_equal(area,masses.sum(1))
    assert (masses[v].argmax(1)==y[v]).all() and (5*masses[v].max(1)>=3*area[v]).all()
    crossing = v&(masses.max(1)<area)
    small_margin = v&(masses.max(1)*5<4*area)
    ii,jj = np.triu_indices(len(y),1)
    same = (p[ii]==p[jj])&(cam[ii]==cam[jj])
    choose = same&v[ii]&v[jj]&(y[ii]!=y[jj])
    i,j = ii[choose],jj[choose]
    close = np.maximum(area[i],area[j])<=2*np.minimum(area[i],area[j])
    # Held-out normal and invisible ranking pairs have the same product, camera and support.
    a,b = np.nonzero((p[:,None]==p)&(cam[:,None]==cam)&v[:,None]&~v)
    for ia,ib in zip(np.r_[i,a],np.r_[j,b]):
        assert rows[ia]["support_view_ids"][0]==rows[ib]["support_view_ids"][0]
    result = dict(visible=int(v.sum()),normal=int(n.sum()),invisible=int(h.sum()),
                  tiny=int(tiny.sum()),crossing=int(crossing.sum()),ambiguous=int(small_margin.sum()),
                  counts=np.bincount(y[v],minlength=4).tolist(),pairs=len(i),
                  paired_groups=len(set(i)|set(j)),similar_pairs=int(close.sum()),
                  negative_pairs=len(a),normal_pairs=int(n[b].sum()),invisible_pairs=int(h[b].sum()))
    metrics,detail = {},{}
    for name,x in pred.items():
        s,alarm = x[:,:4],x[:,4]
        assert np.isfinite(x).all()
        answer = s.argmax(1)
        ok = answer==y
        ranked = _assignment(s,y,i,j)
        wins = _win(alarm[a],alarm[b])
        report = dict(loc=int(ok.sum()),tiny=int(ok[tiny].sum()),crossing=int(ok[crossing].sum()),
                      ambiguous=int(ok[small_margin].sum()),ties=int(((s==s.max(1,keepdims=True)).sum(1)[v]>1).sum()),
                      by_fold=[int(ok[fold==k].sum()) for k in range(4)],
                      recall=[float(ok[y==k].mean()) for k in range(4)],
                      product_loc=[int(ok[p==product].sum()) for product in sorted(set(p))],
                      pair=ranked.mean(),similar_pair=ranked[close].mean(),
                      matched_normal=wins[n[b]].mean(),matched_hidden=wins[h[b]].mean(),
                      normal_quads=np.bincount(answer[n],minlength=4).tolist(),
                      hidden_quads=np.bincount(answer[h],minlength=4).tolist(),
                      visible_quads=np.bincount(answer[v],minlength=4).tolist())
        for label,condition in (("normal",n),("hidden",h)):
            auc,tail = [],[]
            for k in range(4):
                pos = alarm[v&(fold==k)]
                neg = np.sort(alarm[condition&(fold==k)])
                wins_all = _win(pos[:,None],neg)
                auc.append(wins_all.mean())
                tail.append(wins_all[:,-int(np.ceil(len(neg)/10)):].mean())
            report[label+"_auc"] = np.mean(auc)
            report[label+"_fold"] = auc
            report[label+"_tail"] = np.mean(tail)
        # Negative controls. Do high-response normal views pick the same part as other normals?
        sel = same&n[ii]&n[jj]
        report["normal_repeat"] = (answer[ii[sel]]==answer[jj[sel]]).mean()
        report["negative_repeat_pairs"] = int(sel.sum())
        metrics[name] = report
        detail[name] = dict(loc=(ok[v],p[v]),tiny=(ok[tiny],p[tiny]),pair=(ranked,p[i]),
                            similar_pair=(ranked[close],p[i[close]]),
                            matched_normal=(wins[n[b]],p[a[n[b]]]),matched_hidden=(wins[h[b]],p[a[h[b]]]))
    for key,obs in detail.items():
        metrics[key]["vs"] = {}
        controls = ("peak","mass","shape","shape_z","shape_roll") if key=="shape_q" else ("peak",)
        for control in controls:
            if key==control:
                continue
            metrics[key]["vs"][control] = {f:_paired(z.astype(float)-detail[control][f][0].astype(float),products)
                                            for f,(z,products) in obs.items()}
    return dict(**result,methods=metrics)


def score(out):
    from .locks import digest
    from .routes_map_score import folds
    saved = json.loads((out/"locked.json").read_text())
    assert digest(out/"readouts.npz")==saved["readouts.npz"]
    rows = _panel(SHA)
    fold = folds(rows)
    report = {}
    with np.load(out/"readouts.npz") as pred:
        for panel,idx in (("route",slice(0,768)),("transfer",slice(768,None))):
            for k in BUDGETS:
                data = {m:pred[f"{k}_{m}"][idx] for m in (*RULES,*HEADS)}
                report[f"{panel}_{k}"] = _assess(rows[idx],fold[idx],data)
                print(panel,k,flush=True)
    with (out/"metrics.json").open("x") as stream:
        json.dump(report,stream,indent=2,allow_nan=False)
    print(digest(out/"metrics.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("stage",choices=("extract","train","score"))
    a = parser.parse_args()
    if (not __debug__ or os.environ.get("CUDA_VISIBLE_DEVICES")!="" or len(os.sched_getaffinity(0))>5
            or a.out.resolve().parent!=(Path(os.environ["LT_ROOT"])/"scores").resolve()
            or not a.out.name.startswith("spatial-readout-")):
        raise ValueError("expected isolated CPU audit")
    {"extract":extract,"train":train,"score":score}[a.stage](a.out)


if __name__=="__main__":
    main()
