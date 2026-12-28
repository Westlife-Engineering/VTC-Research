"""B6p. Fixed eight-channel probes at the existing ctx_peak positions and gates."""
from __future__ import annotations

import argparse
from functools import lru_cache
import json
import math
import os
from pathlib import Path

import numpy as np
import torch

from . import context_type as ctx
from .locks import ROOT,digest

SOURCE = ROOT/"scores/context-type-20261228T001119Z-gpu41-190a0718-7c50-4cda-bbf7-48b12b1e7af4"
SOURCE_SHA = "408dbe5b4fd1b0651276689f1135603f35f0093b71f5f37eb80a9d7f98223333"
FEATURE_SHA = "1d316d337d37362ee32e0690eb829ef445bfb98fa13545bf86c390215af48292"
INPUT_SHA = "bd958d02d073922f648e51b0eaffd40af88b5717f50083a2e01c36f041521f92"
PATH = ROOT/"scores/type-signal-20261228T003054Z-gpu41-92e384de-695d-423c-b556-598e7f2967a2/signals.npz"
RULES = ("ridge","balanced","within","pca","random","product","shuffle","global")
FEATURES = tuple("b6p_"+r for r in RULES)
CONTROLS = (None,"off","gate_roll","vector_roll","both_roll","uniform")
SEEDS = dict(random=20261228,product=20261229,shuffle=20261230)


def _source():
    if (digest(SOURCE/"heads.npz")!=SOURCE_SHA or digest(SOURCE/"route.npz")!=FEATURE_SHA
            or digest(SOURCE/"route-inputs.jsonl")!=INPUT_SHA):
        raise ValueError("changed route source")
    rows = ctx._panel(["route"])
    saved = [json.loads(s) for s in (SOURCE/"route-inputs.jsonl").read_text().splitlines()]
    assert [r["group_id"] for r in rows]==[s["group"] for s in saved]
    assert len(rows)==len({r["group_id"] for r in rows})==384
    assert len({r["category"] for r in rows})==24
    return rows,saved


@torch.no_grad()
def extract(out):
    """Replay the same child, feature normalization and gate through the deployment function."""
    from .routes_map_extract import load
    from .routes import Routes
    rows,saved = _source()
    support = lru_cache(maxsize=120)(load)
    with np.load(SOURCE/"route.npz") as data:
        expected = data["peak"]
    local = np.empty((384,64,1280),np.float32)
    gates = np.empty((384,64),np.float32)
    for i,(row,prior) in enumerate(zip(rows,saved,strict=True)):
        q,qid,qsha = load(row["view_id"],row["image_sha256"])
        ref,rid,rsha = support(row["support_view_ids"][0],row["support_sha256s"][0])
        assert (qid,qsha,rid,rsha)==tuple(prior[f] for f in ("query","qsha","ref","rsha"))
        pair = Routes(q,[ref])
        slot = pair.route("wide",64)
        assert slot["idx"].tolist()==prior["selected"]
        extra = ctx.content(pair,slot,"ctx_peak")
        gates[i] = extra[:,0].numpy()
        local[i] = (extra[:,1:]/math.sqrt(1280)).numpy()
        assert torch.equal(extra[:,0],((torch.tensor(pair.wide)[slot["idx"]]-max(pair.wide))*ctx.GAIN).exp())
        if (i+1)%96==0:
            print(i+1,flush=True)
    aggregate = _pool(local,gates)
    err = float(np.max(np.abs(expected-aggregate)))
    assert err<1e-5
    with (out/"tokens.npz").open("xb") as stream:
        np.savez(stream,local=local,gates=gates)
    print("replay",err,digest(out/"tokens.npz"))


def _pool(x,gate):
    return np.einsum("nk,nkd->nd",gate/gate.sum(1,keepdims=True),x)


TOKEN_SHA = "a5a9c890e25d19ac94ee440edc62a919c71e0691d958854238a0bb98995cebe9"


def _orthogonal(x):
    """Resolve basis signs by the channel with maximum absolute loading."""
    anchor = x[np.abs(x).argmax(0),np.arange(x.shape[1])]
    return x*np.where(anchor<0.,-1.,1.)


def bases(descriptor):
    x = np.asarray(descriptor,np.float64)
    _,s,vt = np.linalg.svd(x-x.mean(0),full_matrices=False)
    pca = _orthogonal(vt[:8].T)
    rng = np.random.default_rng(SEEDS["random"])
    random = _orthogonal(np.linalg.qr(rng.standard_normal((x.shape[1],8)),mode="reduced")[0])
    return pca,random,float(np.sum(s[:8]**2)/np.sum(s**2))


def permutation(products,mode):
    if mode not in ("product","shuffle"):
        raise ValueError("invalid label shuffle")
    rng = np.random.default_rng(SEEDS[mode])
    order = np.arange(len(products))
    if mode=="shuffle":
        return rng.permutation(order)
    for category in sorted(set(products)):
        ids = np.flatnonzero(products==category)
        order[ids] = rng.permutation(ids)
    return order


def _audit_permutation(y,products,order):
    assert np.array_equal(np.sort(order),np.arange(len(order)))
    moved = y[order]
    counts = np.zeros((8,8),int)
    np.add.at(counts,(y,moved),1)
    assert np.array_equal(counts.sum(0),counts.sum(1))
    changed = 0
    for p in sorted(set(products)):
        a = products==p
        changed += int(not np.array_equal(np.sort(y[a]),np.sort(moved[a])))
    return dict(labels_changed=int((y!=moved).sum()),fixed_items=int((order==np.arange(len(y))).sum()),
                products_histogram_changed=changed,same_product=int((products==products[order]).sum()),
                transition=counts.tolist(),donor=order.tolist())


def calibrate(values):
    """Remove a channel mean, then divide all eight channels by one common RMS."""
    x = np.asarray(values,np.float64).reshape(-1,8)
    mu = x.mean(0)
    rms = np.mean((x-mu)**2)**.5
    if not np.isfinite(rms) or rms<1e-12:
        raise ValueError("degenerate calibration distribution")
    return mu,float(rms)


def _build(out):
    rows,_ = _source()
    if digest(out/"tokens.npz")!=TOKEN_SHA:
        raise ValueError("token archive drift")
    with np.load(out/"tokens.npz") as f:
        local,gate = f["local"],f["gates"]
    with np.load(SOURCE/"route.npz") as f:
        x = f["peak"]
    y = np.asarray([ctx.TYPES.index(r["questions"]["type"]["semantic_answer"]) for r in rows])
    products = np.asarray([r["category"] for r in rows])
    groups = np.asarray([r["category"]+"/"+r["camera"] for r in rows])
    weights,checks = {},{}
    for name in ctx.HEADS:
        prior = ctx.load_head(SOURCE/"heads.npz",SOURCE_SHA,name).numpy()
        refit = ctx._fit_head(x,y,groups,name).astype(np.float32)
        assert np.array_equal(prior,refit)
        weights[name] = prior[:-1]
        checks[name] = dict(refit_exact=True,removed_intercept=prior[-1].tolist())
    pca,random,explained = bases(x)
    weights.update(pca=pca.astype(np.float32),random=random.astype(np.float32))
    checks["pca"] = dict(explained=explained)
    shuffles = {}
    for name in ("product","shuffle"):
        order = permutation(products,name)
        audit = _audit_permutation(y,products,order)
        assert audit["labels_changed"]>len(y)//2
        assert (audit["products_histogram_changed"]==0)==(name=="product")
        shuffled = ctx._fit_head(x,y[order],groups,"ridge").astype(np.float32)
        weights[name] = shuffled[:-1]
        shuffles[name] = audit
    weights["global"] = weights["balanced"]
    table,collection = {},{}
    for name in RULES:
        w = weights[name]
        projected = local@w
        if name=="global":
            projected = _pool(projected,gate)[:,None,:]
        mean,rms = calibrate(projected)
        centered = (projected-mean)/rms
        gated = centered*gate[:,:,None]
        per_image = np.mean(centered**2,axis=(1,2))**.5
        table[name] = dict(mean=mean.tolist(),rms=rms,
                           centered_max_abs_mean=float(abs(centered.mean((0,1))).max()),
                           calibrated_rms=float(np.mean(centered**2)**.5),
                           gated_rms=float(np.mean(gated**2)**.5),
                           channel_rms=np.mean(centered**2,axis=(0,1))**.5,
                           image_rms=np.percentile(per_image,[10,50,90]).tolist(),
                           rank=int(np.linalg.matrix_rank(w)))
        table[name]["channel_rms"] = table[name]["channel_rms"].tolist()
        # Store direction, mean and RMS separately so their interpretation survives export.
        collection[name] = np.vstack((w,mean,np.full(8,rms))).astype(np.float32)
    path = out/"signals.npz"
    with path.open("xb") as stream:
        np.savez(stream,source=SOURCE_SHA,panel=ctx.SHA["route"],tokens=TOKEN_SHA,
                 n=384,k=64,feature_sha=FEATURE_SHA,classes=ctx.TYPES,**collection)
    report = dict(calibration=table,source=SOURCE_SHA,inputs=INPUT_SHA,tokens=TOKEN_SHA,
                  archive=digest(path),classes=ctx.TYPES,counts=np.bincount(y).tolist(),checks=checks,
                  seeds=SEEDS,shuffles=shuffles)
    with (out/"calibration.json").open("x") as stream:
        json.dump(report,stream,allow_nan=False,indent=2)
    print(report["archive"],digest(out/"calibration.json"))
    for key,stats in table.items():
        print(key,stats["rms"],stats["gated_rms"],stats["image_rms"],stats["rank"])
    for name,stats in shuffles.items():
        print(name,{k:v for k,v in stats.items() if k not in ("transition","donor")})


SHA = "e0dc30a640f2163d519b872b3c420f5bb84e49d86845e0cb62b18b3ddda2e364"


def config(feature):
    """Describe training exposure without looking up any per-image identity or target."""
    if feature not in FEATURES:
        raise ValueError("unknown B6p feature")
    name = feature.removeprefix("b6p_")
    needs_type = name not in ("pca","random")
    return dict(rule=name,layout="global" if name=="global" else "local",
                labels="route" if needs_type else None,selection="route-visible",images=384,
                type_labels=384 if needs_type else 0,permutation=SEEDS.get(name) if name in ("product","shuffle") else None,
                type_ids=list(ctx.TYPES) if needs_type else None,seed=SEEDS.get(name),
                route_sha256=ctx.SHA["route"],head_sha256=SHA,token_sha256=TOKEN_SHA,
                parent_sha256=SOURCE_SHA if name in (*ctx.HEADS,"global") else None,
                calibration="channel-mean-shared-rms-v1",k=64)


@lru_cache(maxsize=2)
def _read(path,sha):
    if digest(Path(path))!=sha:
        raise ValueError("B6p archive hash")
    with np.load(path,allow_pickle=False) as f:
        if (str(f["source"])!=SOURCE_SHA or str(f["panel"])!=ctx.SHA["route"]
                or str(f["tokens"])!=TOKEN_SHA or str(f["feature_sha"])!=FEATURE_SHA
                or tuple(f["classes"])!=ctx.TYPES or int(f["n"])!=384 or int(f["k"])!=64):
            raise ValueError("B6p training provenance")
        bank = {name:torch.from_numpy(f[name]) for name in RULES}
    for x in bank.values():
        if (x.dtype!=torch.float32 or x.shape!=(1282,8) or not x.isfinite().all()
                or x[-1,0]<=0 or not (x[-1]==x[-1,0]).all()):
            raise ValueError("B6p dimensions or scales")
    if not torch.equal(bank["balanced"][:1280],bank["global"][:1280]):
        raise ValueError("global comparison changed the balanced directions")
    return bank


@lru_cache(maxsize=32)
def _matrix(name,device):
    return _read(PATH,SHA)[name].to(device=device)


@torch.no_grad()
def _signal(base,name,coeff,control=None):
    """Gate is applied by Comparison after its MLP. Do not include it in the eight channels."""
    if control not in CONTROLS or name not in RULES or base.shape!=(64,1281):
        raise ValueError("invalid B6p input or intervention")
    gate = base[:,:1]
    with torch.autocast(device_type=base.device.type,enabled=False):
        raw = (base[:,1:].float()/math.sqrt(1280))@coeff[:1280]
        if name=="global":
            # Aggregate before any control. A gate intervention must not also change vector content.
            raw = ((gate/gate.sum()).T@raw).expand_as(raw)
        vector = (raw-coeff[1280])/coeff[1281]
    if control=="off":
        gate = torch.zeros_like(gate)
    if control in ("gate_roll","both_roll"):
        gate = gate.roll(32,0)
    if control in ("vector_roll","both_roll"):
        vector = vector.roll(32,0)
    if control=="uniform":
        gate = gate.mean().expand_as(gate)
    return torch.cat((gate,vector),dim=1)


@torch.no_grad()
def content(pair,slot,feature,control=None):
    """B6p only. The caller prepends its unchanged eight-dimensional map."""
    if (feature not in FEATURES or slot["meta"]["name"]!="wide" or len(slot["idx"])!=64
            or pair.hw!=(16,16) or len(pair.refs)!=1 or control not in CONTROLS):
        raise ValueError("B6p requires one 448 support, K64 wide and a valid control")
    meta = config(feature)
    base = ctx.content(pair,slot,"ctx_peak")
    rule = meta["rule"]
    signal = _signal(base,rule,_matrix(rule,base.device),control)
    slot["meta"].update(type_signal=meta,type_control=control)
    return signal


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    cli.add_argument("stage",choices=("extract","fit"))
    args = cli.parse_args()
    if (not __debug__ or os.environ.get("CUDA_VISIBLE_DEVICES")!="" or len(os.sched_getaffinity(0))>4
            or args.out.resolve().parent!=(ROOT/"scores").resolve()
            or not args.out.name.startswith("type-signal-")):
        raise ValueError("expected isolated CPU-only score directory")
    (extract if args.stage=="extract" else _build)(args.out)


if __name__=="__main__":
    main()
