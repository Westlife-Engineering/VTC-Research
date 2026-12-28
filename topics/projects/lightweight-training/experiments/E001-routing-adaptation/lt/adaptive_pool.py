"""B2: freeze spatial groups and peak anchors. Change only the reduction of query content."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .routes import _means
from .routes_merge import _layout


LAYOUTS = ("merge_anchor", "reserve_mean")
BUDGETS = (16, 36, 64)
MODES = ("mean", "fixed", "learn", "post")


def _check(d, layout, k):
    if layout not in LAYOUTS or k not in BUDGETS:
        raise ValueError("expected merge_anchor or reserve_mean and 16, 36 or 64")
    if d.shape != (256,) or not np.isfinite(d).all():
        raise ValueError("nonfinite or incomplete wide map")


def ranges(d, layout, k):
    d = np.asarray(d, dtype=np.float64)
    _check(d, layout, k)
    groups = _layout(layout, d, k)[0]
    return [float(np.ptp(d[g])) for g in groups]


def calibration_sample(rows):
    """Exactly two distinct training workpieces per product, ignoring all answers and masks."""
    if len(rows) != 768 or len({r["group_id"] for r in rows}) != 768:
        raise ValueError("unexpected route panel")
    by_product = {}
    for row in rows:
        if row["role"] != "train" or row["support_role"] != "train":
            raise ValueError("calibration is training-only")
        by_product.setdefault(row["category"], []).append(row)
    if len(by_product) != 24 or any(len(group)!=32 for group in by_product.values()):
        raise ValueError("unexpected product counts")
    def key(row):
        return hashlib.sha256(("adaptive-pool-v1/42/"+row["group_id"]).encode()).digest()
    return [r for p in sorted(by_product) for r in sorted(by_product[p], key=key)[:2]]


def calibrate(out):
    from .routes import Routes
    from .routes_map_extract import load, panel, SHA
    from .locks import digest
    rows = calibration_sample(panel())
    arrays = {name:{k:[] for k in (16,64)} for name in LAYOUTS}
    with (out/"calibration.jsonl").open("x") as stream:
        for row in rows:
            q,qid,qsha = load(row["view_id"],row["image_sha256"])
            r,rid,rsha = load(row["support_view_ids"][0],row["support_sha256s"][0])
            d = Routes(q,[r]).wide
            for name,by_k in arrays.items():
                for k,a in by_k.items():
                    a.extend(ranges(d,name,k))
            print(json.dumps(dict(group=row["group_id"],query=qid,query_sha=qsha,ref=rid,ref_sha=rsha,wide=d),
                             allow_nan=False),file=stream)
    result = {}
    for name,by_k in arrays.items():
        result[name] = {k:dict(T=float(np.median(a)),groups=len(a),zeros=int(np.sum(np.asarray(a)==0)))
                        for k,a in by_k.items()}
    record = dict(train_sha=SHA, sample_sha=digest(out/"calibration.jsonl"), count=len(rows),
                  rule="median including singleton ranges", values=result)
    with (out/"temperature.json").open("x") as stream:
        json.dump(record,stream,indent=2,allow_nan=False)
        stream.write("\n")
    print(record)


def _pack(groups):
    """Padded, with a valid mask. The padding never enters the scorer normalization."""
    length = np.asarray(list(map(len, groups)), dtype=np.int64)
    columns = np.arange(length.max())
    valid = columns[None, :] < length[:, None]
    ids = np.zeros(valid.shape, dtype=np.int64)
    ids[valid] = np.concatenate(groups)
    return ids, valid, length


def _spatial(d, ids, valid, length, scale):
    """Use the already host-resident wide map. No cross-group feature or hidden global ranking."""
    score = d[ids]
    gap = score[:, :, None]-score[:, None, :]
    rank = (np.sign(gap)*valid[:, None, :]).sum(2) / np.maximum(1,length[:, None]-1)
    y,x = ids//16, ids%16
    near = (np.abs(y[:,:,None]-y[:,None,:]) <= 1) & (np.abs(x[:,:,None]-x[:,None,:]) <= 1)
    near &= valid[:,None,:] & (ids[:,:,None] != ids[:,None,:])
    contrast = (gap*near).sum(2) / np.maximum(1,near.sum(2))
    feats = np.stack((score/scale,rank,contrast/scale),axis=2)
    return np.where(valid[:,:,None],feats,0.).astype(np.float32)


def _tensor(a, z, dtype=None):
    return torch.as_tensor(a, device=z.device, dtype=dtype)


def _reduce_norm(x, match):
    src = x.norm(dim=1, keepdim=True)
    dst = match.norm(dim=1, keepdim=True)
    return x * (dst.clamp_min(1e-12)/src.clamp_min(1e-12))


class AdaptivePool(nn.Module):
    """Learnable 3,584-parameter pool or a matched post-compression channel gain.

    Call once per workpiece outside no_grad when training. Frozen upstream features are detached.
    Only the scalar scorer or the diagonal gain needs gradients.
    """
    def __init__(self, mode, temperature):
        super().__init__()
        if mode not in MODES or not math.isfinite(temperature) or temperature < 0:
            raise ValueError("invalid mode or temperature")
        self.mode = mode
        self.temperature = float(temperature)
        if mode == "learn":
            self.down = nn.Linear(5,512)
            self.up = nn.Linear(512,1,bias=False)
            nn.init.zeros_(self.up.weight)
        elif mode == "post":
            self.gain = nn.Parameter(torch.zeros(3584))

    def forward(self, routes, layout, k, control="aligned", audit=False):
        if routes.hw != (16,16) or len(routes.refs) != 1:
            raise ValueError("expected 448 square, one normal support")
        if control not in ("aligned","roll","norm","norm_only"):
            raise ValueError("invalid control")
        if self.mode in ("post","mean") and control != "aligned":
            raise ValueError("post and mean do not have a weight control")
        z = routes.z.detach()
        if z.shape != (256,3584) or z.dtype not in (torch.float32,torch.bfloat16):
            raise ValueError("expected FP32 or BF16 query merger [256,3584]")
        d = np.asarray(routes.wide, dtype=np.float64)
        _check(d, layout, k)
        groups, anchors, meta = _layout(layout, d, k)
        # peak_mix described the old mean/peak interpolation, not a general vector of weights.
        del meta["peak_mix"]
        meta.update(pool=self.mode, temperature=self.temperature, pool_control=control,
                    source_shape=list(z.shape), output_shape=[k,z.shape[1]])
        with torch.autocast(device_type=z.device.type, enabled=False):
            out, weights = self._fuse(z,d,groups,control)
        if audit:
            # Optional batched readback after the computation, never one host sync per cell.
            host = weights.detach().cpu().tolist()
            meta["source_weights"] = [w[:len(g)] for g,w in zip(groups,host,strict=True)]
        return dict(z=out,idx=_tensor(anchors,z,torch.long),sources=groups,meta=meta)

    def _fuse(self, z, d, groups, control):
        ids, valid, length = _pack(groups)
        mask = _tensor(valid,z)
        active = _tensor(length>1,z)[:,None]
        values = z[_tensor(ids,z)].float()
        if valid.all():
            mean = values.mean(1)
        else:
            # Match _means' by-area reductions exactly for ragged reserve and K=36.
            mean = _means(z.float(),groups)
        empty = torch.zeros(mask.shape,device=z.device,dtype=torch.float32).masked_fill(~mask,-torch.inf)
        uniform = empty.softmax(1)
        if self.mode == "mean":
            return mean.to(z.dtype),uniform
        if self.mode == "post":
            # The post arm receives only the already compressed vector and a singleton mask.
            compressed = mean.to(z.dtype).float()
            out = torch.where(active, compressed*(1.+self.gain),compressed)
            return out.to(z.dtype),uniform
        if self.mode == "fixed":
            if self.temperature == 0:
                return mean.to(z.dtype),uniform
            score = _tensor(d[ids]/self.temperature,z,torch.float32)
        else:
            scale = self.temperature if self.temperature>0 else 1.
            position = _tensor(_spatial(d,ids,valid,length,scale),z)
            norms = values.norm(dim=2)
            rms = ((norms.square()*mask).sum(1,keepdim=True)/mask.sum(1,keepdim=True)).sqrt()
            rms = rms.clamp_min(1e-6)
            distance = (values-mean[:,None]).norm(dim=2)/rms
            feats = torch.cat([position,distance[:,:,None],(norms/rms-1.)[:,:,None]],dim=2)
            feats = feats.masked_fill(~mask[:,:,None],0.)
            score = self.up(F.gelu(self.down(feats))).squeeze(2)
        if control == "roll":
            # Half-turn within each sorted group, preserving the exact multisets and padding.
            perm = (np.arange(ids.shape[1])[None,:] - length[:,None]//2) % length[:,None]
            score = score.gather(1,_tensor(perm,z))
        weight = score.masked_fill(~mask,-torch.inf).softmax(1)
        # At zero logits the residual is exactly zero. Its Jacobian is still the softmax Jacobian.
        out = mean + ((weight-uniform)[:,:,None]*values).sum(1)
        if control == "norm":
            out = _reduce_norm(out,mean)
        elif control == "norm_only":
            out = _reduce_norm(mean,out)
        return torch.where(active,out,mean).to(z.dtype),weight
