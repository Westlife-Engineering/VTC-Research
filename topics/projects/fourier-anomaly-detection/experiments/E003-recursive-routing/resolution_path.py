"""R122. One fresh tower output, independently sized query grid and typical reference bank."""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import torch

from bank.policy import LOW_FIXED, UP_BASE
from bank.router import NEIGHBORS, PATCH_DIM
from binary_gate import _online_fields
from e007.features import window_cells
from frontend import DIM, TAP, _patches, native, patch_scores
from route_arms import row_signature
from runio import sha_tensor


GRIDS = ((22,22),(24,24))
BUDGETS = (161,192)
FIELDS = ("merger",*(f"layer{t}" for t in TAP))
ACTIONS = {"L":LOW_FIXED,"H":UP_BASE,"A":"A192"}
Deferred = _online_fields()


def _request(p,raw,cut,specs):
    shape = tuple(p.shape)
    if (shape not in GRIDS or any(type(s) is not int for s in shape)
            or not isinstance(specs,dict) or not specs):
        raise ValueError("expected a supported square grid and nonempty specs")
    if (not isinstance(cut,(float,np.float64)) or not math.isfinite(cut)
            or not math.isfinite(8.*float(cut))):
        raise ValueError("expected a finite FP64 cut in unscaled two-peak units")
    for arm,pair in specs.items():
        if (not isinstance(arm,str) or not arm or not isinstance(pair,(tuple,list))
                or len(pair)!=2 or pair[0] not in (*ACTIONS,"auto")
                or not isinstance(pair[1],(int,np.integer)) or pair[1] not in BUDGETS):
            raise ValueError("invalid policy or budget")
    auto = any(policy=="auto" for policy,_ in specs.values())
    cells = math.prod(shape)
    q = p.query
    if (q.shape!=(cells,DIM) or q.dtype!=torch.bfloat16 or q.device.type not in ("cpu","cuda")
            or (q.is_cuda and (torch.backends.cuda.matmul.allow_tf32 or torch.is_autocast_enabled()))):
        raise ValueError("expected BF16 merger rows and FP32 search")
    if auto and (set(p.blocks)!=set(TAP) or p.inverse is None or p.inverse.shape!=(cells,)
                 or p.inverse.dtype!=torch.long or p.inverse.device!=q.device):
        raise ValueError("missing live tower taps or inverse permutation")
    required = FIELDS if auto else ("merger",)
    if not isinstance(raw,dict) or not set(required)<=raw.keys():
        raise ValueError("missing reference rows")
    # A query and its bank need not use the same resolution. No implicit
    # truncation, interpolation or inference of reference count from query cells.
    rows = len(raw["merger"])
    if rows<NEIGHBORS or all(rows%math.prod(g) for g in GRIDS):
        raise ValueError("expected whole reference grids")
    for key in required:
        t = raw[key]
        width = DIM if key=="merger" else PATCH_DIM
        if (t.shape!=(rows,width) or t.dtype!=torch.bfloat16 or t.device.type!="cpu"
                or not t.is_contiguous() or (q.is_cuda and not t.is_pinned())):
            raise ValueError("invalid host reference "+key)
    return shape,cells,required


def _classify(maps,cut,inspect):
    """Operand order of simple_medoid.classify. Use the unscaled two-peak sum."""
    if (maps.dtype!=np.float32 or maps.ndim!=2 or maps.shape[0]!=4 or maps.shape[1]<2
            or not np.isfinite(maps).all() or maps.min()<0 or maps.max()>2):
        raise ValueError("invalid FP32 maps")
    total = maps[0].astype(np.float64)
    for layer in maps[1:]:
        total += layer
    evidence = {}
    if inspect:
        peaks = np.argsort(-total,kind="stable")[:2]
        evidence = dict(peak_cells=peaks.tolist(),peak_values=total[peaks].tolist())
    total.partition(-2)
    pool = float(total[-1]+total[-2])
    return ("H" if pool>=cut else "L"),pool,evidence


def _maps(f,cells):
    values = [f.a]
    for layer,key in zip(TAP,FIELDS[1:],strict=True):
        # The tower is in window order. Only the query needs a four-patch
        # inverse permutation. Every raw reference already holds one row per cell.
        query = _patches(f.p.blocks[layer],cells,f.device,f.p.inverse)
        values.append(patch_scores(query,f.upload(key),cells)[0])
    return torch.stack(values).cpu().numpy()


def _witness(f,maps,a,gram,residual):
    if not np.isfinite(a).all() or a.min()<0 or a.max()>2:
        raise ValueError("merger field")
    audit = dict(merger_sha=row_signature(a),layer_sha={},nn_sha=None,residual_sha=None)
    if maps is not None:
        audit.update(maps_sha=row_signature(maps),
                     layer_sha={k:row_signature(v) for k,v in zip(FIELDS,maps,strict=True)})
    if gram is not None:
        if not np.isfinite(gram).all():
            raise ValueError("nonfinite Gram")
        audit["gram_sha"] = row_signature(gram)
    if residual is not None:
        ids = f.saved["nn"]
        if ids.shape!=(len(a),NEIGHBORS) or ids.dtype!=torch.long or not np.isfinite(residual).all():
            raise ValueError("residual witness")
        audit.update(nn_sha=sha_tensor(ids),residual_sha=row_signature(residual))
    return audit


@torch.inference_mode()
def route(p,raw,cut,specs,*,inspect=False):
    """Return arm -> (priority order, standalone trace), plus the physical shared ledger.

    No query cache, label, product, calibration score or action from a previous
    run enters a decision. CPU tensors are allowed for synthetic checks.
    """
    shape,cells,required = _request(p,raw,cut,specs)
    cut = float(cut)
    f = Deferred(p,SimpleNamespace(raw=raw))
    maps = gate = pool = None
    evidence = {}
    if required==FIELDS:
        if inspect:
            order = np.asarray(window_cells(*shape,4),np.int64)
            if not np.array_equal(p.inverse.cpu().numpy(),order.argsort()):
                raise ValueError("wrong tower-to-raster permutation")
        maps = _maps(f,cells)
        gate,pool,evidence = _classify(maps,cut,inspect)
        a = maps[0]
    else:
        # A-only selection can stay on device until the selected indices.
        merger = f.a
        a = merger.cpu().numpy() if inspect or any(v[0]!="A" for v in specs.values()) else None
    branches = {name:gate if policy=="auto" else policy for name,(policy,_) in specs.items()}
    low = "L" in branches.values()
    greedy = low or "H" in branches.values()
    if low:
        residual = f.residual
    else:
        f._sim_parts = None
        residual = None
    gram = f.gram if greedy else None
    assert (low==("nn" in f.saved)==(f._residual is not None)
            and f._local is None and f._sim_parts is None)
    assert f.loaded==set(required) and f.transferred==sum(raw[k].nbytes for k in required)
    merger_bytes = raw["merger"].nbytes
    results = {}
    for name,(policy,budget) in specs.items():
        k = int(budget)
        branch = branches[name]
        action = ACTIONS[branch]
        if branch=="A":
            order = torch.argsort(f.a,descending=True,stable=True)[:k].cpu().numpy()
            trace = dict(action=action,steps=0,tracks={},x=None)
        else:
            order,trace = native.select(action,shape,k,gram,a,
                                        residual if branch=="L" else None,trace=False)
            assert trace["action"]==action and trace["steps"]==k and trace["tracks"]=={action:k}
        assert order.dtype==np.int64 and order.shape==(k,)
        if inspect and (order.min()<0 or order.max()>=cells or len(np.unique(order))!=k):
            raise ValueError("invalid priority indices")
        trace.update(policy=policy,k=k,branch="single" if branch=="A" else branch,
                     dual=False,local_used=False,residual_used=branch=="L",
                     bank_bytes=f.transferred if policy=="auto" else merger_bytes)
        if policy=="auto":
            # Match the legacy R69 prediction fields, including the factor of 8.
            trace["signals"] = dict(pool=8.*pool,cut=8.*cut)
        results[name] = order,trace
    info = dict(gate=gate,pool=pool,cut=cut,bank_bytes=f.transferred,loaded=list(required),
                query_cells=cells,reference_rows=len(raw["merger"]),merger_bytes=merger_bytes,
                middle_bytes=f.transferred-merger_bytes,residual_used=low,
                maps_sha=None,merger_sha=None,gram_sha=None)
    if inspect:
        info.update(evidence)
        info.update(_witness(f,maps,a,gram,residual))
    return results,info
