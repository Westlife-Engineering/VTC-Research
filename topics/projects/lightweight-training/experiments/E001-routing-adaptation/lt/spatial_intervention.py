"""Inference-time factorial manipulation of packed query M-RoPE and causal order."""
from __future__ import annotations

import hashlib

import torch


POLICIES = ("identity", "rope_h", "order_h", "both_h", "rope_v", "order_v", "both_v")


def _digest(t):
    # Same byte convention as host.tensor_hash, including for BF16.
    buf = t.detach().contiguous().cpu().view(torch.uint8).numpy()
    return hashlib.sha256(buf).hexdigest()


def _plan(idx, policy):
    if policy not in POLICIES:
        raise ValueError(f"unknown spatial policy {policy!r}")
    mode, axis = ("identity", "none") if policy == "identity" else policy.split("_")
    # H is horizontal displacement (left/right), V vertical (up/down).
    if axis == "h":
        mirror = [16*(i//16)+15-i%16 for i in idx]
    elif axis == "v":
        mirror = [16*(15-i//16)+i%16 for i in idx]
    else:
        mirror = idx
    permutation = list(range(len(idx)))
    if mode in ("order","both"):
        permutation.sort(key=mirror.__getitem__)
    source = [idx[i] for i in permutation]
    target = [mirror[i] for i in permutation] if mode in ("rope","both") else source.copy()
    return axis, permutation, source, target


def transform(packed, slots, policy, *, return_meta=False):
    """Transform the query *after* all projections. Leave source slots and packed inputs intact.

    A permutation maps each new sequence index to an old index in the selected query.
    A rope_idx is a spatial index in the dense 16x16 chart, never a compressed rank.
    """
    x, pos, opts, spans = packed
    if (len(slots)!=2 or len(spans)!=2 or x.ndim!=2 or pos.shape!=(3,len(x))
            or pos.dtype!=torch.long or x.device!=pos.device):
        raise ValueError("expected one reference and one query in a Host.pack result")
    (r0,r1),(start,end) = spans
    k = end-start
    if not (0<=r0<r1<=start<end<len(x) and r1-r0==len(slots[0]["idx"])==16 and k in (16,64)):
        raise ValueError("invalid spans or budgets")
    q = slots[1]
    if (q["meta"]["name"]!="wide" or tuple(q["meta"]["hw"])!=(16,16)
            or q["idx"].shape!=(k,) or q["idx"].dtype!=torch.long or q["z"].shape!=x[start:end].shape):
        raise ValueError("expected a 448-square wide selection")
    idx = q["idx"].tolist()
    if (idx!=sorted(set(idx)) or idx[0]<0 or idx[-1]>=256 or q["sources"]!=[[i] for i in idx]):
        raise ValueError("expected ordered unique original anchors with singleton sources")
    axis, perm, source, target = _plan(idx, policy)
    native = pos.detach().cpu()
    origin = int(native[0,start])
    expected = torch.tensor([[0]*k,[i//16 for i in idx],[i%16 for i in idx]]) + origin
    if not torch.equal(native[:,start:end], expected):
        raise ValueError("query position ids do not match the original dense M-RoPE chart")

    # No feature is recomputed. In particular any map information travels with its content.
    take = torch.tensor(perm, device=x.device, dtype=torch.long)
    new_x = torch.cat((x[:start], x[start:end].index_select(0,take), x[end:]), dim=0)
    new_pos = pos.clone()
    coords = pos[:,start:end].index_select(1,take)
    if policy.startswith(("rope_", "both_")):
        spatial_axis = 2 if axis=="h" else 1
        coords[spatial_axis] = 2*origin+15-coords[spatial_axis]
    new_pos[:,start:end] = coords
    result = new_x, new_pos, opts, spans
    if not return_meta:
        return result

    # Check the *actual* transformed tensors, including the inverse permutation.
    after = new_x[start:end].detach().cpu()
    inverse = torch.tensor(perm).argsort()
    before_hash = _digest(x[start:end])
    restored_hash = _digest(after.index_select(0,inverse))
    observed = new_pos.detach().cpu()
    planned = torch.tensor([[0]*k,[i//16 for i in target],[i%16 for i in target]]) + origin
    if restored_hash!=before_hash or not torch.equal(planned,observed[:,start:end]):
        raise RuntimeError("spatial content or coordinate audit failed")
    meta = dict(policy=policy,axis=axis,permutation=perm,source_idx=source,rope_idx=target,
                origin=origin,query_span=[start,end],before_sha256=before_hash,
                after_sha256=_digest(after),restored_sha256=restored_hash,
                reference_sha256=_digest(new_x[r0:r1]),positions_before_sha256=_digest(native),
                positions_after_sha256=_digest(observed))
    return result, meta
