"""K3. Exchange query-wise shares between two complete causal LM trajectories.

The only interception is a thread-local TorchFunctionMode around this evaluation's
language call. Text after the inspection image uses the explicit split in every
arm. Prefix outputs stay on the exact same SDPA path, with a common dense mask.
"""
from __future__ import annotations

from functools import lru_cache
from hashlib import sha256
import inspect
import math
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.overrides import TorchFunctionMode

from .host import tensor_hash
from .key_access import restriction
from .score_io import check
from .worker import dump

SOURCE = "076a9b98955abe003ad90f9240372996bbc72d9f24e303346f23b77735106cd7"
ARMS = ("DD", "CC", "CD", "DC", "OD")
SMOKE = ("DD", "CC", "CD", "DC", "OD", "DD_replay", "CC_replay")
VERSION = "share-v1"


def validate(c):
    if c.get("share_version")=="share-order-v1":
        from .share_order import validate as validate_order
        return validate_order(c)
    name = c["key_share"]
    smoke = c.get("stop") == 8
    check(name in ("wide", "div") and c["action"] == "eval"
          and c["panels"] == (["dev1"] if smoke else ["dev1", "dev2"])
          and c["stop"] in (8, None) and c["start"] == 0 and c["stride"] == 1
          and c["side"] == 448 and c["slots"] == [0] and c["ref_k"] == [16]
          and c["taps"] == [16] and c["k"] == 64 and c["arch"] == "m512"
          and c["adapter"] in ("k3_wide","k3_full") and c["require_cache"] and c["init"]
          and c["fields"] == ["vis","type","loc","binding"] and c["micro_eval"] == 4
          and c["deterministic"] and c["share_version"] == VERSION
          and c["routes"] == [name+"__"+a for a in (SMOKE if smoke else ARMS)], "K3 scope")
    check(not any(c.get(k) for k in ("feature","control","pool","mass_base","spatial",
        "route_k","resolution","pixel_mirror","prefix_distance","bridge","math_lm",
        "tile_views","scan_order","distractors","exchange_labels","reference_factor","key_access",
        "selector","vision_position","coordinate_edit","map_factor","tile_factor","rank_transport",
        "swap","auxiliary","pair_mode","w2")), "K3 does not compose with another intervention")


def split_suffix(q, k, v, start, end, member, target=None, policy=None):
    """Compute post-image outputs for one layer in FP32. Shape B x H x L x D.

    The remaining group includes the causal suffix itself. Right padding is
    independently discarded by caller. No valid query can read any padded key.
    """
    check(q.shape == k.shape == v.shape and q.ndim == 4 and q.dtype == k.dtype == v.dtype,
          "expected repeated keys/values")
    n, width = q.shape[-2:]
    check(0 < start < end < n and member.shape == (end-start,) and member.dtype == torch.bool,
          "group geometry")
    x = q[:,:,end:].float()
    logits = (x @ k.float().transpose(-1,-2)) * (1.0/math.sqrt(width))
    image = logits[..., start:end].masked_fill(~member, -torch.inf)
    # Causal even when the actual SDPA mask uses the finite BF16 minimum.
    # Only use indices for masking (a future logit can be exactly zero).
    future = torch.ones((n-end,n-end), dtype=torch.bool, device=q.device).triu_(1)
    other = torch.cat((logits[..., :start], logits[..., end:].masked_fill(future, -torch.inf)), -1)
    odds = torch.logsumexp(image,-1) - torch.logsumexp(other,-1)
    native = odds.sigmoid()
    if policy is not None:
        check(target is None and policy in ("CL","C4"), "live mass requires one local forward")
        if policy=="CL":
            # Preserve the image share that this same query would assign to the 64 positions.
            used = (torch.logsumexp(logits[...,start:end],-1)-torch.logsumexp(other,-1)).sigmoid()
        else:
            used = (odds+math.log(4.)).sigmoid()
    elif target is None:
        used = native
    else:
        check(target.device == q.device and target.dtype == torch.float32 and target.shape == native.shape,
              "donor shape")
        used = target
    a = image.softmax(-1)*used.unsqueeze(-1)
    b = other.softmax(-1)*(1-used).unsqueeze(-1)
    weights = torch.cat((b[..., :start], a, b[..., start:]), -1)
    head = weights @ v.float()
    errors = torch.stack(((a.sum(-1)-used).abs().amax(), (weights.sum(-1)-1).abs().amax()))
    return head.to(q.dtype), native, used, errors


class ShareMode(TorchFunctionMode):
    """Local to one LM call. No class changes, hooks, global dispatch or cache."""

    def __init__(self, spans, lengths, member, *, donor=None, policy=None, heads=28, width=128):
        super().__init__()
        self.start, self.end = spans
        self.n = max(lengths)
        self.shape = (len(lengths),heads,self.n,width)
        self.member = member
        self.donor = donor
        self.policy = policy
        self.native, self.actual, self.errors = [], [], []
        self.valid = torch.arange(self.end, self.n, device=member.device)[None,:] < (
            torch.tensor(lengths,device=member.device)[:,None])
        check(all(self.end < length <= self.n for length in lengths), "invalid suffix length")

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is not F.scaled_dot_product_attention:
            return func(*args, **kwargs)
        check(len(args)==3 and set(kwargs)=={"attn_mask","dropout_p","is_causal"}
              and not kwargs["is_causal"] and kwargs["dropout_p"]==0
              and kwargs["attn_mask"].shape == (self.shape[0],1,self.n,self.n)
              and args[0].shape == self.shape and not torch.is_grad_enabled(), "unexpected LM SDPA")
        dense = func(*args, **kwargs)
        layer = len(self.actual)
        target = None if self.donor is None else self.donor[layer]
        head, native, used, errors = split_suffix(*args,self.start,self.end,self.member,target,self.policy)
        self.native.append(native)
        self.actual.append(used)
        self.errors.append(errors)
        out = dense.clone()
        tail = out[:,:,self.end:]
        tail.copy_(torch.where(self.valid[:,None,:,None], head, tail))
        return out

    def finish(self, layers=28):
        check(len(self.actual) == layers and (self.donor is None or len(self.donor) == layers),
              "layer count")
        errors = torch.stack(self.errors).amax(0)
        pt = torch.stack(self.actual)
        native = torch.stack(self.native)
        check(bool(torch.isfinite(pt).all() & torch.isfinite(native).all() & (errors < 2e-6).all()
                   & (pt >= 0).all() & (pt <= 1).all()), "invalid K3 probability")
        if self.donor is not None:
            check(torch.equal(pt, self.donor), "trajectory replay drift")
        return pt, native, errors.tolist()


def describe(p, lengths, end):
    # p is [layer, question, head, suffix]. Exclude trailing queries, as in Host.logits.
    valid = [p[:,i,:,:n-end] for i,n in enumerate(lengths)]
    measures = torch.stack([torch.stack([s.mean((1,2)), s[:,:,-1].mean(1),
                                         s.amin((1,2)), s.amax((1,2))],-1) for s in valid])
    # Include the four suffix lengths in the trace, and hash only valid positions.
    flat = torch.cat([s.reshape(-1) for s in valid])
    return dict(sha256=tensor_hash(flat), by_field_layer=measures.tolist())


class Row:
    """Own donor tensors for a single physical view, never shared between requests."""

    def __init__(self, c, host, routes, row):
        validate(c)
        attn = host.lm.layers[0].self_attn
        file = inspect.getfile(type(attn))
        check(modeling_hash(file)==SOURCE and len(host.lm.layers)==28
              and type(attn).__name__=="Qwen2_5_VLSdpaAttention", "modeling drift")
        self.c, self.host, self.name = c, host, c["key_share"]
        self.core = routes.route(self.name,16)
        self.buffer, self.logits, self.records = {}, {}, []
        self.view = row["view_id"]
        self.questions = [row["questions"][f]["question_id"] for f in c["fields"]]
        self.signature = None

    def run(self, name, slots, packed):
        check(len(self.records)<len(self.c["routes"]) and name==self.c["routes"][len(self.records)]
              and len(packed)==len(self.questions) and len(slots)==2, "K3 arm order")
        arm = name.split("__")[1]
        base, source = arm[:2]
        natural = arm in ("DD", "CC")
        core, query = self.core["idx"],slots[-1]
        idx = query["idx"]
        dense, _ = restriction(idx,core,"dense")
        check(torch.equal(query["z"][torch.searchsorted(idx,core)], self.core["z"]),
              "K3 subset embeddings")
        bias, data = restriction(idx,core,{"C":"tail","D":"dense","O":"offset"}[base])
        member = torch.isfinite(bias[0])
        query["meta"]["key_share"] = dict(arm=arm,core=core.tolist(),active=data["active"],
                                           source=source,scope="tail")
        spans = packed[0][3][-1]
        check(all(p[3]==packed[0][3] and p[0].dtype==torch.bfloat16 for p in packed)
              and spans[1]-spans[0]==64, "K3 positions")
        lengths = [len(p[0]) for p in packed]
        # Compare full prompt tensors, not just candidate IDs or image layouts.
        if self.signature is None:
            self.signature = [(p[0],p[1]) for p in packed]
        else:
            check(all(torch.equal(x,p[0]) and torch.equal(y,p[1])
                      for (x,y),p in zip(self.signature,packed,strict=True)), "K3 prompt drift")
        local = arm if arm in ("CL","C4") else None
        mode = ShareMode(spans, lengths, member, policy=local,
                         donor=None if natural or local else self.buffer[source])
        with mode:
            result = self.host.logits(packed,mass=dense)
        pt, native, errors = mode.finish()
        if natural:
            self.buffer[source]=pt
            self.logits[source]=result
        if arm.endswith("_replay"):
            check(torch.equal(result, self.logits[source]), "self-replay changed full-vocabulary logits")
            check(torch.equal(pt,native),"self-replay changed native trajectory")
        summary = describe(pt, lengths, spans[1])
        self.records.append(dict(arm=arm, lengths=lengths, end=spans[1], mass_error=errors[0],
            sum_error=errors[1], actual=summary, native=summary if natural else describe(native,lengths,spans[1]),
            logits=tensor_hash(result)))
        return result

    def save(self, out):
        check([r["arm"] for r in self.records] == [n.split("__")[1] for n in self.c["routes"]],
              "incomplete interventions")
        with (out/"shares.jsonl").open("a") as f:
            dump(f,dict(view_id=self.view,questions=self.questions,columns=["mean","last","min","max"],
                        records=self.records))


@lru_cache(maxsize=1)
def modeling_hash(file):
    return sha256(Path(file).read_bytes()).hexdigest()

