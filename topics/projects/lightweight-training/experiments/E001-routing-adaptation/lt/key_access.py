"""K1. For a fixed 64-key image, separately restrict access within the image or from its suffix."""
from __future__ import annotations

import math

import torch

# A causal additive mask, never a speedup path. Finite terms are log multiplicities.
SCOPES = {"dense":"all", "inner":"inner", "tail":"tail", "both":"all",
          "compensate":"tail", "rest":"tail", "offset":"tail", "uniform":"tail"}
NAMES = tuple(SCOPES)


def validate(c):
    assert c['action']=='eval' and c['panels']==['dev1','dev2'] and c['slots']==[0]
    assert c['side']==448 and c['ref_k']==[16] and c['taps']==[16] and c['k']==64
    assert c['fields']==['vis','type','loc','binding'] and c['micro_eval']==4
    assert c['key_access'] in ('wide','div') and c['arch']=='m512' and c['init'] and c['require_cache']
    assert not any(c.get(k) for k in ('feature','control','pool','mass_base','spatial',
                   'route_k','resolution','pixel_mirror','prefix_distance','bridge','math_lm',
                   'tile_views','scan_order','distractors','exchange_labels','reference_factor'))
    assert set(c['routes']) <= {c['key_access']+'__'+k for k in SCOPES}


def restriction(idx,core,policy):
    """The retained keys are always a subset of 64, sorted by the native image grid."""
    assert idx.shape==(64,) and core.shape==(16,) and idx.dtype==core.dtype==torch.long
    assert policy in SCOPES and bool((idx[1:]>idx[:-1]).all()) and bool((core[1:]>core[:-1]).all())
    assert int(idx[0])>=0 and int(idx[-1])<256
    member=(idx[:,None]==core[None,:]).any(dim=1)
    assert int(member.sum())==16
    gain=1.
    keep=member
    if policy in ("dense","uniform"):
        keep=torch.ones_like(member)
    elif policy=="rest":
        keep=~member
    elif policy=="offset":
        keep=member.roll(32)
    if policy=="uniform":
        gain=.25
    if policy=="compensate":
        gain=4.
    bias=torch.full_like(idx,math.log(gain),dtype=torch.float32)
    bias.masked_fill_(~keep,-torch.inf)
    return (bias,0.,SCOPES[policy]),dict(policy=policy,scope=SCOPES[policy],core=core.tolist(),
       active=idx[keep].tolist(),gain=gain,overlap=int((keep & member).sum()),base=64)


def apply(routes,slots,name,policy):
    assert name in ('wide','div') and len(slots)==2 and len(slots[0]['idx'])==16
    q=slots[-1]
    assert q['meta']['name']==name and len(q["idx"])==64
    core=routes.route(name,16)
    spec,meta=restriction(q["idx"],core['idx'],policy)
    assert torch.equal(q['z'][torch.searchsorted(q['idx'],core['idx'])],core['z'])
    q["meta"]["key_access"]=meta
    return spec
