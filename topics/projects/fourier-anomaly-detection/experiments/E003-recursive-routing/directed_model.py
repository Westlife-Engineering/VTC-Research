"""R105. Intact Qwen2.5-VL blocks, a single cut after layer 4, no training or normal bank."""
from __future__ import annotations

from dataclasses import dataclass
import torch

from frontend import masked_forward, score
from ivt.route import uniform
import directed_evidence as de


CUT=4
K=48
FULL=576
TEXT=37
LAYERS=28


@dataclass
class Prefix:
    state: torch.Tensor
    evidence: dict
    stats: dict


def fixed(k,device):
    assert k in (48,123,124)
    return torch.as_tensor(uniform(24,24,k),device=device,dtype=torch.long)


def lattice(device):
    """Two entries per row and column. Reflection through the image centre is exact."""
    return torch.tensor([24*y+(5*y+2)%12+dx for y in range(24) for dx in (0,12)],
                        device=device,dtype=torch.long)


def rank(evidence,rule):
    x = evidence["signed"] if rule!="mass" else evidence["mass"]
    if rule=="neg":
        x = -x
    elif rule=="abs":
        x = x.abs()
    else:
        assert rule in ("pos","mass")
    assert x.shape==(FULL,) and x.dtype==torch.float32
    return torch.argsort(x,descending=True,stable=True)[:K].sort().values


def inputs(p,state,ids,audit=False):
    # Keep all non-query rows. Physical compact positions are distinct from M-RoPE coordinates.
    assert ids.dtype==torch.long and ids.ndim==1 and len(ids)<=FULL
    assert state.shape[:2]==p.mask.shape==(1,613) and p.pos.shape==(3,1,613)
    assert p.qpos.shape==(FULL,) and p.ref_n==0
    live = torch.ones(613,dtype=torch.bool,device=state.device)
    live[p.qpos]=False
    live[p.qpos[ids]]=True
    ix = torch.where(live)[0]
    x = state.index_select(1,ix)
    pos = p.pos.index_select(2,ix)
    mask = p.mask.index_select(1,ix)
    assert len(ix)==TEXT+len(ids)
    if audit:
        assert (ids>=0).all() and (ids<FULL).all() and (ids.diff()>0).all()
        nonvisual = torch.arange(613,device=state.device)
        nonvisual = nonvisual[~torch.isin(nonvisual,p.qpos)]
        literal = torch.cat((nonvisual,p.qpos[ids])).sort().values
        assert torch.equal(literal,ix) and len(nonvisual)==37 and int(nonvisual[-1])==612
        assert torch.equal(pos,p.pos[:,:,literal]) and torch.equal(x,state[:,literal])
        assert torch.equal(p.pos[:,:,-1],pos[:,:,-1]) and (mask==1).all()
    return x,pos,mask


def segment(host,x,pos,mask,begin,end,audit=False):
    cache = host.q._new_dynamic_cache(host.lm.config)
    z = masked_forward(host.q,host.lm,x,pos,mask,cache,begin,end)
    if audit:
        assert z.shape==x.shape and z.dtype==x.dtype==torch.bfloat16 and torch.isfinite(z).all()
        assert len(cache.key_cache)==len(cache.value_cache)==end
        for i in range(begin):
            assert len(cache.key_cache[i])==len(cache.value_cache[i])==0
        for i in range(begin,end):
            assert cache.key_cache[i].shape==cache.value_cache[i].shape==(1,4,x.size(1),128)
    return z


def read(host,state,audit=False):
    logits = host.model.lm_head(host.lm.norm(state))
    first = logits[0,-1]
    if audit:
        assert logits.shape==(1,state.size(1),152064) and logits.dtype==torch.bfloat16
        assert torch.isfinite(first).all()
    ans = torch.log_softmax(first.float(),dim=-1)
    y,n = float(ans[9454]),float(ans[2753])
    return y-n,y,n,(first.clone() if audit else None)


def suffix(host,p,prefix,ids,audit=False):
    x,pos,mask = inputs(p,prefix.state,ids,audit)
    state = segment(host,x,pos,mask,CUT,LAYERS,audit)
    out,y,n,first = read(host,state,audit)
    return out,y,n,pos,x,first


def prefix(host,p,refs,audit=False):
    assert CUT==de.LAYER+1
    if refs is None:
        return Prefix(segment(host,p.hidden,p.pos,p.mask,0,CUT,audit),{}, {})
    with de.capture(host) as tap:
        z = segment(host,p.hidden,p.pos,p.mask,0,CUT,audit)
    terms,stats = de.estimate(host,refs,tap.x,p.pos,p.qpos,audit=audit,captured=tap)
    if audit:
        check,_ = de.estimate(host,refs,tap.x,p.pos,p.qpos)
        assert all(torch.equal(terms[k],check[k]) for k in check)
    return Prefix(z,terms,stats)


def check_full(host,p,q):
    """No pruning. Reproduce the complete vocabulary and the original physical positions."""
    ids = torch.arange(FULL,device=p.query.device)
    s,y,n,pos,active,first = suffix(host,p,q,ids,audit=True)
    baseline = host.answer(p,None,"all",limit=1,check=True)
    assert torch.equal(first,baseline[1]) and torch.equal(pos,baseline[2])
    assert torch.equal(active,q.state)
    expected = host.result(p,None,baseline,[9454,2753])
    assert (s,y,n)==(expected["s"],expected["yes"],expected["no"])
    return s,y,n


def action(p,early,mode):
    if mode in ("lattice","pre_lattice"):
        return lattice(p.query.device), mode=="pre_lattice"
    if mode.startswith("pre"):
        return fixed(int(mode[3:]),p.query.device),True
    if mode=="none":
        return p.qpos.new_empty(0),False
    if mode=="uniform":
        return fixed(K,p.query.device),False
    rewind = mode.startswith("rewind_")
    return rank(early.evidence,mode.removeprefix("rewind_")),rewind


def one(host,p,early,mode,audit=False):
    ids,original = action(p,early,mode)
    if original:
        s,y,n,pos = score(host,p,ids,audit=audit)
        if audit:
            x,other,mask = inputs(p,p.hidden,ids,True)
            assert torch.equal(pos,other)
            state = segment(host,x,pos,mask,0,LAYERS,audit=True)
            assert (s,y,n)==read(host,state,True)[:3]
        else:
            x = None
    else:
        s,y,n,pos,x,_ = suffix(host,p,early,ids,audit)
    return s,y,n,pos,ids,x


@torch.inference_mode()
def online(host,p,refs,mode):
    """Single-arm forward from a freshly prepared prompt. Timing starts outside RGB preparation."""
    if mode.startswith("pre"):
        ids = lattice(p.query.device) if mode=="pre_lattice" else fixed(int(mode[3:]),p.query.device)
        return score(host,p,ids)
    need = None if mode in ("uniform","none","lattice") else refs
    early = prefix(host,p,need)
    if mode.startswith("rewind_"):
        return score(host,p,rank(early.evidence,mode[7:]))
    return one(host,p,early,mode)[:4]
