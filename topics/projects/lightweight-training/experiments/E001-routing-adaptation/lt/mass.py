"""Attention diagnostics for a trained query/reference token ratio. Inference only."""
from __future__ import annotations
import math

import torch
import torch.nn.functional as F

# Values multiply unnormalized attention weights on vision keys.
SCALARS = {
    'zero':(1.,1.,'all'),
    'q4':(4.,1.,'all'),
    'q025':(.25,1.,'all'),
    'r4':(1.,4.,'all'),
    'r025':(1.,.25,'all'),
    'qr4':(4.,4.,'all'),
    'tail4':(4.,1.,'tail'),
    'inner4':(4.,1.,'inner'),
    'cluster4':(4.,1.,'all'),
}
FOCUS = {f"{name}{n}":(n,1.,'tail') for name in ('focus','roll','reverse') for n in (1,4)}
POLICIES = ('native','repeat4',*SCALARS,*FOCUS)


def focus_weights(d, idx, policy):
    """Fixed prior weight sum; the actual attention normalizer still depends on Q and K."""
    assert d.ndim==idx.ndim==1 and 0<len(idx)<=len(d) and policy in FOCUS
    assert idx.dtype==torch.long and torch.all(idx[1:]>idx[:-1])
    assert 0<=int(idx[0]) and int(idx[-1])<len(d) and torch.isfinite(d).all()
    med=d.median()
    scale=(d-med).abs().median().clamp_min(1e-4)*1.4826
    rel=((d[idx]-med)/scale).clamp(-4,12)
    mass=.5+.5*len(idx)*rel.softmax(0)
    if policy.startswith('roll'):
        mass=mass.roll(len(idx)//2,0)
    if policy.startswith('reverse'):
        ranks=d[idx].argsort(stable=True).argsort(stable=True)
        mass=mass.sort(descending=True,stable=True).values[ranks]
    return mass



def multiplicity(z, selected):
    """Similarity-weighted count of nearest unselected originals, normalized to mean 1."""
    assert z.ndim==2 and selected.ndim==1 and selected.dtype==torch.long
    n=len(z)
    k=len(selected)
    assert n>=k>0 and torch.all(selected[1:]>selected[:-1])
    keep=torch.zeros(n,dtype=torch.bool,device=z.device)
    keep[selected]=True
    vectors=F.normalize(z.float(),dim=1)
    sim=(vectors[~keep] @ vectors[selected].T).clamp(0.,1.)
    top,assignment=sim.max(1)
    score=1.+(F.one_hot(assignment,k)*top[:,None]).sum(0)
    return score/score.mean()


def intervention(routes, slots, policy):
    assert policy in POLICIES and len(slots)==2
    q=slots[-1]
    k=len(q['idx'])
    if policy=='native':
        return None
    if policy=='repeat4':
        q['meta']['multiplicity']=dict(policy='repeat4',base_k=k,actual_k=4*k)
        return None
    gain,ref,scope=(SCALARS if policy in SCALARS else FOCUS)[policy]
    mass=torch.full((k,),gain,device=q['z'].device,dtype=torch.float32)
    if policy in FOCUS:
        assert q['meta']['name']=='wide'
        d=mass.new_tensor(routes.wide)
        mass=mass*focus_weights(d,q['idx'],policy)
    if policy=='cluster4':
        assert q['meta']['name']=='wide'
        mass=mass*multiplicity(routes.z,q['idx'])
    assert torch.isfinite(mass).all() and torch.all(mass>0)
    assert abs(float(mass.mean())-gain)<1e-5
    q['meta']['multiplicity']=dict(policy=policy,query=mass.tolist(),reference=ref,scope=scope)
    return mass.log(),math.log(ref),scope


def repeat_packed(packed):
    """Repeat after the exact adapter projection. Each shadow retains the same position ids."""
    x,pos,opts,spans=packed
    assert len(spans)==2
    a,b=spans[-1]
    def repl(t,axis):
        pre,middle,post=t.split([a,b-a,t.shape[axis]-b],dim=axis)
        return torch.cat((pre,middle.repeat_interleave(4,dim=axis),post),dim=axis)
    return repl(x,0),repl(pos,1),opts,[spans[0],(a,a+4*(b-a))]


def repeat_layout(slots):
    q=slots[-1]
    assert q['meta']['multiplicity']['policy']=='repeat4'
    for k in ('idx','z','extra','adapted'):
        if k in q:
            q[k]=q[k].repeat_interleave(4,dim=0)
    q['sources']=[src for src in q['sources'] for _ in range(4)]
    if 'selected_wide' in q['meta']:
        q['meta']['selected_wide']=[s for s in q['meta']['selected_wide'] for _ in range(4)]
    q['meta']['k']=len(q['idx'])


def mask(batch,spec):
    """4D additive causal mask, padded queries ignored. Full valid prefix per example."""
    bias,ref_log,scope=spec
    assert scope in ('all','inner','tail')
    n=max(len(p[0]) for p in batch)
    x=batch[0][0]
    scores=x.new_zeros((len(batch),1,n,n))
    for i,(e,positions,opts,spans) in enumerate(batch):
        (rs,re),(qs,qe)=spans
        assert 0<=rs<re<=qs<qe<len(e)<=n and qe-qs==len(bias)
        assert positions.shape[-1]==len(e)
        start=qe if scope=='tail' else qs if scope=='inner' else 0
        end=qe if scope=='inner' else len(e)
        scores[i,0,start:end,rs:re]=ref_log
        scores[i,0,start:end,qs:qe]=bias.to(x.dtype)
    # No valid query can view a future key, including another element's right padding.
    forbidden=torch.ones((n,n),dtype=torch.bool,device=x.device).triu_(1)
    scores.masked_fill_(forbidden,torch.finfo(x.dtype).min)
    return scores
