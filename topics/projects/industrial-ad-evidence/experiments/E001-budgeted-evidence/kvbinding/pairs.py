"""NW02. Pairing in stored post-rotary cache, independently per layer and KV head."""
import torch
from kvreduce.core import order

SEED=270917
MODES=("across","down","diagonal","random","key","value","product","mixed")
PAIRS=((0,1,2,3),(0,2,1,3),(0,3,1,2))


def decisions(k,v,rng,indices):
    """Input B,H,G,4,D. Return one index from {0,1,2} per B,H,G and method."""
    def spread(x):
        a=x[...,indices,:].float()
        return (a[...,::2,:]-a[...,1::2,:]).square().sum(-1)
    u,w=spread(k),spread(v)
    cost=(u*w).sqrt().sum(-1)
    ku=u.sum(-1)
    def normalize(x):
        return x/x.mean(-1,keepdim=True).clamp_min(1e-20)
    joint=normalize(cost)+normalize(ku)
    r=torch.randint(3,ku.shape[:-1],generator=rng).to(k.device)
    return torch.stack([torch.full_like(r,n) for n in range(3)]+[r,ku.argmin(-1),
                        w.sum(-1).argmin(-1),cost.argmin(-1),joint.argmin(-1)])


def setup(state,pre):
    rng=torch.Generator(device="cpu").manual_seed(SEED)
    constants={d:(order(d,False)+pre,torch.tensor(PAIRS,device=d)) for d in {t[0].device for t in state}}
    choices=[]
    for k,v in state:
        assert k.shape==v.shape and k.shape[2]==pre+196 and k.device==v.device
        groups,ind=constants[k.device]
        choices.append(decisions(k[:,:,groups],v[:,:,groups],rng,ind))
    return constants,choices


def halve(state,pre,plan,mode):
    constants,choices=plan
    def layer(pair,choice):
        groups,ix=constants[pair[0].device]
        selection=ix[choice[MODES.index(mode)]]
        def pooled(x):
            g=x[:,:,groups]
            q=g.gather(3,selection[...,None].expand_as(g)).float()
            avg=((q[...,::2,:]+q[...,1::2,:])*.5).to(x.dtype)
            return torch.cat((x[:,:,:pre,:],avg.flatten(2,3)),dim=2)
        return tuple(pooled(x) for x in pair)
    return tuple(layer(kv,c) for kv,c in zip(state,choices,strict=True))


def histogram(plan):
    # Operation counts are per layer, stored KV head and 2x2 block, not per attention query.
    flat=torch.cat([c.flatten(1).cpu() for c in plan[1]],dim=1)
    return {k:torch.bincount(r,minlength=3).tolist() for k,r in zip(MODES,flat,strict=True)}


def twice(state,pre):
    def duplicate(x):
        assert x.shape[2]==pre+98
        return torch.cat((x[:,:,:pre,:],x[:,:,pre:,:].repeat_interleave(2,dim=2)),dim=2)
    return tuple(tuple(duplicate(x) for x in kv) for kv in state)
