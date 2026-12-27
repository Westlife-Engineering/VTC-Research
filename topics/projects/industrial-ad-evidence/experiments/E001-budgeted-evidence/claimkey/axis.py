"""PZ. Position-neutral four-row key increments. No labels or paired image subtraction."""
import torch
from latejoin.rebind import apply_shift


def center(t):
    assert t.shape[1]==4
    return t-t.mean(dim=1,keepdim=True)


def fit(x,y):
    assert x.ndim==3 and y.shape==x.shape[:2]
    X = center(x.float()).flatten(0,1)
    Y = center(y.float()).flatten()
    val,U = torch.linalg.eigh(X@X.T)
    axes = [X.T@U[:,-1], X.T@Y,torch.randn(X.shape[1],generator=torch.Generator().manual_seed(10282))]
    signals,stats = {},{}
    for name,vector in zip(("pc","cue","random"),axes,strict=True):
        u = vector/vector.norm()
        z = X@u
        if (z@Y)<0:
            u,z = -u,-z
        rms = z.square().mean().sqrt()
        assert rms>0
        signals[name] = u*rms
        stats[name]=dict(rms=float(rms),r=float(z@Y/(z.norm()*Y.norm())),energy=float(z.square().sum()/X.square().sum()))
    signals["logit_scale"]=Y.square().mean().sqrt()
    assert torch.isfinite(torch.stack(list(signals.values())[:3])).all()
    return signals,stats


def encode(delta,logit,axes):
    x=center(delta)
    out={key:(x@u)/u.square().sum() for key,u in axes.items() if key!="logit_scale"}
    out["logit"]=center(logit)/axes["logit_scale"]
    # Per-claim payload is one FP16 scalar. Store JSON floats with exactly those values.
    return {k:v.half().float() for k,v in out.items()}


def geometry(c,s,slots):
    assert c.shape==s.shape and len(slots)==len(c)==2
    index=torch.tensor([a["ends"] for a in slots],device=c.device)
    assert index.shape==(2,4) and (index<c.shape[1]-1).all()
    row=torch.arange(2,device=c.device)[:,None]
    return row,index,c[row,index].unsqueeze(2),s[row,index].unsqueeze(2)


def extract(a,b,geo):
    # Alternate sharded layers may live on different devices.
    row,index,c,s=geo
    out=[]
    for (x,_),(y,_) in zip(a,b,strict=True):
        assert x.shape==y.shape and x.shape[0]==2
        r,t=row.to(x.device),index.to(x.device)
        thin=x.transpose(1,2)[r,t].float()-y.transpose(1,2)[r,t].float()
        out.append(thin.to(c.device))
    delta=torch.stack(out,2)
    return apply_shift(delta,(c.unsqueeze(2),-s.unsqueeze(2))).flatten(2)


def inject(b,delta,geo):
    row,index,c,s=geo
    assert len(b)>0
    u=delta.to(c.device).reshape(2,4,len(b),b[0][0].shape[1],-1)
    shifted=apply_shift(u,(c.unsqueeze(2),s.unsqueeze(2)))
    out=[]
    for i,(k,v) in enumerate(b):
        r,t=row.to(k.device),index.to(k.device)
        z=k.transpose(1,2)[:,:-1].clone()
        z[r,t]=(z[r,t].float()+shifted[:,:,i].to(k.device)).to(k.dtype)
        out.append((z.transpose(1,2),v[:,:,:-1]))
    return tuple(out)


def opposite(t,views):
    v=[r["options"] for r in views]
    assert t.shape==(2,4) and set(v[0])==set(v[1]) and len(set(v[0]))==4
    return torch.stack([t[1-i,[v[1-i].index(a) for a in row]] for i,row in enumerate(v)])


def letter_scores(item):
    return torch.tensor(item["scores"],dtype=torch.float32)[:,:4]
