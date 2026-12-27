"""RL01. Two atoms around a group's mean preserve a rank-one part of the local attention derivative."""
from collections import defaultdict
import torch

ARMS=("full","mean","pool","pair","slope","mass","reverse","narrow","wide")
DIRECTIONS=((1.,1.,-1.,-1.),(1.,-1.,1.,-1.),(1.,-1.,-1.,1.))
COEFS={"pair":(1.,1.),"slope":(1.,1.),"mass":(1.,0.),"reverse":(1.,-1.),
       "narrow":(.5,2.),"wide":(2.,.5)}


def centered(x):
    # x = groups by four sites by channels. The transform is scaled by 1/4.
    return torch.matmul(x.new_tensor(DIRECTIONS)*.25,x)


def normalized(x):
    return x/torch.linalg.vector_norm(x,dim=-2,keepdim=True).clamp_min(1e-20)


def derivative(k,v,iters=5):
    """Return vectors a,b such that a b^T approximates K^T V and a a^T is its key-axis variance.

    Rows of k and v are the three signed spatial contrasts, with their means excluded.
    Power iteration in the span of the three key directions takes place in 3 x 3 systems.
    """
    g=k@k.transpose(-1,-2)
    h=v@v.transpose(-1,-2)
    hg=h@g
    # Seed with the individual key axis capturing the largest response energy.
    def diag(y):
        return torch.diagonal(y,dim1=-1,dim2=-2)
    energy=diag(g@hg)/diag(g).clamp_min(1e-18)
    index=energy.argmax(-1)
    basis=torch.eye(3,device=k.device,dtype=k.dtype)
    x=basis[index].unsqueeze(-1)
    for _ in range(iters):
        y=hg@x
        x=torch.where(y.abs().amax(-2,keepdim=True)>1e-18,normalized(y),x)
    unit=normalized(k.transpose(-1,-2)@x)
    proj=k@unit
    a=unit*torch.linalg.vector_norm(proj,dim=-2,keepdim=True)
    b=v.transpose(-1,-2)@normalized(proj)
    return a.transpose(-1,-2),b.transpose(-1,-2),g,h


def costs(k,v):
    # The two possible within-pair residual directions form the sum and difference.
    a=torch.stack((k[:,1],k[:,0],k[:,0]),dim=1)
    b=torch.stack((k[:,2],k[:,2],k[:,1]),dim=1)
    c=torch.stack((v[:,1],v[:,0],v[:,0]),dim=1)
    d=torch.stack((v[:,2],v[:,2],v[:,1]),dim=1)
    norm=lambda x:x.square().sum(-1)
    return (norm(a+b)*norm(c+d)).sqrt()+(norm(a-b)*norm(c-d)).sqrt()


def select(x,i):
    return x.gather(1,i[:,None,None].expand(-1,1,x.shape[2]))


def quality(k,v,a,b,g,h):
    # Frobenius errors, without instantiating a dense channels by channels matrix.
    s=lambda x:x.sum((-2,-1))
    kk=s(g*g)
    kv=s(g*h)
    ak=k@a.transpose(-1,-2)
    bv=v@b.transpose(-1,-2)
    ka=s(a.square())
    return torch.stack((kv,(kv+ka*s(b.square())-2*s(ak*bv)).clamp_min(0),
        kk,(kk+ka.square()-2*s(ak.square())).clamp_min(0)),dim=1)


def summarize(keys,values):
    assert keys.shape==values.shape and keys.ndim==3 and keys.shape[1]==4
    assert keys.dtype==values.dtype==torch.float32
    k,v=centered(keys),centered(values)
    a,b,g,h=derivative(k,v)
    km,vm=keys.mean(1,keepdim=True),values.mean(1,keepdim=True)
    i=costs(k,v).argmin(-1)
    c,d=select(k,i),select(v,i)
    q1,q2=quality(k,v,a,b,g,h),quality(k,v,c,d,g,h)
    summary=torch.stack([q1.sum(0),q2.sum(0)])
    return (km,vm,a,b,c,d),summary


def blocks(t,m,side):
    b,h,n,d=t.shape
    assert b==1 and n==m+side**2 and side%2==0
    return t[:,:,m:].reshape(h,side//2,2,side//2,2,d).transpose(2,3).reshape(-1,4,d)


def prepare(full,m,side):
    # Chunk by layer to bound temporary workspace. Retain controls only for this diagnostic.
    data=[]
    results=defaultdict(list)
    for x,y in full:
        assert x.device==y.device and x.shape==y.shape and x.dtype==y.dtype==torch.float16
        part,checks=summarize(blocks(x,m,side).float(),blocks(y,m,side).float())
        data.append(part)
        results[x.device].append(checks)
    totals=sum(torch.stack(z).double().sum(0).cpu() for z in results.values())
    assert torch.isfinite(totals).all()
    return data,totals.tolist()


def rebuild(full,parts,pre,mode):
    assert mode in COEFS or mode=="pool"
    def layer(cache,features):
        km,vm,a,b,c,d=features
        if mode=="pair":
            a,b=c,d
        sk,sv=COEFS.get(mode,(0,0))
        def one(x,u,p,r):
            if mode=="pool":
                vec=u
            else:
                dev=r*p
                vec=torch.cat((u+dev,u-dev),dim=1)
            buf=vec.to(x.dtype).reshape(1,x.shape[1],-1,x.shape[-1])
            return torch.cat((x[:,:,:pre],buf),dim=2)
        return one(cache[0],km,a,sk),one(cache[1],vm,b,sv)
    return tuple(layer(cache,f) for cache,f in zip(full,parts,strict=True))


def replicate(state,pre,count):
    return tuple(tuple(torch.cat((v[:,:,:pre],v[:,:,pre:].repeat_interleave(count,dim=2)),dim=2)
                       for v in layer) for layer in state)
