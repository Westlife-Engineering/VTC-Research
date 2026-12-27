"""R56. Four disjoint channel blocks and four signed Walsh projections."""
from __future__ import annotations
import hashlib
import numpy as np
import torch

N=2304
D=1280
Q=320
C=tuple(f"c{i}" for i in range(4))
W=tuple(f"w{i}" for i in range(4))
ALL=C+W
H=((1,1,1,1),(1,-1,1,-1),(1,1,-1,-1),(1,-1,-1,1))


def basis():
    rng=np.random.Generator(np.random.PCG64(42))
    columns=rng.permutation(D).astype("<i8").reshape(4,Q)
    signs=(rng.integers(0,2,size=(4,Q),dtype=np.int64)*2-1).astype(np.int8)
    assert np.array_equal(np.sort(columns.ravel()),np.arange(D))
    assert np.array_equal(np.asarray(H)@np.asarray(H).T,4*np.eye(4))
    return columns,signs


def fingerprint():
    c,s=basis()
    return hashlib.sha256(c.tobytes()+s.tobytes()+np.array(H,dtype="i1").tobytes()).hexdigest()


class Transform:
    def __init__(self,device):
        c,s=basis()
        self.columns=torch.as_tensor(c,device=device)
        self.signs=torch.as_tensor(s,device=device,dtype=torch.float32)

    def _validate(self,x):
        if x.ndim!=2 or x.shape[1]!=D or len(x)==0 or x.dtype!=torch.bfloat16 or x.device!=self.columns.device:
            raise ValueError("require a BF16 matrix with 1,280 columns on the same device")
        if x.is_cuda and torch.backends.cuda.matmul.allow_tf32:
            raise ValueError("TF32 not allowed")

    def one(self,x,arm):
        self._validate(x)
        if arm in C:return x.index_select(1,self.columns[C.index(arm)])
        if arm not in W:raise ValueError(arm)
        row=H[W.index(arm)]
        parts=[x.index_select(1,c).float()*(s*r) for c,s,r in zip(self.columns,self.signs,row,strict=True)]
        return (((parts[0]+parts[1])+(parts[2]+parts[3]))*.5).bfloat16()

    def project(self,x,audit=False):
        self._validate(x)
        chunks=x.index_select(1,self.columns.view(-1)).view(len(x),4,Q)
        u,v,w,z=(chunks.float()*self.signs).unbind(1)
        plus,minus=u+v,u-v
        other,neg=w+z,w-z
        mixed=torch.stack([plus+other,minus+neg,plus-other,minus-neg],dim=1)*.5
        joined=torch.cat([chunks,mixed.bfloat16()],dim=1)
        if audit:
            assert torch.isfinite(joined).all()
            # Floating addends are BF16. Check inversion and measure the extra BF16 cast separately.
            scale=chunks.abs().amax().double().clamp_min(1)
            recovered=torch.einsum("bjd,ji->bid",mixed.double(),torch.tensor(H,dtype=torch.float64,device=x.device))
            recovered*=.5*self.signs.double()
            assert (recovered-chunks.double()).abs().max()<=5.e-7*scale
            bf=joined[:,4:].float()
            diff=(mixed.double()-bf.double()).abs()
            assert torch.all(diff<=mixed.double().abs()/256+1.e-38)
            for k,a in enumerate(ALL):
                assert torch.equal(self.one(x,a),joined[:,k])
        return joined.transpose(0,1).contiguous(),mixed


def reference(raw,t,audit=False):
    if raw.shape[1:]!=(D,) or len(raw)%N or len(raw)//N not in (12,32):
        raise ValueError("full support images required")
    n=len(raw)//N
    packed=raw.new_empty((8,len(raw),Q))
    delta=0.
    count=0
    for i,part in enumerate(raw.split(N*2)):
        m,exact=t.project(part,audit)
        packed[:,N*2*i:N*2*(i+1)]=m
        if audit:
            diff=(m[4:].transpose(0,1).float()-exact).abs()
            delta=max(delta,float(diff.max()))
            count+=int(diff.count_nonzero())
    assert packed.shape==(8,n*N,Q)
    return packed,dict(rounded=count,max_round=delta)


def omit_image(values,omit):
    if omit is None:return values
    if type(omit) is not int or not 0<=omit<len(values)//N or len(values)%N:
        raise ValueError("invalid leave-one-image-out index")
    return torch.cat((values[:N*omit],values[N*(omit+1):]),0)
