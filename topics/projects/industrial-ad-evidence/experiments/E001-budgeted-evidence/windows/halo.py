"""Batched exact-support reference lookup for a 4x4 merged-cell query window."""
from dataclasses import dataclass
import torch
from torch.nn.functional import normalize
from windows.local import lattice


@dataclass
class Halo:
    bank: torch.Tensor
    mask: torch.Tensor

    def lookup(self,x,ids=None):
        """x in window order, dense or using the specified subset, preserving original coordinates."""
        n=x.numel()//(64*1280)
        assert ids is None and n==36 or ids is not None and n==len(ids)
        ref=self.bank if ids is None else self.bank.index_select(0,ids)
        mask=self.mask if ids is None else self.mask.index_select(0,ids)
        q=normalize(x.float().view(n,64,1280),dim=2)
        similarities=torch.bmm(q,ref.transpose(1,2))
        z=similarities.view(n,16,4,36,32).amax(-1)
        z.masked_fill_(mask[:,:,None,:],-torch.inf)
        return (1-z.amax(-1)).amax(-1)


def pack(bank):
    """Input normalized bank [8,576,4,1280] in dense row-major coordinates."""
    assert bank.shape==(8,576,4,1280) and bank.dtype==torch.float32
    cells=lattice(bank.device)
    y,x=cells//24,cells%24
    d=torch.arange(36,device=bank.device)
    yy=y[:,:1]+d[None]//6-1
    xx=x[:,:1]+d[None]%6-1
    valid=(yy>=0)&(xx>=0)&(yy<24)&(xx<24)
    valid=valid[:,None] & ((yy[:,None]-y[:,:,None]).abs()<=1) & ((xx[:,None]-x[:,:,None]).abs()<=1)
    ids=(yy*24+xx).clamp(0,575)
    refs=bank.transpose(0,1)[ids].reshape(36,36*32,1280)
    return Halo(refs.contiguous(),~valid)


def ranked(z,n):
    order=z.topk(2,dim=-1).values.mean(-1).argsort(stable=True,descending=True)
    return order[:n].sort().values


def mixed(a,b,first,second,ids):
    ca,sa=first
    cb,sb=second
    base=(a.double()-ca)/sa
    return base.index_copy_(0,ids,(b.double()-cb)/sb)


def unpack(z,st):
    return z.flatten().index_select(0,st.inverse)
