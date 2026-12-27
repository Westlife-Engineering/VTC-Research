"""D80. Move existing patch filters' sampling points without changing the output grid."""
import numpy as np
import torch
import torch.nn.functional as F

WINDOWS={"native":None,"padded":(14,14),"overlap":(18,18),"gap":(10,10),"blur":(0,0),
         "horizontal":(14,18),"vertical":(18,14)}
SETS={"core":("native","padded","overlap","blur"),"axis":("gap","horizontal","vertical")}


def transfer(width):
    """Map 18 normalized pixel samples to 14 filter inputs at a fixed center."""
    if width not in (0,10,14,18):
        raise ValueError("window width")
    u=np.arange(14,dtype=float)-6.5
    v=np.arange(18,dtype=float)-8.5
    if width==0:
        # Use the same marginal displacement as 18 -> 14, independent of within-patch position.
        steps=u*4/14
        d=u[:,None,None]+steps[None,:,None]-v[None,None,:]
    else:
        d=u[:,None,None]*(width/14)-v[None,None,:]
    a=np.maximum(0,1-np.abs(d)).mean(1)
    np.testing.assert_allclose(a.sum(1),1,atol=1.e-12)
    np.testing.assert_allclose(a,a[::-1,::-1],atol=1.e-12)
    np.testing.assert_allclose(a@v,u*(width/14 if width else 1),atol=1.e-12)
    return torch.from_numpy(a)


def filter_bank(w,layout):
    y,x=(transfer(n) for n in WINDOWS[layout])
    src=w.detach().cpu().double()
    assert src.shape[-2:]==(14,14)
    v=y.T@src@x
    torch.testing.assert_close(v.sum((-1,-2)),src.sum((-1,-2)),atol=1.e-11,rtol=1.e-11)
    if layout=="padded":
        torch.testing.assert_close(v,F.pad(src,(2,2,2,2)),atol=0,rtol=0)
    return v.to(w)


class Projection(torch.nn.Module):
    def __init__(self,base,layout):
        super().__init__()
        assert base.kernel_size==base.stride==(14,14) and base.padding==(0,0)
        self.register_buffer("weight",filter_bank(base.weight,layout))
        self.register_buffer("bias",base.bias.detach())

    def forward(self,x):
        return F.conv2d(x,self.weight,self.bias,stride=14,padding=2)
