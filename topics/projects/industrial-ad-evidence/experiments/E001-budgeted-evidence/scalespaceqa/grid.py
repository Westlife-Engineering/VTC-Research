"""MY01. Project square ImageToken grids to aligned 7-by-7 spatial regions."""
import torch

SIDES=(196,392,784)
PLANS={"full":(392,392),**{f"s{s}.p{p}":(s,p) for s in SIDES for p in SIDES}}


def blocks(side,device):
    assert side in SIDES
    d=side//196
    return torch.arange((7*d)**2,device=device).reshape(7,d,7,d).transpose(1,2).reshape(49,d*d)


def pool(v,side):
    ix=blocks(side,v.device)
    assert v.ndim==2 and len(v)==ix.numel()
    return v if side==196 else v[ix].float().mean(1).to(v.dtype)


def position(t,ix,side):
    # Verify the actual processor-generated M-RoPE coordinates for each grid.
    n=side//28
    pre=t["prefix"]
    assert t["n"]==n*n
    v=t["pos"][:,0]
    sel=v[:,pre:pre+n*n][:,ix]
    expected=torch.stack((torch.zeros_like(ix),ix//n,ix%n))+pre
    assert torch.equal(sel,expected)
    suffix=v[:,pre+n*n:]
    assert (suffix==torch.arange(suffix.shape[1],device=v.device)[None,:]+pre+n).all()
    return torch.cat((v[:,:pre],sel,suffix),dim=1)


WIDE={"s196.p196":(196,196),"full":(392,392),"s392.p392":(392,392),
      "full784":(784,784),"s784.p784":(784,784),"s784.p196":(784,196)}
