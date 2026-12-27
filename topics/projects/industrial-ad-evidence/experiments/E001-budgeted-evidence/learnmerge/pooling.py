"""NU01. Width-independent pooling, shared across rows, channels and images."""
import torch
from torch import nn

from attentionqa.mass import group_indices


class Fusion(nn.Module):
    """Compare each subrow with its peers, then pool all channels using shared statistics.

    Permuting the components within a tile and permuting the embedding axes are
    symmetries. A sign change applied to an axis everywhere commutes with the output.
    Zero initialization of both final heads is the exact fp32 arithmetic mean.
    """
    def __init__(self):
        super().__init__()
        def head(d):
            return nn.Sequential(nn.Linear(d,12),nn.SiLU(),nn.Linear(12,1))
        self.row = head(5)
        self.axis = head(5)
        for h in (self.row,self.axis):
            nn.init.zeros_(h[-1].weight)
            nn.init.zeros_(h[-1].bias)

    def fuse(self,x):
        assert x.ndim==4 and x.shape[-2]==4 and x.dtype==torch.float32
        # B, tiles, 4, width. Only same-tile statistics are used.
        m = x.mean(2,keepdim=True)
        d = x-m
        rms = lambda v: v.square().mean(-1,keepdim=True).clamp_min(1e-12).sqrt()
        scale = rms(x).square().mean(2,keepdim=True).sqrt()
        norm = rms(x)/scale
        agree = (x*m).mean(-1,keepdim=True)/(rms(x)*rms(m))
        spread = rms(d)/scale
        peak = ((x.abs()/scale).amax(-1,keepdim=True)+1).log()
        tail = x.abs().mean(-1,keepdim=True)/rms(x)
        a = self.row(torch.cat([norm,agree,spread,peak,tail],-1)).tanh()*2
        # A per-axis correction conditioned on local order statistics, never on learned axis IDs.
        dev = d.square().mean(2,keepdim=True).clamp_min(1e-12).sqrt()
        feat = torch.stack([(1+m.abs()/scale).log(),(1+dev/scale).log(),
                 (1+x.abs().amax(2,keepdim=True)/scale).log(),
                 m.abs()/x.abs().mean(2,keepdim=True).clamp_min(1e-6),
                 m.sign()*x.sign().mean(2,keepdim=True)],-1)
        gain = self.axis(feat).squeeze(-1).tanh().exp()
        y = m + ((a.softmax(2)-.25)*d).sum(2,keepdim=True)
        return (gain*y).squeeze(2)

    def forward(self,v):
        assert v.ndim in (2,3) and v.shape[-2]==196
        idx = group_indices(v.device)
        x = v.reshape(-1,196,v.shape[-1]).float()[:,idx]
        y = self.fuse(x).to(v.dtype)
        if v.ndim==2:
            y = y[0]
        return y,idx[:,0]


def from_state(state,device):
    op = Fusion()
    op.load_state_dict({k:torch.tensor(v,dtype=torch.float32) for k,v in state.items()},strict=True)
    return op.to(device).eval()
