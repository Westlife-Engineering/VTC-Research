"""I1. One inspection image per simulated compression view and a frozen normal slot."""
from contextlib import contextmanager
import hashlib
import math
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

VERSION = "receiver-v1"
WARM = "4556302aed5a38f9cdbd1a5b3267716c6e4ef7b5e4e697242a3dbd722f3c6632"
RANKS = {"qv16":(16,16), "qv12v11":(12,11)}
SIZE = {"mlp":3674112,"qv16":5046272,"qv12v11":3670016}
OBJECTIVES = ("task","kl","joint")


def view(i, total, seed=42):
    """One independent draw per workpiece. Never use the label, loss, model, or data order RNG."""
    assert 0 <= i < total and total % 8 == 0
    s = hashlib.sha256(f"{VERSION}/{total}/{seed}/{i}".encode()).digest()
    draw = random.Random(s[:16])
    u = draw.random()
    route = ("grid","random","fps","full")[sum(u >= b for b in (.5,.7,.85))]
    floor = .5 - .4 * (i//8) / max(1,total//8 - 1)
    b = math.exp(draw.uniform(math.log(floor), 0.))
    k = 256 if route == "full" else max(1, int(256*b))
    return dict(i=i, route=route, k=k, floor=floor, ratio=b, draw_seed=s[16:].hex())


def select(z, item):
    k = item["k"]
    assert z.ndim == 2 and len(z)==256 and 1<=k<=256 and not z.requires_grad
    seed = random.Random(bytes.fromhex(item["draw_seed"]))
    mode = item["route"]
    if mode == "full":
        assert k == len(z)
        return list(range(k))
    if mode == "grid":
        n = math.ceil(math.sqrt(k))
        width = 16 // n
        ids = [16 * ((j//n)*width + seed.randrange(width)) + (j%n)*width +
               seed.randrange(width) for j in range(k)]
    elif mode == "random":
        ids = seed.sample(range(len(z)),k)
    elif mode == "fps":
        # Squared Euclidean distances between merger outputs, no unit normalization.
        x = z.float()
        sq = x.square().sum(1)
        matrix = (sq[:,None]+sq[None,:]-2*(x @ x.T)).clamp_min_(0.).cpu().numpy()
        assert np.isfinite(matrix).all()
        nearest = np.full(len(z), np.inf, dtype=matrix.dtype)
        best = seed.randrange(len(z))
        ids = []
        for _ in range(k):
            ids.append(best)
            np.minimum(nearest,matrix[best],out=nearest)
            nearest[best] = -np.inf
            best = int(nearest.argmax())
    else:
        raise ValueError(mode)
    assert len(set(ids)) == k and min(ids)>=0 and max(ids)<len(z)
    return sorted(ids)


def view_slot(z, item):
    ids = select(z,item)
    idx = torch.tensor(ids,device=z.device)
    return dict(idx=idx, z=z[idx], sources=[[j] for j in ids],
                meta=dict(name=item["route"], k=len(ids), hw=[16,16], simulator=VERSION))


class Branch(nn.Module):
    def __init__(self, channels, outputs, rank):
        super().__init__()
        self.down = nn.Linear(channels,rank,bias=False)
        self.up = nn.Linear(rank,outputs,bias=False)
        nn.init.zeros_(self.up.weight)
        self.drop = nn.Dropout(.05)

    def forward(self,x):
        return 2.*self.up(self.down(self.drop(x.float())))


class Receiver(nn.Module):
    """Inject Q,V increments only on this particular frozen language model."""
    def __init__(self, family, *, layers=28, width=3584, value_width=512):
        super().__init__()
        self.name = f"{VERSION}-{family}"
        self.family = family
        self.active = False
        self.installed = False
        self.calls = 0
        rq, rv = RANKS[family]
        self.branches = nn.ModuleList([nn.ModuleList([Branch(width,width,rq),Branch(width,value_width,rv)])
                                      for _ in range(layers)])

    def forward(self,z):
        assert self.installed and self.active
        return z

    def hook(self, branch):
        def increment(_mod, inp, out):
            if self.active:
                self.calls += 1
                return (out.float() + branch(inp[0])).to(dtype=out.dtype)
            return out
        return increment

    @contextmanager
    def bind(self,lm):
        if self.installed or self.active:
            raise RuntimeError("already bound")
        handles = []
        try:
            assert len(lm.layers)==len(self.branches)
            for layer, pair in zip(lm.layers,self.branches,strict=True):
                att = layer.self_attn
                for module, branch in zip((att.q_proj,att.v_proj),pair,strict=True):
                    assert isinstance(module,nn.Linear) and not module.training
                    assert not any(p.requires_grad for p in module.parameters())
                    assert (module.in_features, module.out_features) == (
                        branch.down.in_features, branch.up.out_features)
                    handles.append(module.register_forward_hook(self.hook(branch)))
            self.installed = True
            yield
        finally:
            for handle in handles:
                handle.remove()
            self.installed = self.active = False

    @contextmanager
    def enable(self):
        assert self.installed and not self.active
        self.active = True
        try:
            yield
        finally:
            self.active = False


def kl(student,teacher):
    """Forward KL, all vocabulary entries of each scored answer position."""
    if teacher.requires_grad or teacher.shape!=student.shape or student.ndim!=2:
        raise ValueError("teacher must be detached and aligned")
    return F.kl_div(F.log_softmax(student.float(),-1),F.log_softmax(teacher.float(),-1),
                    reduction="none",log_target=True).sum(-1)


def cosine_lr(step,total):
    assert 0<=step<=total
    warm = math.ceil(total*.03)
    if step < warm:
        return (step+1)/warm
    return .5*(1+math.cos(math.pi*(step-warm)/max(1,total-warm)))
