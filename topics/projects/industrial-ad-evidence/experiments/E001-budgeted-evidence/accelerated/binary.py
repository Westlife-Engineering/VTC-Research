"""One decision per RGB. Only the actually evaluated z values are kept for audit."""
from dataclasses import dataclass
from hashlib import sha256
import math

import torch
from accelerated.fusion import Online

DEPTHS=(12,16,18,20,23)
SEED=397


def key(d):
    return f"7B.392.b{d}"


@dataclass(frozen=True)
class Policy:
    label: str
    levels: tuple
    kind: str="fixed"
    r: float=0.

    def bounded(self,x,y):
        return min(x+self.r,max(x-self.r,.5*(x+y)))

    def value(self,z,first_cut):
        if self.kind=="fixed":
            return sum(z)/len(z)
        x,y=z
        if self.kind=="band":
            return .5*(x+y) if abs(x-first_cut)<=1. else x
        return self.bounded(x,y)

    def route(self,x,t,first_cut,forced):
        if self.kind=="band":
            return abs(x-first_cut)<=1.
        if self.kind=="shuffle":
            assert type(forced) is bool
            return forced
        assert self.kind=="need"
        return (x+self.r>t) and (x-self.r<=t)

    def decision(self,z,t):
        if self.kind in ("band","fixed"):
            return sum(z)/len(z)>t
        x=z[0]
        if self.kind=="need":
            return (x-self.r>t) if len(z)==1 else .5*(x+z[1])>t
        return x>t if len(z)==1 else self.bounded(*z)>t


def policies():
    for taps in ((12,),(16,),(18,),(12,16),(16,18),(12,16,18)):
        yield Policy("b"+"_".join(map(str,taps)),taps)
    for a,b in ((16,23),(12,20)):
        suffix=f"{a}_{b}"
        yield Policy("b"+suffix,(a,b))
        yield Policy("band"+suffix,(a,b),"band")
        for rad in (50,100):
            for kind in ("all","need","shuffle"):
                yield Policy(f"{suffix}.clip{rad}.{kind}",(a,b),kind,rad*.01)


ARMS={arm.label:arm for arm in policies()}


def random_mask(p,n,k,seed=SEED):
    assert 0<=k<=n
    picked=set(sorted(range(n),key=lambda j:sha256(f"T4i/{seed}/{p}/{j}".encode()).digest())[:k])
    return [i in picked for i in range(n)]


class OnlineBinary(Online):
    """One B1 decision. No worker or static graph holds a previous hidden state."""
    def score(self,image,arm,forced=None):
        keys=tuple(key(d) for d in arm.levels)
        t=self.runtime.cut[arm.label]
        if arm.kind in ("all","fixed"):
            x=None
            prior=None
            req=[]
            for k in keys:
                y=self.submit(image,k,True,prior,x)
                req.append(y.top)
                prior=k
                x=y.hidden
            raw=torch.stack(req).tolist() if len(req)>1 else [float(req[0])]
            z=tuple(self.z(k,v) for k,v in zip(keys,raw,strict=True))
        else:
            a,b=keys
            first=self.submit(image,a,True)
            x=self.z(a,float(first.top))
            z=(x,)
            if arm.route(x,t,self.runtime.cut[a],forced):
                late=self.submit(image,b,True,a,first.hidden)
                z+=(self.z(b,float(late.top)),)
        assert all(map(math.isfinite,z))
        return arm.decision(z,t),len(z)>1,z
