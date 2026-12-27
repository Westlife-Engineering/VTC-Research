"""T4k. Strict binary decisions with independent guards and optional budget controls."""
from dataclasses import dataclass
from hashlib import sha256
import math
import torch
from accelerated.binary import SEED,key
from accelerated.fusion import Online
from decision.sequence import ARMS as SOURCE

DEPTHS=(8,12,14,16,18,20,23)
FOCUS=("tri12","clip12_100","quad","four_wide","tri","three_wide","jump")
CONTROL=("tri12","four_wide")


@dataclass(frozen=True)
class Policy:
    label: str
    levels: tuple
    guards: tuple=()
    kind: str="fixed"

    def combine(self,z):
        """Every prefix is read in order. Saturate its last estimate by earlier guards."""
        assert 1<=len(z)<=len(self.levels)
        if not self.guards:
            assert len(z)==len(self.levels)
            return sum(z)/len(z)
        if len(z)==len(self.levels):
            v=.5*(z[-2]+z[-1])
            n=len(self.guards)
        else:
            v=z[-1]
            n=len(z)-1
        for i in reversed(range(n)):
            r=self.guards[i][1]
            v=min(z[i]+r,max(z[i]-r,v))
        return v

    def depth(self,z,t):
        for j,(_,r) in enumerate(self.guards):
            if z[j]+r<=t or z[j]-r>t:
                return self.levels[j]
        return self.levels[-1]

    def score(self,z,t):
        if self.kind=="need":
            if len(z)<len(self.levels):
                return z[-1]-self.guards[len(z)-1][1]>t
            return .5*(z[-2]+z[-1])>t
        return self.combine(z)>t


def schedule():
    for levels in ((8,),(12,),(14,),(16,),(18,),(8,12),(12,14),(12,16),(16,18),(12,16,18)):
        yield Policy("b"+"_".join(map(str,levels)),levels)
    for k in ("full12_20","full16_23"):
        yield Policy(k,SOURCE[k][0])
    for k in FOCUS:
        pair,g=SOURCE[k]
        assert len(g)>0 and g[-1][0]==pair[0]
        levels=tuple(j for j,r in g)+(pair[1],)
        yield Policy(k+".all",levels,g,"all")
        yield Policy(k+".need",levels,g,"need")
        if k in CONTROL:
            yield Policy(k+".shuffle",levels,g,"shuffle")


ARMS={a.label:a for a in schedule()}


def shuffle(p,depths):
    pos=sorted(range(len(depths)),key=lambda j:sha256(f"T4k/{SEED}/{p}/{j}".encode()).digest())
    out=[None]*len(pos)
    for j,d in zip(pos,sorted(depths),strict=True):
        out[j]=d
    return out


def cuts(z):
    return {a.label:max(a.combine(v) for v in zip(*(z[key(d)] for d in a.levels),strict=True)) for a in ARMS.values()}


class Staged(Online):
    def score(self,image,arm,forced=None):
        t=self.runtime.cut[arm.label]
        raw=[]; z=[]
        prior=None; x=None
        serial=arm.kind in ("need","shuffle")
        for i,d in enumerate(arm.levels):
            k=key(d)
            output=self.submit(image,k,True,prior,x)
            prior=k
            x=output.hidden
            if serial:
                raw.append(float(output.top))
                v=self.z(k,raw[-1])
                z.append(v)
                if arm.kind=="shuffle":
                    if d==forced:
                        break
                elif i<len(arm.guards):
                    r=arm.guards[i][1]
                    if v+r<=t or v-r>t:
                        break
            else:
                raw.append(output.top)
        if not serial:
            raw=torch.stack(raw).tolist() if len(raw)>1 else [float(raw[0])]
            z=[self.z(key(d),v) for d,v in zip(arm.levels,raw,strict=True)]
        assert all(map(math.isfinite,z))
        return arm.score(z,t),arm.levels[len(z)-1],tuple(z),tuple(raw)
