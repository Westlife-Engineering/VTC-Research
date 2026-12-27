"""DINO12. Certify both peak identities on the original patch raster.

A candidate not evaluated against the whole bank is never selectable. To
accept a result, both selected patch distances must exceed the largest
remaining upper bound by a margin. This suffices for every fixed forbidden
neighborhood around the first peak, including ties among resolved patches.
"""
from dataclasses import dataclass
import torch
import torch.nn.functional as F
from smalltower.bounds import MARGIN
from smalltower.search import Bank
from smalltower.service import TILES


def raster(d,n):
    # n is the number of original patches in a row.
    return d.reshape(n//2,n//2,2,2).transpose(1,2).reshape(n*n)


class PeakBank(Bank):
    def __init__(self,refs,side,tile=None):
        self.side=side
        self.step=TILES[side] if tile is None else tile
        super().__init__(refs,(self.step,) if self.step else ())
        n=self.n*2
        assert side==14*n
        idx=torch.arange(n*n,device=refs.device)
        self.y=idx//n
        self.x=idx%n
        self.cell=(self.y//2)*self.n+self.x//2
        self.index=idx
        self.reverse=raster(idx,n).argsort()

    def choose(self,d,readout):
        if readout=="g2":
            # Stable within-cell and cell order, exactly as in DINO9.
            first,i=d.max(0)
            second,j=d.masked_fill((self.index//4)==(i//4),-2.).max(0)
            pair=self.reverse.index_select(0,torch.stack([i,j]))
        else:
            assert readout=="far32"
            n=2*self.n
            x=raster(d,n)
            first,i=x.max(0)
            blocked=((self.x-i%n).square()+(self.y-i//n).square())*1024**2 <= (32*n)**2
            second,j=x.masked_fill(blocked,-2.).max(0)
            pair=torch.stack([i,j])
        score=.5*(first.double()+second.double())
        return score,second,pair

    def complete(self,x,readout,limits=(64,256)):
        q=F.normalize(x.float().view(-1,384),dim=-1)
        t=self.step
        work=0
        rounds=0
        if t:
            u=self.bound(q,t)
            for k in limits:
                if k+1>=len(q):
                    break
                upper,idx=u.topk(k+1)
                ids=idx[:k]
                dx=self.whole(q.index_select(0,ids))
                # Recompute a complete prefix. No assumption that tied
                # topk orders coincide between prefix lengths.
                trial=torch.full_like(u,-1.)
                trial.index_copy_(0,ids,dx)
                z,second,pair=self.choose(trial,readout)
                work+=k
                rounds+=1
                if bool(second>upper[-1]+MARGIN):
                    return z,pair,work,rounds
        z,_,pair=self.choose(self.whole(q),readout)
        return z,pair,work+len(q),rounds+1
