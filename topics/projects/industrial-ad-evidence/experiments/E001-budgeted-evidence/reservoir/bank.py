"""Larger support banks. Resolve candidates under a local subset upper bound.

Keep each query's merged patch order. For any query patch the minimum distance
over a spatial tile in any subset of supports upper bounds its full-library
minimum. Only resolved values may enter the final score or coordinates.
"""
import torch
from smalltower.bounds import MARGIN
from smalltower.peaks import PeakBank
from smalltower.search import order


class Packed(PeakBank):
    def __init__(self,refs,side,tiles):
        assert len(refs) in (8,16,32,64)
        super().__init__(refs[:8],side,tile=0)
        self.count=len(refs)
        self.keys=refs.permute(1,0,2,3).reshape(-1,384).contiguous()
        self.tile={}
        for t in tiles:
            ix=order(self.n,t,refs.device)
            block=self.keys.view(self.n*self.n,self.count*4,384)
            grouped=block.index_select(0,ix) if t!=1 else block
            self.tile[t]=(ix,ix.argsort(),grouped.view(len(ix)//(t*t),-1,384).transpose(1,2))

    def bound(self,q,t):
        ix,inv,keys=self.tile[t]
        grouped=q.view(-1,4,384)
        if t!=1:
            grouped=grouped.index_select(0,ix)
        d=1-torch.bmm(grouped.view(len(ix)//(t*t),4*t*t,384),keys).amax(2)
        if t!=1:
            d=d.view(-1,4).index_select(0,inv)
        return d.reshape(-1)

    def solve(self,q,rule,initial,t,limits=(64,256)):
        prefix=0
        tries=0
        if initial is not None:
            upper=initial.bound(q,t) if t else initial.whole(q)
            for k in limits:
                if k+1>=len(q):
                    break
                u,ids=upper.topk(k+1)
                ix=ids[:k]
                d=torch.full_like(upper,-1.)
                d.index_copy_(0,ix,self.whole(q.index_select(0,ix)))
                value,second,pair=self.choose(d,rule)
                prefix+=k
                tries+=1
                if bool(second>u[-1]+MARGIN):
                    return value,pair,prefix,tries,False
        value,_,pair=self.choose(self.whole(q),rule)
        return value,pair,prefix+len(q),tries+1,True
