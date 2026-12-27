"""Two layers share a candidate set. Their nearest keys need not coincide."""
import torch
from smalltower.bounds import MARGIN
from smalltower.peaks import PeakBank


class FieldBank:
    def __init__(self,banks,rule):
        self.a,self.b=banks
        assert self.a.n==self.b.n and self.a.step==self.b.step>0 and rule in ("map","image")
        self.step=self.a.step
        self.choose=self.a.choose
        self.image=rule=="image"

    def _by_image(self,x,bank):
        # key axes = coarse cell x 8 normals x 4 fine positions.
        return (x@bank.keys.T).view(x.shape[0],-1,8,4).amax((1,3))

    def _tile(self,x,bank):
        t=self.step
        order,reverse,keys=bank.tile[t]
        u=x.view(-1,4,384).index_select(0,order).view(-1,4*t*t,384)
        sim=torch.bmm(u,keys)
        score=sim.view(len(u),4*t*t,t*t,8,4).amax((2,4))
        return score.view(-1,4,8).index_select(0,reverse).view(-1,8)

    def bound(self,x,y):
        if self.image:
            return 1-.5*(self._tile(x,self.a)+self._tile(y,self.b)).amax(1)
        return .5*(self.a.bound(x,self.step)+self.b.bound(y,self.step))

    def exact(self,x,y):
        if self.image:
            return 1-.5*(self._by_image(x,self.a)+self._by_image(y,self.b)).amax(1)
        return .5*(self.a.whole(x)+self.b.whole(y))

    def whole(self,combined):
        return self.exact(*combined.chunk(2,dim=0))

    def complete(self,x,y,limits=(64,256)):
        u=self.bound(x,y)
        total=0
        rounds=0
        for k in limits:
            if k+1>=len(x):
                break
            bound,idx=u.topk(k+1)
            ix=idx[:k]
            d=self.exact(x.index_select(0,ix),y.index_select(0,ix))
            dense=torch.full_like(u,-1.)
            dense.index_copy_(0,ix,d)
            z,second,pair=self.choose(dense,"far32")
            total+=k
            rounds+=1
            if bool(second>bound[-1]+MARGIN):
                return z,pair,total,rounds
        z,_,pair=self.choose(self.exact(x,y),"far32")
        return z,pair,total+len(x),rounds+1

    def local(self,x,y,pair,tab):
        ids=tab[1].index_select(0,tab[0].index_select(0,pair).flatten())
        return self.exact(x.index_select(0,ids),y.index_select(0,ids)).view(2,9)
