"""DINO29f2. Compute an upper bound with an arbitrary valid nomination.

The low-precision maximum is never a certificate. Its key index supplies a
legal full-precision match, hence an upper bound even if the index is wrong.
Only the final pair's exact neighborhoods may provide reported distances.
"""
import torch
from smalltower.bounds import MARGIN
from subpatch.online import grid,local


def upper_by_index(q,keys,index):
    guess=keys.index_select(0,index)
    return 1-(q*guess).sum(1)


class Witness:
    def __init__(self,bank):
        self.bank=bank
        self.low=bank.keys.half()
        self.lookup=grid(bank.side)
        self.rule="far32" if bank.side>=588 else "g2"
        self.lookup_index=self.lookup[1]

    def refine(self,q,t,k):
        bank=self.bank
        local_upper=bank.bound(q,t)
        idx=local_upper.topk(k).indices
        source=q.index_select(0,idx)
        # FP16 is used only for the pointer. Any column is legal.
        nominated=(source.half()@self.low.T).max(1).indices
        u=upper_by_index(source,bank.keys,nominated)
        best=torch.minimum(u,local_upper.index_select(0,idx))
        bound=local_upper.index_copy(0,idx,best)
        subset=torch.full_like(bound,-1.)
        subset.index_copy_(0,idx,best)
        _,_,pair=bank.choose(subset,self.rule)
        return pair,bound

    def certify(self,q,pair,bound):
        near,where=local(self.bank,q,pair,self.lookup)
        ix=self.lookup_index.index_select(0,where)
        # Upper bounds remain pessimistic until measured. Re-ranking after
        # replacing 18 sites is sufficient even when the peak pair overlaps.
        mixed=bound+MARGIN
        mixed.scatter_reduce_(0,ix,near.flatten(),reduce="amin",include_self=False)
        score,_,check=self.bank.choose(mixed,self.rule)
        return score,(check==pair).all(),near

    def search(self,q,t,k):
        pair,bound=self.refine(q,t,k)
        score,ok,near=self.certify(q,pair,bound)
        if bool(ok):
            return score,pair,near,0,0
        # A failed certificate merely spends more work.
        z,ix,work,rounds,full=self.bank.solve(q,self.rule,self.bank,t)
        near=local(self.bank,q,ix,self.lookup)[0]
        return z,ix,near,work+18,rounds
