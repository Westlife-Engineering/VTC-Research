"""DINO15a. 512 true reference keys per query before the shared DINO5a verifier."""
import numpy as np
import torch
import torch.nn.functional as F
from smalltower.search import Bank

SEED=4140
KEYS=512
METHODS=("all","t4","scatter","farthest")
LIMITS=(64,256)


def scatter(n):
    # (reference, coarse-row, coarse-col) strata of the original 2n x 2n raster.
    assert n>=4
    rng=np.random.default_rng(SEED)
    edges=np.arange(9)*2*n//8
    row=np.broadcast_to(np.arange(8)[None,:,None],(8,8,8))
    col=row.transpose(0,2,1)
    y=rng.integers(edges[row],edges[row+1])
    x=rng.integers(edges[col],edges[col+1])
    cell=y//2*n+x//2
    ids=(cell*8+np.arange(8)[:,None,None])*4+y%2*2+x%2
    return ids.flatten()


def farthest(keys,k=KEYS):
    # Greedy covering in unit-vector cosine distance, ties by smallest key index.
    assert 0<k<=len(keys)
    seen=torch.zeros(len(keys),device=keys.device,dtype=torch.bool)
    best=keys.new_full((len(keys),),torch.inf)
    first=int(np.random.default_rng(SEED).integers(len(keys)))
    ids=torch.tensor([first],device=keys.device)
    out=[ids]
    for _ in range(k-1):
        key=keys.index_select(0,ids).flatten()
        seen.index_fill_(0,ids,True)
        best=torch.minimum(best,1-keys.mv(key))
        ids=best.masked_fill(seen,-torch.inf).argmax().view(1)
        out.append(ids)
    return torch.cat(out)


class Shared(Bank):
    def __init__(self,ref,kind):
        assert kind in METHODS
        super().__init__(ref,(4,) if kind=="t4" else ())
        self.kind=kind
        if kind in ("scatter","farthest"):
            ix=(torch.as_tensor(scatter(self.n),device=self.keys.device)
                if kind=="scatter" else farthest(self.keys))
            self.indices=ix
            self.centers=self.keys.index_select(0,ix)
            assert len(self.centers)==KEYS

    def bound(self,q,t):
        assert t==4
        if self.kind=="t4":
            return super().bound(q,t)
        return 1-(q@self.centers.T).amax(-1)

    def run(self,x,cheap=False):
        if self.kind=="all":
            assert not cheap
            return self.refine(x,0,())
        if cheap:
            q=F.normalize(x.float().view(-1,384),dim=-1)
            return self.bound(q,4).view(-1,4).amax(-1),0,0,0
        return self.refine(x,4,LIMITS)

    def storage(self):
        full=self.keys.untyped_storage().nbytes()
        extra=sum(self.bytes().values())
        if hasattr(self,"centers"):
            extra+=self.indices.untyped_storage().nbytes()+self.centers.untyped_storage().nbytes()
        return full,extra
