"""DINO37d. True same-view allocation from a partial DINO tower.

No query lookup from a saved field, except the explicitly mismatched donor
control. Each product keeps the early support and the final support separate.
"""
import torch
import torch.nn.functional as F
from smalltower.stream import Program
from reexpand.core import Layout,apply


def decision(method,u,z,ref,excluded):
    if method=="within":
        return 1-(u*z[:,None]).sum(2).amin(1)
    if method=="context":
        v=F.avg_pool2d(z.T.view(1,384,28,28),3,stride=1,padding=1,count_include_pad=False)
        v=F.normalize(v.view(384,784).T,dim=1)
        return 1-(u*v[:,None]).sum(2).amin(1)
    if method=="same":
        # Match D37c's reduction order. A direct elementwise multiply/reduce
        # can exchange tied or nearly tied cells at the budget boundary.
        dot=(z@ref.reshape(-1,384).T).view(784,784,8)
        products=dot.diagonal(dim1=0,dim2=1).T
        return 1-products.masked_fill(excluded,-torch.inf).amax(1)
    if method=="aligned":
        products=torch.bmm(u,ref.transpose(1,2)).view(784,4,8,4)
        best=products.masked_fill(excluded[None,None,:,None],-torch.inf).amax((2,3))
        return 1-best.amin(1)
    assert method=="global"
    v=(u.view(-1,384)@ref.reshape(-1,384).T).view(3136,784,8,4)
    v.masked_fill_(excluded[None,None,:,None],-torch.inf)
    return 1-v.amax((1,2,3)).view(784,4).amin(1)


class Inside(Program):
    def __init__(self,tower,spec):
        self.spec=spec
        self.layout=Layout(spec,tower.device)
        self.map=torch.zeros(784,dtype=torch.float32,device=tower.device)
        self.excluded=torch.zeros(8,dtype=torch.bool,device=tower.device)
        cells={"aligned":32,"global":32,"same":8}.get(spec.selection,0)
        if spec.change=="donor":
            cells=0
        self.ref=torch.zeros(784,cells,384,device=tower.device)
        super().__init__(tower,784)

    def load(self,x):
        if self.ref.shape[1]==32:
            self.ref.copy_(x.permute(1,0,2,3).reshape(784,32,384))
        elif self.ref.shape[1]==8:
            self.ref.copy_(F.normalize(x.mean(2),dim=-1).transpose(0,1))

    def exclude(self,i=None):
        self.excluded.zero_()
        if i is not None:
            self.excluded[i]=True

    def encode(self,pixels):
        t=self.tower
        net=t.network
        s=self.spec
        x=net.embeddings(t.normalize(pixels))
        x=apply(net,x,0,s.begin)
        if s.change=="donor":
            priority=self.map
        else:
            u=F.normalize(t.tap(x,784).float(),dim=-1)
            z=F.normalize(u.mean(1),dim=-1) if s.selection in ("same","within","context") else None
            priority=decision(s.selection,u,z,self.ref,self.excluded)
        fine,outer,phase=self.layout.indices(priority)
        z,archived=self.layout.fold(x,fine,outer,phase)
        z=apply(net,z,s.begin,s.end)
        x=self.layout.unfold(z,archived,fine,outer)
        x=apply(net,x,s.end,12)
        return t.tap(x,784),fine
