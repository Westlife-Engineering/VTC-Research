"""DINO68e. Continue the exact contracted state of this request."""
import torch
import torch.nn.functional as F
from accelerated.static import Capture
from reexpand.core import apply
from reexpand.progressive import Outputs,CONFIGS
from reexpand.streamline import contract,restore


class Front(Outputs):
    def __init__(self,tower,index):
        super().__init__(tower,CONFIGS[index],(11,))

    def unpack(self,z,history,idx):
        restored=restore(z,history,self.cfg.ks[-1])
        flat=z.new_empty((1,3136,384))
        flat.index_copy_(1,idx,restored[:,1:])
        return self.tower.tap(torch.cat((restored[:,:1],flat),1),784)

    def encode(self,pixels):
        t=self.tower
        x=apply(t.network,t.network.embeddings(t.normalize(pixels)),0,3)
        third=t.tap(x,784)
        scores=torch.bmm(F.normalize(third.float(),dim=-1),self.early.transpose(1,2)).view(784,4,8,4)
        # Every reference is eligible at inference, unlike during bank setup.
        rank=(1-scores.amax((2,3))).amax(1).argsort(stable=True,descending=True)
        idx=self.layout.cells.index_select(0,rank).flatten()
        z=torch.cat((x[:,:1],x[:,1:].index_select(1,idx)),1)
        history=[]
        before=784
        start=3
        for k,n in self.cfg.runs:
            z,old=contract(z,before,k)
            history.append(old)
            z=apply(t.network,z,start,start+n)
            before=k
            start+=n
        assert start==11
        return self.unpack(z,history,idx),third,z,history,idx

    def resume(self):
        _,_,z,history,idx=self.capture.out
        return self.unpack(apply(self.tower.network,z,11,12),history,idx)

    def tail(self):
        return Capture(self.resume,torch.cuda.Stream())
