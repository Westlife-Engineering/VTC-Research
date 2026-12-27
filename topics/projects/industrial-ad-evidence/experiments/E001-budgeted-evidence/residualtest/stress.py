"""D42c. Complementary layouts chosen from each consecutive pair of early scores."""
import sys
import numpy as np
import torch
from common import OUT
from residualtest.swap import Swap
from residualtest.read import Branch,main

MODES = ("OO","RO","OR","RR","ZO","OZ","ZZ","SO","OS","SS")


class Alternate(Swap):
    def __init__(self,net,route):
        self.parity = int(sys.argv[2])
        assert route.k==392 and self.parity in (0,1)
        self.rank = torch.empty(784,device=net.device,dtype=torch.long)
        self.note = []
        super().__init__(net,route)
        grab = self.capture
        def track():
            output = grab()
            self.note.append(self.rank.cpu().numpy().astype(np.uint16))
            return output
        self.capture = track

    def pick(self,priority):
        self.rank.copy_(self.layout.rank(priority))
        selected = self.rank[self.parity::2]
        other = self.rank[1-self.parity::2].sort().values
        fine = self.layout.cells.index_select(0,selected).flatten().sort().values
        return fine,self.layout.cells.index_select(0,other),self.layout.phase.index_select(0,other)

    def alternatives(self,state,archive,fine,outer,phase):
        src,qa = Branch.alternatives(self,state,archive,fine,outer,phase)
        altered,qb = Swap.alternatives(self,state,archive,fine,outer,phase)
        return [*src[:3],altered[1]],[*qa[:3],*qb,qa[-1]]

    def flush(self,p,n):
        super().flush(p,n)
        assert len(self.note)==n+8
        np.save(OUT/(p+".rank.npy"),np.stack(self.note))
        self.note.clear()


if __name__=="__main__":
    main(Alternate,"ORZS",MODES)
