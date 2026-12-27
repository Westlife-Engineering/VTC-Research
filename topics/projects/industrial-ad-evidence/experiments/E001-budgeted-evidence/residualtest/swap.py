"""D42b. Reassign complete within-cell residual packages inside one image."""
import hashlib
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
import torch
from common import OUT
from residualtest.read import Branch,main,pack

TYPES = "OSCD"
MODES = ("OO","SO","OS","SS","CO","OC","CC","DO","OD","DD")


def assign(stats,outer):
    signal = np.log(np.maximum(stats.astype(float),1.e-12))
    signal = (signal-signal.mean(0))/np.maximum(signal.std(0),1.e-10)
    seed = int.from_bytes(hashlib.sha256(outer.tobytes()).digest()[:8],"little")
    rng = np.random.default_rng([4202,seed])
    first = outer[:,0]
    phase = 2*((first//112)%2)+(first%56//2)%2
    identity = np.arange(len(first))
    match = identity.copy()
    shuffle = identity.copy()
    single = 0
    for p in range(4):
        i = np.flatnonzero(phase==p)
        if len(i)<2:
            single += len(i)
            continue
        cost = cdist(signal[i],signal[i])
        np.fill_diagonal(cost,np.inf)
        u,w = linear_sum_assignment(cost)
        match[i[u]] = i[w]
        rotate = rng.permutation(i)
        shuffle[rotate] = np.roll(rotate,1)
    for arr in (match,shuffle):
        assert np.array_equal(np.sort(arr),identity)
        assert np.array_equal(phase,phase[arr])
        assert int((arr==identity).sum())==single
    return np.stack([match,shuffle])


class Swap(Branch):
    def __init__(self,net,route):
        n = 784 - route.k
        self.stat = torch.empty((n,2),device=net.device)
        self.links = torch.arange(n,device=net.device)[None].repeat(2,1)
        super().__init__(net,route)
        self.records = []
        initial = self.capture

        def use():
            # The first pass supplies only this workpiece's B3 package statistics.
            trial = initial()
            outer = trial[3].cpu().numpy()
            stats = self.stat.cpu().numpy()
            links = assign(stats,outer)
            self.links.copy_(torch.from_numpy(links))
            final = initial()
            np.testing.assert_array_equal(stats,self.stat.cpu().numpy())
            np.testing.assert_array_equal(outer,final[3].cpu().numpy())
            self.records.append((outer[:,0].astype(np.uint16),stats,links.astype(np.uint16)))
            return final
        self.capture = use

    def alternatives(self,state,archive,fine,outer,phase):
        g,ref = archive
        o = self.layout.unfold(state,archive,fine,outer)
        r = g.float()-ref.float().unsqueeze(2)
        target = state[:,1+len(fine):].float().unsqueeze(2)
        self.stat[:,0].copy_(r.square().mean((2,3))[0].sqrt())
        self.stat[:,1].copy_(ref.float().square().mean(2)[0].sqrt())
        def restore(v):
            return pack(state,fine,outer,(target+v).to(state.dtype))
        match = r.index_select(1,self.links[0])
        random = r.index_select(1,self.links[1])
        local = match - match.mean(2,keepdim=True) + r.mean(2,keepdim=True)
        mse = lambda x:x.square().mean()
        checks = [mse(match-r),mse(random-r),mse(local-r),
                  (restore(r)!=o).float().mean(),mse(local.mean(2)-r.mean(2)),mse(r),
                  ((r.float().index_select(1,self.links[0])-match)!=0).float().mean()]
        return [o,restore(match),restore(local),restore(random)],checks

    def flush(self,p,n):
        assert len(self.records)==n+8
        first,stats,links = map(np.stack,zip(*self.records,strict=True))
        np.savez_compressed(OUT/(p+".assignment.npz"),first=first,stats=stats,links=links)
        self.records.clear()


if __name__=="__main__":
    main(Swap,TYPES,MODES)
