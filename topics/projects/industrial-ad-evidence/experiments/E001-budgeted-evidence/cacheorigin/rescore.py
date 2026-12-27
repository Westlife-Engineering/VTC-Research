"""X04c. Collect nearest raw distances from every live patch to all eight donors."""
from dataclasses import replace
import numpy as np
import torch
import torch.nn.functional as F
from accelerated.front import Layout
from common import expired,OUT,save,sha,parent_file
from contrast.standalone import VisualOnly
from cacheorigin.cross import Origin,distances,splits,ARMS4
from cacheorigin.score import verify
from evidence.verify import groups
from roles.data import load_rgb
from scorecard import parents,read,table


class Distances(Origin):
    def prepare(self):
        self.caches=[self.stored,self.stored]
        bank=self.model.banks[23]
        # Interior cells of the four 7x7 tiles cover the full map once each.
        core=bank.keys.view(4,9,9,8,4,1280)[:,1:8,1:8].reshape(196,8,4,1280)
        self.whole=core.index_select(0,bank.inverse).contiguous().view(-1,1280)
        self.omit=~torch.tensor(np.stack([splits(),~splits(),np.ones_like(splits())],1),device=core.device)

    def trial(self,image):
        st=self.advance(self.start(image,"mean384"),7)
        allowed=torch.zeros(784,dtype=torch.bool,device=st.ix.device)
        allowed[st.ix]=True
        self.submask=allowed[None,None,:].expand(1,384,784).contiguous()
        maps=[]
        for self.c in range(2):
            done=self.advance(replace(st),23)
            dense=done.x.new_zeros((196,4,1280))
            dense.index_copy_(0,done.grid,done.x.view(-1,4,1280))
            local=distances(self.model.banks[23],dense)
            raw=F.normalize(dense.float().reshape(-1,1280),dim=-1)@self.whole.T
            wide=1-raw.view(196,4,196,8,4).amax((2,4))
            maps.append(torch.stack([local,wide]))
        out=torch.stack(maps)
        delta=(out[:,1]-out[:,0]).max().item()
        assert delta<=2.e-6 and torch.isfinite(out).all()
        comparison=out[:,0,None,None].masked_fill(self.omit[None,:,:,None,None,:],torch.inf)
        replay=comparison.amin(-1).amax(-1).masked_fill(~st.selected,-10000.)
        return out[:,:,st.selected].cpu().numpy(),replay.cpu().numpy(),st.selected.cpu().numpy(),delta


@torch.inference_mode()
def main():
    m02,*jobs=parents()
    layout=Layout(VisualOnly(read(m02)["source"],"7B"),392)
    index={}
    checks=[]
    overlaps=0
    for job in jobs:
        p,rows,g,old=verify(job)
        _,h,_,refs=groups(p)
        images=list(map(load_rgb,refs))
        model=Distances(layout,images,(23,))
        model.prepare()
        index[p]=job
        data=[]
        chosen=[]
        for i,row in enumerate(rows+h):
            expired()
            a,b,sel,delta=model.trial(load_rgb(row))
            for n,key in enumerate(("U","M")):
                assert np.array_equal(b[n],old[i][:,[ARMS4.index(key+t) for t in "ABU"],1,:])
            assert sel.sum()==96 and np.array_equal(sel,old[i,0,0,1]>-1)
            checks.append(dict(product=p,id=row["id"],sha=sha(a.tobytes()),sel=sha(sel.tobytes()),slack=delta))
            data.append(a)
            chosen.append(sel)
            overlaps+=b.shape[0]*b.shape[1]*b.shape[2]
        np.save(OUT/(p+".npy"),np.stack(data))
        np.save(OUT/(p+"-keep.npy"),np.stack(chosen))
        print(p,len(data),torch.cuda.max_memory_allocated()/2**20,flush=True)
        del model
    table("checks.csv",checks)
    save("summary.json",dict(index=index,depth=23,n=len(checks),control_maps=overlaps,
        shape="N x (U M) x (3x3 global) x 96 x 4 x 8. Selected cells in raster order.",
        worst_containment=max(x["slack"] for x in checks)))


if __name__=="__main__":
    main()
