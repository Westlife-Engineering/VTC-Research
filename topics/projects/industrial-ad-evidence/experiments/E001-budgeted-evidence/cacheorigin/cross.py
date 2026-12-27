"""X04a. Match and cross the identities underlying static K/V and retrieval."""
from dataclasses import replace
import sys
import numpy as np
import torch
import torch.nn.functional as F
from accelerated.front import Layout
from common import expired,OUT,save,sha
from contrast.standalone import VisualOnly
from earlywin.cached import project
from earlywin.width import Wide,FILL
from evidence.verify import groups
from kernels import packed
from roles.data import load_rgb
from scorecard import parents,read,table
from xcontext.change import TAPS,ARMS,kv,collect,LAYERS
from xcontext.score import load

DEPTHS=(8,23)
ARMS4=tuple(a+b for a in "ABUM" for b in "ABU")


def splits():
    masks=np.array([[((i&j).bit_count() % 2)==0 for i in range(8)] for j in range(1,8)])
    assert masks.shape==(7,8) and np.all(masks.sum(1)==4)
    assert np.array_equal((masks[:,:,None]==masks[:,None,:]).sum(0),np.eye(8)*4+3)
    return masks


def distances(bank,dense):
    """Min distance per reference and query patch, keeping the original tiled GEMM."""
    n,q,d=bank.shape
    assert (n,q,d)==(196,4,1280) and bank.tile==7
    unit=F.normalize(dense.float().reshape(-1,d),dim=-1)
    y=unit.view(n,q,d).index_select(0,bank.order).reshape(4,-1,d)
    dots=torch.bmm(y,bank.keys.transpose(1,2)).view(4,49,q,81,32)
    best=dots.masked_fill_(bank.far,-torch.inf).view(4,49,q,81,8,q).amax((3,5))
    return (1-best).reshape(n,q,8).index_select(0,bank.inverse)


class Origin(Wide):
    def prepare(self,images):
        device=self.layout.e.device
        states=[collect(self.layout,im) for im in images]
        mats={l:torch.stack([s[l] for s in states]).float() for l in LAYERS}
        full=kv(self.layout,{l:t.mean(0).half() for l,t in mats.items()})
        assert all(torch.equal(a,b) for l in LAYERS for a,b in zip(full[l],self.stored[l],strict=True))
        self.caches=[self.stored,self.stored]
        m=torch.tensor(splits(),device=device)
        for mask in m:
            for which in (mask,~mask):
                self.caches.append(kv(self.layout,{l:t[which].mean(0).half() for l,t in mats.items()}))
        self.omit=~torch.stack((m,~m,torch.ones_like(m)),dim=1)[:,None,:,None,None,:]

    def kv_step(self,block,layer,x,rot,ix):
        q,k,v=project(block,x,rot)
        a,b=self.caches[self.c][layer]
        keys=a.index_copy(0,ix,k)
        vals=b.index_copy(0,ix,v)
        mask=self.submask if self.c==1 else self.rect
        out=packed.batch(q[None],keys[None],vals[None],mask)
        y=x+block.attn.proj(out.reshape(len(x),-1))
        return y+block.mlp(block.norm2(y))

    def trial(self,image):
        start=self.advance(self.start(image,"mean384"),7)
        allowed=torch.zeros(784,dtype=torch.bool,device=start.ix.device)
        allowed[start.ix]=True
        self.submask=allowed[None,None,:].expand(1,384,784).contiguous()
        buf=[]
        for self.c in range(len(self.caches)):
            st=replace(start)
            seq=[]
            for j in DEPTHS:
                self.advance(st,j)
                dense=st.x.new_zeros((196,4,1280))
                dense.index_copy_(0,st.grid,st.x.view(-1,4,1280))
                seq.append(distances(self.model.banks[j],dense))
            buf.append(torch.stack(seq))
        m=len(splits())
        grid=torch.stack(buf)
        # Duplicated U and M query states are shared across all partitions.
        grid=torch.cat((grid[2:].view(m,2,2,196,4,8),grid[:2].expand(m,-1,-1,-1,-1,-1)),dim=1)
        by_bank=grid[:,:,:,None].masked_fill(self.omit[:,None],torch.inf).amin(-1).amax(-1)
        return by_bank.transpose(2,3).reshape(m,12,2,196).masked_fill(~start.selected,FILL).cpu().numpy()


@torch.inference_mode()
def main():
    m02,x01=parents()[:2]
    p,rows,h,g,old,mass,ctrl=load(x01)
    assert p==sys.argv[1]
    refs=groups(p)[3]
    layout=Layout(VisualOnly(read(m02)["source"],"7B"),392)
    images=list(map(load_rgb,refs))
    model=Origin(layout,images,DEPTHS)
    model.prepare(images)
    ids=[r["id"] for r in rows+h]
    save("design.json",dict(x01=x01,product=p,ids=ids,arms=ARMS4,depths=DEPTHS,
        refs=[r["id"] for r in refs],splits=splits().astype(int).tolist(),
        note="A=1, B=0. K/V source then retrieval source. M masked, U eight. Mean384 selected by all eight."))
    data=[];checks=[]
    for i,r in enumerate(rows+h):
        expired()
        a=model.trial(load_rgb(r))
        assert np.isfinite(a).all()
        for mode,arm in (("aligned","UU"),("masked","MU")):
            for j,k in enumerate(DEPTHS):
                assert np.all(a[:,ARMS4.index(arm),j]==old[i,ARMS.index(mode),TAPS.index(k)])
        for x in "ABUM":
            for y in "AB":
                assert np.all(a[:,ARMS4.index(x+"U")]<=a[:,ARMS4.index(x+y)])
        assert np.all((a==FILL)==(a[:1,:1,:1]==FILL)) and np.sum(a[0,0,0]>-1)==96
        checks.append(dict(id=r["id"],sha=sha(a.tobytes())))
        data.append(a)
        if i%20==0:
            print(p,i,len(rows+h),torch.cuda.max_memory_allocated()/2**20,flush=True)
    np.save(OUT/"maps.npy",np.stack(data))
    table("checks.csv",checks)
    save("summary.json",dict(n=len(ids),x01=x01,product=p,controls=len(ids)*2*len(DEPTHS),
        peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    main()
