"""X02. Hold the query support fixed while changing how references are encoded.

For a given query, each normal reference is forced to use that query's
ordered native windows. Only the 384 chosen rows are updated. Rebuild
the reference bank for each query; this is an attribution study.
"""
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
from synth.blocked import BlockBank
from xcontext.change import TAPS,ARMS,kv,pool
from xcontext.score import load

MODES=("aligned","masked","foreign","permute_value")
BANKS=("full","full_selected",*MODES)
DEPTHS=(8,12,20,23)


def restricted(bank,dense,keep):
    """Mask out candidate reference locations not in this selection."""
    n,q,d=bank.shape
    assert (n,q,d)==(196,4,1280) and bank.tile==7
    norm=F.normalize(dense.float().reshape(-1,d),dim=-1)
    y=norm.view(n,q,d).index_select(0,bank.order).reshape(4,-1,d)
    values=torch.bmm(y,bank.keys.transpose(1,2))
    dots=values.view(4,49,q,81,32)
    far=bank.far|(~keep)[:,None,None,:,None]
    nearest=dots.masked_fill_(far,-torch.inf).amax((-2,-1))
    return (1-nearest).amax(-1).flatten().index_select(0,bank.inverse)


def candidate_ids(bank):
    start=bank.order.view(4,49)[:,0]
    off=torch.arange(-1,8,device=start.device)
    y=(start[:,None]//14+off).clamp(0,13)
    x=(start[:,None]%14+off).clamp(0,13)
    indices=(14*y[:,:,None]+x[:,None,:]).reshape(4,81)
    assert torch.equal(indices.view(4,9,9)[:,1:8,1:8].reshape(-1),bank.order)
    return indices


class Matched(Wide):
    def prepare(self,refs,other):
        self.patches=[self.layout.begin(load_rgb(r)).x for r in refs]
        self.foreign=kv(self.layout,pool(self.layout,other))
        self.positions=candidate_ids(self.model.banks[8])
        assert all(torch.equal(candidate_ids(bank),self.positions) for bank in self.model.banks.values())

    def bind(self,st):
        device=st.ix.device
        allowed=torch.zeros(784,dtype=torch.bool,device=device)
        allowed[st.ix]=True
        missing=torch.nonzero(~allowed).flatten()
        self.submask=allowed[None,None,:].expand(1,384,784).contiguous()
        remap=torch.arange(784,device=device)
        remap[missing]=missing.roll(200)
        self.shuffled={l:(k,v[remap]) for l,(k,v) in self.stored.items()}

    def kv_step(self,block,layer,x,rot,ix):
        q,k,v=project(block,x,rot)
        a,b={"aligned":self.stored,"masked":self.stored,"foreign":self.foreign,
             "permute_value":self.shuffled}[self.mode][layer]
        keys=a.index_copy(0,ix,k)
        vals=b.index_copy(0,ix,v)
        mask=self.submask if self.mode=="masked" else self.rect
        out=packed.batch(q[None],keys[None],vals[None],mask)
        y=x+block.attn.proj(out.reshape(len(x),-1))
        return y+block.mlp(block.norm2(y))

    def snapshots(self,st):
        out={}
        for j in DEPTHS:
            self.advance(st,j)
            dense=st.x.new_zeros((196,4,1280))
            dense.index_copy_(0,st.grid,st.x.view(-1,4,1280))
            out[j]=dense
        return out

    def trial(self,image):
        start=self.advance(self.start(image,"mean384"),7)
        self.bind(start)
        valid=start.selected[self.positions]
        seeds=[self.advance(replace(start,x=x.index_select(0,start.ix),layer=0),7) for x in self.patches]
        queries={};memory={}
        for m in MODES:
            self.mode=m
            queries[m]=self.snapshots(replace(start))
            refs=[self.snapshots(replace(s)) for s in seeds]
            memory[m]={j:BlockBank(F.normalize(torch.stack([r[j] for r in refs]).float(),dim=-1),7)
                       for j in DEPTHS}
        outputs=[]
        for m in MODES:
            line=[]
            for b in BANKS:
                seq=[]
                for j,q in queries[m].items():
                    if b=="full":
                        val=self.model.banks[j](q)
                    else:
                        lookup=self.model.banks[j] if b=="full_selected" else memory[b][j]
                        val=restricted(lookup,q,valid)
                    seq.append(val.masked_fill(~start.selected,FILL))
                line.append(torch.stack(seq))
            outputs.append(torch.stack(line))
        return torch.stack(outputs).cpu().numpy()


@torch.inference_mode()
def main():
    m02,x01=parents()[:2]
    p,rows,h,g,old,mass,ctrl=load(x01)
    assert p==sys.argv[1]
    other=read(x01)["other"]
    refs=groups(p)[3];donor=groups(other)[3]
    layout=Layout(VisualOnly(read(m02)["source"],"7B"),392)
    model=Matched(layout,list(map(load_rgb,refs)),DEPTHS)
    model.prepare(refs,donor)
    ids=[r["id"] for r in rows+h]
    save("design.json",dict(x01=x01,product=p,other=other,ids=ids,modes=MODES,banks=BANKS,taps=DEPTHS,
        refs=[r["id"] for r in refs],donor=[r["id"] for r in donor],
        query="Fixed dynamic mean384 selection shared across arms and reference images for this query.",
        support="full_selected and all four recomputed banks exclude unselected grid locations. Full is unrestricted."))
    data=[];checks=[]
    for i,r in enumerate(rows+h):
        expired()
        a=model.trial(load_rgb(r))
        assert np.isfinite(a).all()
        for m,mode in enumerate(MODES):
            for j,k in enumerate(DEPTHS):
                assert np.array_equal(a[m,0,j],old[i,ARMS.index(mode),TAPS.index(k)])
        assert np.all(a[:,0]<=a[:,1])
        assert np.all((a==FILL)==(a[:1,:1,:1]==FILL)) and np.sum(a[0,0,0]>-1)==96
        checks.append(dict(id=r["id"],sha=sha(a.tobytes())))
        data.append(a)
        if i%10==0:
            print(p,i,len(rows+h),torch.cuda.max_memory_allocated()/2**20)
    np.save(OUT/"maps.npy",np.stack(data))
    table("checks.csv",checks)
    save("summary.json",dict(n=len(ids),x01=x01,product=p,other=other,checks=len(ids)*len(MODES)*len(DEPTHS),
        peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    main()
