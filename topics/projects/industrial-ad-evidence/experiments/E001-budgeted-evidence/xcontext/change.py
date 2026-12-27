"""X01. Intervene on unobserved key/value rows of each global block.

All policies receive the same live 384 queries. 'actual' uses two full
hidden states of this image, an expensive mechanism probe. No region
annotations or labels are available to the layer computations.
"""
from dataclasses import replace
import math,sys
import numpy as np
import torch
from accelerated.front import Layout
from common import OUT,expired,save,sha
from contrast.score import P
from contrast.standalone import VisualOnly
from earlywin.cached import project
from earlywin.width import Wide,load
from evidence.verify import groups
from kernels import packed
from roles.data import load_rgb
from scorecard import parents,read,table

TAPS=(8,12,16,20,23)
LAYERS=(7,15)
ARMS=("aligned","masked","zero","zero_value","zero_key","foreign","foreign_key","foreign_value",
      "permute_pair","permute_value","move_content","template","actual")


def collect(layout,image):
    st=layout.begin(image)
    return {l:layout.advance(st,l).x for l in LAYERS}


def pool(layout,ref):
    states=[collect(layout,load_rgb(r)) for r in ref]
    return {l:torch.stack([r[l] for r in states]).float().mean(0).half() for l in LAYERS}


def kv(layout,states):
    return {l:tuple(x.contiguous() for x in project(layout.e.vi.blocks[l],val,layout.meta[0])[1:])
            for l,val in states.items()}


def mass(q,k,missing):
    """Mean attention mass, independently reconstructed in FP32.

    The intervention uses native SDPA. These FP32 probabilities are
    observations only and are not substituted into the forward pass.
    """
    logits=torch.bmm(q.float().transpose(0,1),k.float().permute(1,2,0))/math.sqrt(k.shape[-1])
    return logits.softmax(-1).mean(1).index_select(1,missing).sum(-1)


class Intervention(Wide):
    def prepare(self,refs,other):
        # Verify the K21 cache by a second construction from the original
        # reference images before modifying normal content or coordinates.
        self.base=pool(self.layout,refs)
        check=kv(self.layout,self.base)
        assert all(torch.equal(x,y) for l in LAYERS for x,y in zip(self.stored[l],check[l],strict=True))
        self.foreign=kv(self.layout,pool(self.layout,other))
        self.template=kv(self.layout,{l:x.float().mean(0,keepdim=True).half().expand_as(x).contiguous()
                                      for l,x in self.base.items()})
        self.zero={l:tuple(torch.zeros_like(x) for x in self.stored[l]) for l in LAYERS}

    def bind(self,cursor,image):
        device=cursor.ix.device
        allowed=torch.zeros(784,dtype=torch.bool,device=device)
        allowed[cursor.ix]=True
        missing=torch.nonzero(~allowed).flatten()
        assert missing.shape==(400,)
        self.missing=missing
        self.submask=allowed[None,None,:].expand(1,384,784).contiguous()
        remap=torch.arange(784,device=device)
        # Move pairs by half of the missing sequence; this is an involution
        # on the unqueried positions and fixes every query position.
        remap[missing]=missing.roll(200)
        self.permuted={l:(k[remap],v[remap]) for l,(k,v) in self.stored.items()}
        self.moved=kv(self.layout,{l:x[remap] for l,x in self.base.items()})
        for l in LAYERS:
            assert torch.equal(self.moved[l][1],self.permuted[l][1])
        self.actual=kv(self.layout,collect(self.layout,image))

    def memory(self,l):
        k,v=self.stored[l]
        alt,w=self.foreign[l]
        z,t=self.zero[l]
        return dict(aligned=(k,v),masked=(k,v),zero=(z,t),zero_key=(z,v),zero_value=(k,t),
                    foreign=(alt,w),foreign_key=(alt,v),foreign_value=(k,w),
                    permute_pair=self.permuted[l],permute_value=(k,self.permuted[l][1]),
                    move_content=self.moved[l],template=self.template[l],actual=self.actual[l])[self.mode]

    def kv_step(self,block,layer,x,rot,ix):
        q,k,v=project(block,x,rot)
        a,b=self.memory(layer)
        keys=a.index_copy(0,ix,k)
        vals=b.index_copy(0,ix,v)
        masked=self.mode=="masked"
        mask=self.submask if masked else self.rect
        self.measures.append(torch.zeros(q.shape[1],device=x.device) if masked else mass(q,keys,self.missing))
        out=packed.batch(q[None],keys[None],vals[None],mask)
        y=x+block.attn.proj(out.reshape(len(x),-1))
        return y+block.mlp(block.norm2(y))

    def trial(self,image):
        start=self.advance(self.start(image,"mean384"),7)
        self.bind(start,image)
        data=[];obs=[]
        for arm in ARMS:
            st=replace(start)
            self.mode=arm
            self.measures=[]
            data.append(torch.stack([self.read_map(self.advance(st,k)) for k in TAPS]))
            obs.append(torch.stack(self.measures))
        return torch.stack(data).cpu().numpy(),torch.stack(obs).cpu().numpy()


@torch.inference_mode()
def main():
    m02,k21=parents()[:2]
    p,rows,h,g,refs,ctrl=load(k21)
    assert p==sys.argv[1] and p in P
    foreign=P[(P.index(p)+1)%len(P)]
    other=groups(foreign)[3]
    assert not set(r["id"] for r in refs)&set(r["id"] for r in other)
    layout=Layout(VisualOnly(read(m02)["source"],"7B"),392)
    model=Intervention(layout,list(map(load_rgb,refs)),TAPS)
    model.prepare(refs,other)
    ids=[r["id"] for r in rows+h]
    save("design.json",dict(k21=k21,product=p,taps=TAPS,arms=ARMS,layers=LAYERS,model="7B",side=392,
        ids=ids,other=foreign,refs=[r["id"] for r in refs],other_refs=[r["id"] for r in other],
        key_permutation="Roll 200 among 400 missing positions, after rotary; move_content permutes before rotary.",
        template="One mean hidden vector per layer across all locations on eight references. Use destination rotary.",
        actual="Replace missing positions with full-image key and value. Not an early path."))
    data=[];measures=[];checks=[]
    for i,r in enumerate(rows+h):
        expired()
        a,m=model.trial(load_rgb(r))
        assert np.isfinite(a).all() and np.isfinite(m).all() and (m>=0).all() and (m<=1.00001).all()
        for col,k in enumerate(TAPS):
            assert np.array_equal(a[0,col],ctrl["mean384",k][i])
        assert np.all((a==-10000.)==(a[:1,:1]==-10000.)) and np.sum(a[0,0]>-1)==96
        data.append(a);measures.append(m)
        checks.append(dict(id=r["id"],sha=sha(a.tobytes()),mass=sha(m.tobytes())))
        if i%20==0:
            print(p,i,len(ids),torch.cuda.max_memory_allocated()/2**20)
    table("checks.csv",checks)
    np.save(OUT/"maps.npy",np.stack(data))
    np.save(OUT/"mass.npy",np.stack(measures))
    save("summary.json",dict(product=p,k21=k21,other=foreign,n=len(ids),check=len(ids)*len(TAPS),
        peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    main()
