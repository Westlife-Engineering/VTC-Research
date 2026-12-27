"""P24. Dense rectangular tiled memory. Fixed FP32 3x3 supports.

One independent eager and one graph evaluation use the same tiled
calculation. The graph includes a current-feature copy into its input.
"""
import numpy as np
import torch
import torch.nn.functional as F
from accelerated.static import Capture
from retrieval.online import Short,study,raster,DEPTHS,dense
from synth.blocked import BlockBank

TILES=((2,4),(2,7),(4,4),(4,7),(7,7))


class Tile:
    def __init__(self,refs,h,w):
        n=14
        assert refs.shape==(8,n*n,4,1280) and refs.dtype==torch.float32
        self.h=h;self.w=w
        self.padded=(h+2)*(w+2)
        def grid(extra):
            y=np.arange(-extra,h+extra)
            x=np.arange(-extra,w+extra)
            a,b=np.meshgrid(y,x,indexing="ij")
            u,v=np.meshgrid(np.arange(0,n,h),np.arange(0,n,w),indexing="ij")
            rows=u.reshape(-1,1)+a.reshape(1,-1)
            cols=v.reshape(-1,1)+b.reshape(1,-1)
            ids=rows.clip(0,n-1)*n+cols.clip(0,n-1)
            return ids
        q=grid(0)
        k=grid(1)
        cells,rev=np.unique(q.flatten(),return_index=True)
        assert np.array_equal(cells,np.arange(n*n))
        def tensor(x):
            return torch.as_tensor(x,device=refs.device)
        self.query=tensor(q.flatten())
        self.reverse=tensor(rev)
        self.keys=refs.permute(1,0,2,3).index_select(0,tensor(k.flatten())).reshape(len(q),-1,1280)
        far=(np.abs(q[:,:,None]//n-k[:,None]//n)>1)|(np.abs(q[:,:,None]%n-k[:,None]%n)>1)
        self.far=tensor(far)[:,:,None,:,None]
        self.size_bytes=sum(x.numel()*x.element_size() for x in (self.query,self.reverse,self.keys,self.far))

    def __call__(self,x):
        z=F.normalize(x.float().reshape(-1,1280),dim=1)
        q=z.view(196,4,1280).index_select(0,self.query).reshape(len(self.keys),-1,1280)
        raw=torch.bmm(q,self.keys.transpose(1,2))
        distances=raw.view(len(q),self.h*self.w,4,self.padded,32)
        d=1-distances.masked_fill_(self.far,-torch.inf).amax((-2,-1))
        return d.amax(-1).flatten().index_select(0,self.reverse)


class Captured:
    def __init__(self,bank,seed,stream):
        self.x=seed.clone()
        self.call=Capture(lambda:bank(self.x).topk(2).values.double().mean(),stream)

    def __call__(self,x):
        self.x.copy_(x)
        return float(self.call()),False


def arrange(layout,refs,greedy):
    data=[list(raster(layout,r)) for r in refs]
    result={};info={}
    stream=torch.cuda.Stream()
    for j,x in zip(DEPTHS,zip(*data,strict=True),strict=True):
        templates=F.normalize(torch.stack(x).float(),dim=-1)
        full=BlockBank(templates,7)
        arms={"full":lambda x,b=full:dense(b,x),"full.graph":Captured(full,x[0],stream)}
        seq=templates[greedy[str(j)]]
        info["full"]=full.size_bytes
        for r in (1,2):
            a,b=BlockBank(seq[:r],7),BlockBank(seq[r:],7)
            arms[f"r{r}.k8"]=Short(full,a,b,8)
            info[f"r{r}.k8"]=a.size_bytes+b.size_bytes+full.size_bytes
        for u,v in TILES:
            key=f"t{u}x{v}"
            bank=Tile(templates,u,v)
            info[key]=bank.size_bytes
            arms[key]=lambda x,b=bank:dense(b,x)
            # Keep bank tensors live with the corresponding eager closure.
            arms[key+".graph"]=Captured(bank,x[0],stream)
        result[j]=arms
    return result,dict(bank_bytes_per_layer=info,graph="Captured retrieval with input copy. Others eager.",
                      allocated_mib=torch.cuda.memory_allocated()/2**20)


if __name__=="__main__":
    arms=["full","full.graph","r1.k8","r2.k8"]+[f"t{h}x{w}"+s for h,w in TILES for s in ("",".graph")]
    study(arms,arrange,"P24",{"full","full.graph","t7x7","t7x7.graph"})
