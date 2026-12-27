"""DINO2. Fixed 8-reference support. No rotation, cropping, or foreground masks.

Report exact per-14px-patch distances before reducing over four patches
or taking the largest 1% of patch distances. Cosine retrieval is FP32.
"""
from itertools import product
import sys
import numpy as np
import torch
import torch.nn.functional as F
from common import OUT,expired,save,sha
from contrast.score import P
from evidence.verify import groups
from roles.data import load_rgb
from scorecard import parents,read,table
from smalltower.encoder import Small,TAPS,digest

SIDES=(392,672)
OTHER=(280,336,504,588,784,896)
PREC={"half":torch.float16,"float":torch.float32}
SUPPORT=("cell","local","global")


class Memory:
    def __init__(self,states,side):
        assert len(states)==8
        self.ref=F.normalize(torch.stack(states).float(),dim=-1)
        self.n=(side//28)**2
        assert self.ref.shape==(8,self.n,4,384)
        ids=torch.arange(self.n,device=self.ref.device)
        xy=torch.stack([ids//(side//28),ids%(side//28)],dim=-1)
        self.far=(xy[:,None]-xy).abs().amax(-1)>1
        self.keys=self.ref.permute(1,0,2,3).reshape(-1,384).contiguous()

    def __call__(self,x,check=False):
        q=F.normalize(x.float(),dim=-1)
        cos=(q.reshape(-1,384)@self.keys.T).view(self.n,4,self.n,32)
        best=cos.amax(-1)
        cell=best.diagonal(dim1=0,dim2=2).T
        local=best.masked_fill(self.far[:,None],-torch.inf).amax(-1)
        whole=best.amax(-1)
        out=1-torch.stack([cell,local,whole])
        if check:
            assert torch.all(out[:-1]>=out[1:])
            assert torch.isfinite(out).all()
            # Independent direct products at a corner and a central cell.
            for i in [0,self.n//2+int(self.n**.5)//2]:
                for j,keep in enumerate((self.far[i].new_zeros(self.n),~self.far[i],self.far[i].new_ones(self.n))):
                    if j==0:
                        keep[i]=True
                    key=self.ref[:,keep].reshape(-1,384)
                    dot=(key.unsqueeze(0)*q[i,:,None]).sum(-1).amax(-1)
                    assert torch.max(torch.abs((1-dot)-out[j,i]))<3.e-6
        return out


@torch.inference_mode()
def main():
    probe=parents()[0]
    p=sys.argv[1]
    assert p in P
    rows,h,g,ref=groups(p)
    ids=[r["id"] for r in rows+h]
    extra=len(sys.argv)>2 and sys.argv[2]=="scale"
    sizes,kinds=(OTHER,{"half":torch.float16}) if extra else (SIDES,PREC)
    save("design.json",dict(probe=probe,product=p,sides=sizes,precision=list(kinds),taps=TAPS,
        support=SUPPORT,ids=ids,refs=[r["id"] for r in ref],
        trial="Truncated native SDPA features after a shared final LayerNorm, class token excluded. Fixed unaugmented RGB.",
        layout="N,layer,support,cell,subpatch. Retrieve FP32 cosine distances to 8 normal images."))
    checks=[]
    for name,dtype in kinds.items():
        model=Small(read(probe)["asset"],dtype)
        for side in sizes:
            features=[model.features(load_rgb(r),side) for r in ref]
            stores={j:Memory([v[j] for v in features],side) for j in TAPS}
            ref_keys={j:digest(v.keys) for j,v in stores.items()}
            data=np.lib.format.open_memmap(OUT/f"{name}.{side}.npy",mode="w+",dtype=np.float32,
                                   shape=(len(ids),len(TAPS),len(SUPPORT),(side//28)**2,4))
            for i,r in enumerate(rows+h):
                expired()
                f=model.features(load_rgb(r),side)
                a=torch.stack([stores[j](f[j],i==0) for j in TAPS]).cpu().numpy()
                assert np.isfinite(a).all() and np.all(a[:,:-1]>=a[:,1:])
                assert a.min()>-1.e-5 and a.max()<=2.00001
                data[i]=a
                checks.append(dict(id=r["id"],precision=name,side=side,sha=sha(a.tobytes())))
                if i%50==0:
                    print(p,side,name,i,len(ids),torch.cuda.max_memory_allocated()/2**20)
            data.flush()
            save(f"{name}.{side}.json",dict(ref_keys=ref_keys,bytes=data.nbytes))
            del stores,features,data
        del model
    table("checks.csv",checks)
    save("summary.json",dict(probe=probe,product=p,n=len(ids),checks=len(checks),
        maps=len(checks)*len(TAPS)*len(SUPPORT),peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    main()
