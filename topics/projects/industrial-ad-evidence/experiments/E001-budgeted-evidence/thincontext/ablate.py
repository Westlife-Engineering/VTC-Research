"""DINO20g. Same-phase spatial controls. Only masks change inside the selected layers."""
from copy import copy
import numpy as np
import torch
import torch.nn.functional as F
from accelerated.bench import timed
from common import OUT,save,expired
from contrast.score import P
from evidence.verify import groups
from fastpixels import device_rgb,prepare
from roles.data import load_rgb
from scorecard import read,parents,table
from smalltower.encoder import Small
from smalltower.service import upload
from smalltower.stream import Program
from thincontext.grouped import Layout,Grouped
from thincontext.compare import Detector
from timing import observe

# First integer is key offset in phase raster. S0 and X0 are independent controls.
ARMS={"S0":None,"X0":None,"diag":(0,1,12),"next":(1,1,12),
      "early":(0,1,4),"middle":(0,5,8),"late":(0,9,12)}


def masked_layout(layout,offset,device,dtype):
    assert layout.mode=="S0"
    y=copy(layout)
    n=layout.n
    z=torch.zeros((1,1,n,n+8),device=device,dtype=dtype)
    ix=torch.arange(n,device=device)
    z[0,0,ix,1+(ix+offset)%n]=-torch.inf
    y.pm=z[...,:n+1]
    return y


class Remove(Program):
    def __init__(self,tower,mode):
        self.variant=mode
        self.rule=Layout(64,"X0" if mode=="X0" else "S0",tower.device,tower.precision)
        self.codes=[self.rule]*12
        if ARMS[mode] is not None:
            offset,i,j=ARMS[mode]
            alt=masked_layout(self.rule,offset,tower.device,tower.precision)
            self.codes[i-1:j]=[alt]*(j-i+1)
        super().__init__(tower,896)

    def encode(self,a):
        x=self.rule.start(self.tower.network.embeddings(self.tower.normalize(a)))
        for layer,layout in zip(self.tower.network.encoder.layer,self.codes,strict=True):
            x=layout.patch(layer,x)
        return self.tower.tap(self.rule.finish(x),self.side)


@torch.inference_mode()
def main():
    asset,curve,pixels,pilot=parents()[:4]
    assert read(pilot)["plans"]["S0"]==[896,"S0"] and read(pixels)["changed"]==0
    with observe():
        tower=Small(asset)
        prepare(896)
        programs={k:Remove(tower,k) for k in ARMS}
        checks=[]
        for k in ("S0","X0"):
            ctrl=Grouped(tower,896,k)
            for p in P[:2]:
                image=device_rgb(load_rgb(groups(p)[0][0]))
                assert torch.equal(upload(ctrl,image),upload(programs[k],image))
                checks.append(dict(product=p,arm=k,exact=True))
            del ctrl
        stats=[]
        for p in P:
            rows,h,g,refs=groups(p)
            assert read(curve,p+".json")["ids"]==[r["id"] for r in rows+h]
            images=list(map(load_rgb,rows))
            ref=list(map(load_rgb,refs))
            maps={};cos={}
            # One shared set of real input images. Each arm encodes its own bank and queries.
            for k,pr in programs.items():
                expired()
                det=Detector(pr,ref)
                values=[]
                for i,im in enumerate(images):
                    values.append(det.full(im))
                    if i==0:
                        rgb=device_rgb(im)
                        direct=pr.encode(pr.input)
                        assert torch.equal(direct,pr.capture()) and torch.isfinite(direct).all()
                        base=upload(programs["S0"],rgb)
                        cos[k]=float(F.cosine_similarity(base.float(),direct.float(),dim=-1).mean())
                y=np.stack(values)
                assert y.shape==(len(rows),1024) and np.isfinite(y).all()
                maps[k]=y
                stats.append(dict(product=p,arm=k,cos_sample=cos[k],n=len(rows)))
            np.savez(OUT/(p+".npz"),**maps)
            save(p+".json",dict(ids=[r["id"] for r in rows],refs=[r["id"] for r in refs],sample=cos))
            print(p,len(rows),cos,flush=True)
    table("samples.csv",stats)
    save("summary.json",dict(asset=asset,pixels=pixels,pilot=pilot,curve=curve,checks=checks,arms=ARMS,
        schedule=list(ARMS),side=896,scope="Full-resolution branch ablation, direct global bank, no timing."))


if __name__=="__main__":
    main()
