"""DINO37c. Single-tower internal proposals before transient grouping.

Each depth is computed directly from 784 RGB. The high distance cube only
checks the last-block positive control. Reference proposals never use self.
"""
import sys
import numpy as np
import torch
import torch.nn.functional as F
from common import OUT,expired,save
from contrast.score import P
from evidence.verify import groups
from fastpixels import device_rgb,prepare
from roles.data import load_rgb
from scorecard import parents,table
from smalltower.encoder import Small
from smalltower.service import upload
from smalltower.stream import Program
from reservoir.screen import panel
from reexpand.core import apply

DEPTHS=(0,1,2,3,6,9,11,12)
NAMES=("energy","within","context","class","novel","global","pooled","same","aligned","local","local_avg")


class Tap(Program):
    def __init__(self,net,depth):
        self.depth=depth
        super().__init__(net,784)

    def encode(self,pixels):
        t=self.tower
        x=t.network.embeddings(t.normalize(pixels))
        x=apply(t.network,x,0,self.depth)
        p=t.tap(x,784)
        y=t.network.layernorm(x)[:,:1]
        e=x[0,1:].float().square().mean(1)
        energy=e.view(28,2,28,2).transpose(1,2).reshape(784,4).amax(1)
        return F.normalize(p.float(),dim=-1),F.normalize(y.float(),dim=-1).view(-1),energy


def near_cells(device):
    j=torch.arange(784,device=device)
    y,x=j//28,j%28
    return ((y[:,None]-y).abs()<=1)&((x[:,None]-x).abs()<=1)


class Support:
    def __init__(self,rx):
        self.n=len(rx)
        assert self.n in (7,8) and rx.shape[1:]==(784,4,384)
        self.all=rx.permute(1,0,2,3).reshape(-1,384).contiguous()
        self.means=F.normalize(rx.mean(2),dim=-1).transpose(0,1).contiguous()
        self.near=near_cells(rx.device)


def own(q,cls,e):
    g=F.normalize(q.mean(1),dim=-1)
    local=F.avg_pool2d(g.T.view(1,384,28,28),3,stride=1,padding=1,count_include_pad=False)
    context=F.normalize(local.view(384,784).T,dim=1)
    return {"energy":e,"within":1-(q*g[:,None]).sum(2).amin(1),
            "context":1-(q*context[:,None]).sum(2).amin(1),
            "class":1-(q@cls).amin(1)},g


def rank(q,cls,e,bank):
    data,g=own(q,cls,e)
    data["novel"]=1-(g@g.T).masked_fill(bank.near,-torch.inf).amax(1)
    raw=1-(q.view(-1,384)@bank.all.T).amax(1)
    data["global"]=raw.view(784,4).amax(1)
    dot=(g@bank.means.reshape(-1,384).T).view(784,784,bank.n).amax(2)
    data["pooled"]=1-dot.amax(1)
    data["same"]=1-dot.diagonal()
    data["aligned"]=1-torch.bmm(q,bank.all.view(784,bank.n*4,384).transpose(1,2)).amax(2).amin(1)
    data["local"]=1-dot.masked_fill(~bank.near,-torch.inf).amax(1)
    data["local_avg"]=1-((g[:,None]*bank.means).sum(2)).mean(1)
    assert tuple(data)==NAMES
    return torch.stack(list(data.values())).cpu().numpy()


def raster_to_groups(v):
    return v.reshape(-1,28,2,28,2).transpose(0,1,3,2,4).reshape(len(v),784,4).max(2)


def execute(p,depth,prog,high,probe):
    rows,h,g,info,cube=panel(high,p)
    refs=groups(p)[3]
    assert info["side"]==784
    query=(rows+h)[:5] if probe else rows+h
    rr=[]
    for r in refs:
        expired()
        rr.append(tuple(x.clone() for x in upload(prog,device_rgb(load_rgb(r)))))
    rx=torch.stack([r[0] for r in rr])
    proposals=[]
    for i,r in enumerate(rr):
        expired()
        bank=Support(torch.cat((rx[:i],rx[i+1:])))
        proposals.append(rank(*r,bank))
    bank=Support(rx)
    for r in query:
        expired()
        proposals.append(rank(*upload(prog,device_rgb(load_rgb(r))),bank))
    vals=np.stack(proposals)
    assert vals.shape==(len(query)+8,len(NAMES),784) and np.isfinite(vals).all()
    checked=0
    if depth==12:
        high_q=cube[64:64+len(query),:8].min(1)
        high_r=cube[:8,:8].copy()
        high_r[np.arange(8),np.arange(8)]=np.inf
        target=raster_to_groups(np.concatenate((high_r.min(1),high_q)))
        np.testing.assert_array_equal(vals[:,NAMES.index("global")],target)
        checked=target.size
    np.save(OUT/(p+".npy"),vals,allow_pickle=False)
    save(p+".json",dict(ids=[r["id"] for r in refs+query],shape=list(vals.shape),depth=depth))
    print(p,len(query),checked,flush=True)
    return dict(product=p,queries=len(query),names=len(NAMES),checked=checked)


@torch.inference_mode()
def main():
    asset,high=parents()[:2]
    depth=int(sys.argv[1])
    probe="probe" in sys.argv
    assert depth in DEPTHS
    prepare(784)
    net=Small(asset)
    tap=Tap(net,depth)
    records=[execute(p,depth,tap,high,probe) for p in (P[:1] if probe else P)]
    table("by.csv",records)
    save("summary.json",dict(asset=asset,high=high,side=784,names=NAMES,depth=depth,probe=probe,
          checked=sum(x["checked"] for x in records),references=8,reference_policy="leave-one-out",
          peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    main()
