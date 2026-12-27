"""D72c3. Match the original B3 and compare equivalent K/V encodings at B11."""
import sys
import numpy as np
import torch
import torch.nn.functional as F
from accelerated.static import Capture
from common import OUT,expired,parent_file,save
from contrast.score import P
from fastpixels import prepare,device_rgb
from keynumeric.paths import bias,indices,L,H,RIGHT,LEFT
from reexpand.context_width import asymmetric
from reexpand.core import apply
from reexpand.cross_times import keys
from reexpand.dense import centers,head
from reexpand.folds import data,observe
from reexpand.propose import Tap
from reexpand.stage import early_values
from reexpand.streamline import contract,restore
from roles.data import load_rgb
from scorecard import parents,read,table
from smalltower.encoder import Small
from smalltower.peaks import PeakBank
from smalltower.service import upload
from smalltower.stream import Program
from subpatch.online import grid

METHODS=("exact","order")
CHECK=("next","raw")
PROBE=("pad","quad")
TIMES=("early","late")


def name(c):
    q,m,i=c
    return f"q{q}.{m}."+TIMES[i]


class Prefix(Program):
    def __init__(self,t):
        d=t.device
        self.cells=torch.arange(3136,device=d).view(28,2,28,2).transpose(1,2).reshape(784,4)
        self.early=torch.zeros((784,32,384),device=d)
        self.exclude=torch.zeros(8,dtype=torch.bool,device=d)
        super().__init__(t,784)

    def encode(self,image):
        t=self.tower
        x=apply(t.network,t.network.embeddings(t.normalize(image)),0,3)
        h=t.tap(x,784)
        q=F.normalize(h.float(),dim=-1)
        z=torch.bmm(q,self.early.transpose(1,2)).view(784,4,8,4)
        z.masked_fill_(self.exclude[None,None,:,None],-torch.inf)
        rank=(1-z.amax((2,3))).amax(1).argsort(stable=True,descending=True)
        idx=self.cells.index_select(0,rank).flatten()
        ordered=torch.cat((x[:,:1],x[:,1:].index_select(1,idx)),1)
        return ordered,h,idx,rank


class Suffix:
    def __init__(self,pre,config):
        self.q,self.mode,self.phase=config
        t=pre.tower
        self.order=indices(t.device)[1]
        self.active=bias(self.mode if self.mode!="order" else "raw",t.device,t.precision)
        self.passive=None
        if self.mode not in ("raw","order"):
            self.passive=bias("next",t.device,t.precision)
            self.passive.zero_()
        self.program=Capture(lambda:self.run(t,*pre.capture.out),torch.cuda.Stream())

    def step(self,t,z,saved,j):
        use=int(j>=7)==self.phase
        mask=self.active if use else self.passive
        kind="R" if use and self.mode in ("raw","quad","order") else "L"
        src=keys(z,saved,self.q,kind)
        if use and self.mode=="order":
            src=src.index_select(1,self.order)
        if use and self.mode=="pad":
            src=torch.cat((src,src[:,:RIGHT-LEFT]),1)
        return asymmetric(t.network.encoder.layer[j],z,src,mask)

    def run(self,t,x,h,idx,rank):
        z,saved=contract(x,784,self.q)
        for j in range(3,11):
            z=self.step(t,z,saved,j)
        expanded=restore(z,[saved],self.q)
        result=x.new_empty((1,3136,384))
        result.index_copy_(1,idx,expanded[:,1:])
        return t.tap(torch.cat((expanded[:,:1],result),1),784)


def evaluate(p,job,cfg,pre,tap,stages,probe,checks):
    rows,h,rest,refs=data(cfg["pool"],p,cfg["fold"])
    meta=read(job,p+".json")
    items=rows+h+rest
    assert meta["observed"]==[v["id"] for v in items] and meta["refs"]==[v["id"] for v in refs]
    if probe:
        items=items[:28]
    rgb=[device_rgb(load_rgb(r)) for r in refs]
    pre.early.copy_(early_values(tap,rgb))
    support=[]
    raw={c:[] for c in stages}
    for i,pixels in enumerate(rgb):
        pre.exclude[i]=True
        rank=upload(pre,pixels)[-1]
        pre.exclude[i]=False
        support.append(rank.cpu().numpy().astype("<u2"))
        for c,stage in stages.items():
            raw[c].append(stage.program().clone())
    banks={c:PeakBank(torch.stack(v),784) for c,v in raw.items()}
    del raw
    tab=grid(784)
    records={c:[] for c in stages}
    model=head(cfg["fit"],p)
    with np.load(parent_file(cfg["source"],p+".npz")) as d:
        ranks=np.argsort(-d["aligned"][:len(items)],kind="stable",axis=1)
    for i,r in enumerate(items):
        expired()
        _,third,_,rank=upload(pre,device_rgb(load_rgb(r)))
        np.testing.assert_array_equal(ranks[i],rank.cpu().numpy())
        for c,stage in stages.items():
            if not probe and c[1] in CHECK and i not in (0,16):
                continue
            records[c].append(observe(stage.program(),third,banks[c],tab))
    support=np.stack(support)
    out={"support":support}
    with np.load(parent_file(job,p+".npz")) as orig:
        sel=slice(0,28) if probe else [0,16]
        for c in stages:
            k=name(c)
            s,ix,near,third=map(np.stack,zip(*records[c],strict=True))
            np.testing.assert_array_equal(s,near[:,:,4].astype(float).mean(1))
            if c[1] in CHECK:
                key=k.replace(".raw.",".physical.")
                np.testing.assert_array_equal(orig[key+".support"],support)
                for field,v in (("s",s),("ix",ix),("near",near),("third",third)):
                    np.testing.assert_array_equal(v,orig[key+"."+field][sel])
                a=orig[key+".s"][:16]
                pt=centers((near.astype(float)-a.mean())/a.std(),ix,third,56,model)
                np.testing.assert_array_equal(pt,orig[key+".point"][sel])
                checks.append(dict(product=p,key=k,n=len(s)))
            else:
                pt=centers((near.astype(float)-s[:16].mean())/s[:16].std(),ix,third,56,model)
            for key,v in dict(s=s,ix=ix,near=near,third=third,point=pt).items():
                out[k+"."+key]=v
        if probe:
            for q in (L,H):
                for i in (0,1):
                    for m,n in (("exact","pad"),("raw","quad")):
                        for field in ("s","ix","near","third","point"):
                            np.testing.assert_array_equal(out[name((q,m,i))+"."+field],out[name((q,n,i))+"."+field])
    np.savez_compressed(OUT/(p+".npz"),**out)
    save(p+".json",meta)
    print(p,len(items),len(stages),flush=True)


@torch.inference_mode()
def main():
    job=parents()[0]
    cfg=read(job)
    probe="probe" in sys.argv
    assert not cfg["probe"]
    prepare(784)
    t=Small(cfg["asset"])
    tap=Tap(t,3)
    pre=Prefix(t)
    modes=METHODS+CHECK+(PROBE if probe else ())
    specs=[(q,m,i) for q in (L,H) for m in modes for i in (0,1)]
    stages={c:Suffix(pre,c) for c in specs}
    checks=[]
    for p in P[:1] if probe else P:
        evaluate(p,job,cfg,pre,tap,stages,probe,checks)
    table("checks.csv",checks)
    save("summary.json",dict(job=job,fold=cfg["fold"],probe=probe,methods=modes,
        peak_mib=torch.cuda.max_memory_allocated()/2**20,check_count=sum(v["n"] for v in checks),
        note="Exact denotes FP16 differential shift. Order separates the four identical copies."))


if __name__=="__main__":
    main()
