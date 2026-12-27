"""DINO48a. Expand support for routing and global matching independently."""
from dataclasses import asdict
import sys
import numpy as np
import torch
import torch.nn.functional as F
from common import OUT,expired,parent_file,save
from contrast.score import P
from evidence.verify import groups
from fastpixels import device_rgb,prepare
from reexpand.core import apply,Layout
from reexpand.dense import centers,head
from reexpand.folds import data
from reexpand.propose import Tap
from reexpand.stage import Stage,Route
from roles.data import load_rgb
from scorecard import parents,read,table
from smalltower.encoder import Small
from smalltower.peaks import PeakBank
from smalltower.service import upload
from smalltower.stream import Program
from subpatch.online import grid

DESIGNS={**{"p"+str(k):Route(784,12,3,12,k,"phase") for k in (98,196,392)},
        "m11":Route(784,11,3,11,392,"mean"),"m12":Route(784,12,3,12,392,"mean")}
LEVELS=(8,32,64)


class Wider(Stage):
    def __init__(self,t,r,n):
        self.route=r
        self.size=n
        self.layout=Layout(r.design,t.device)
        self.early=torch.zeros((784,n*4,384),device=t.device)
        self.exclude=torch.zeros(n,dtype=torch.bool,device=t.device)
        self.bias=None
        assert r.begin==3 and r.stop==r.end and r.weight=="none" and n in LEVELS
        Program.__init__(self,t,784)

    def encode(self,pixels):
        t=self.tower
        r=self.route
        net=t.network
        x=apply(net,net.embeddings(t.normalize(pixels)),0,3)
        h=t.tap(x,784)
        q=F.normalize(h.float(),dim=-1)
        z=torch.bmm(q,self.early.transpose(1,2)).view(784,4,self.size,4)
        z.masked_fill_(self.exclude[None,None,:,None],-torch.inf)
        priority=(1-z.amax((2,3))).amax(1)
        fine,outer,phase=self.layout.indices(priority)
        c,frozen=self.layout.fold(x,fine,outer,phase)
        c=apply(net,c,3,r.end)
        x=self.layout.unfold(c,frozen,fine,outer)
        return t.tap(x,784),h,fine,priority


def members(pool,p,offset):
    rows,h,rest,refs=data(pool,p,0)
    allref=refs+rest
    assert offset in (0,32)
    return rows,h,allref[offset:]+allref[:offset]


def bank(prog,tap,images):
    n=prog.size
    z=torch.stack([upload(tap,v)[0].clone() for v in images[:n]])
    prog.early.copy_(z.permute(1,0,2,3).reshape(784,4*n,384))
    values=[];kept=[]
    for i,rgb in enumerate(images):
        expired()
        if i<n:
            prog.exclude[i]=True
        f,_,ix,_=upload(prog,rgb)
        values.append(f.clone())
        kept.append(ix.clone())
        if i<n:
            prog.exclude[i]=False
    assert not prog.exclude.any()
    return [PeakBank(torch.stack(values[i:i+8]),784,tile=0) for i in range(0,len(values),8)],torch.stack(kept)


def observe(z,h,banks,tab,levels):
    q=F.normalize(z.float().view(-1,384),dim=-1)
    best=None
    for i,b in enumerate(banks):
        d=b.whole(q)
        best=d if i==0 else torch.minimum(best,d)
        count=8*(i+1)
        if count not in levels:
            continue
        score,_,pair=b.choose(best,"far32")
        t=F.normalize(h.view(-1,384).index_select(0,tab[1].index_select(0,pair)).float(),dim=1).half()
        near=best[tab[1][tab[0][pair]]]
        yield count,(float(score),pair.cpu().numpy(),near.cpu().numpy(),t.cpu().numpy())


def extract(p,prog,tap,prior,offset,probe):
    cfg=read(prior)
    rows,h,refs=members(cfg["pool"],p,offset)
    items=rows+h
    if probe:
        items=items[:18]
    n=len(items)
    r=prog.route
    assert read(prior,p+".json")["refs"]==[v["id"] for v in refs[:8]]
    assert read(prior,p+".json")["ids"][:n]==[v["id"] for v in items]
    images=[device_rgb(load_rgb(v)) for v in refs]
    w=head(cfg["fit"],p)
    banks,kept=bank(prog,tap,images)
    n0=max(32,prog.size)
    # Hold the opposite 32 out for all cells of the 8/32 factorial.
    calibration=[] if n0==64 else refs[32:36 if probe else 64]
    tab=grid(784)
    rec={k:[] for k in LEVELS}
    selected=[];signal=[]
    for i,v in enumerate(items+calibration):
        expired()
        rgb=device_rgb(load_rgb(v)) if i<n else images[32+i-n]
        z,h3,ix,early=upload(prog,rgb)
        selected.append(ix.cpu().numpy().astype(np.uint16))
        signal.append(early.cpu().numpy())
        for key,raw in observe(z,h3,banks if i<n else banks[:4],tab,LEVELS):
            rec[key].append(raw)
    out=dict(support=kept.cpu().numpy().astype(np.uint16),selected=np.stack(selected),aligned=np.stack(signal))
    verified=0
    count=[]
    with np.load(parent_file(prior,p+".npz")) as f:
        if prog.size==8:
            np.testing.assert_array_equal(out["support"][:8],f[r.name+".support"])
            np.testing.assert_array_equal(out["aligned"][:n],f["aligned"][:n])
        for late in LEVELS:
            s,ix,near,t=map(np.stack,zip(*rec[late],strict=True))
            assert len(s)==n+(len(calibration) if late<=32 else 0)
            np.testing.assert_array_equal(s,near[:,:,4].astype(float).mean(1))
            pt=centers((near.astype(float)-s[:16].mean())/s[:16].std(),ix,t,56,w)
            for k,v in dict(s=s,ix=ix,point=pt,near=near,third=t).items():
                if late==prog.size==8:
                    np.testing.assert_array_equal(v[:n],f[r.name+"."+k][:n])
                    verified+=len(v[:n])
                out[str(late)+"."+k]=v
            count.append(dict(product=p,early=prog.size,late=late,queries=n,donors=len(s)-n,verified=verified if late==8 else 0))
    for k in LEVELS:
        assert np.isfinite(out[str(k)+".s"]).all()
    np.savez_compressed(OUT/(p+".npz"),**out)
    save(p+".json",dict(ids=[v["id"] for v in items],refs=[v["id"] for v in refs],donors=[v["id"] for v in calibration]))
    print(p,prog.size,n,verified,flush=True)
    return count


@torch.inference_mode()
def main():
    prior=parents()[0]
    cfg=read(prior)
    key=sys.argv[1]
    size=int(sys.argv[2]);offset=int(sys.argv[3])
    assert cfg["fold"]*8==offset and not cfg["probe"]
    assert offset in (0,32) and (size<64 or not offset)
    probe="probe" in sys.argv
    r=DESIGNS[key]
    prepare(784)
    t=Small(cfg["asset"])
    prog=Wider(t,r,size)
    tap=Tap(t,3)
    by=[v for p in (P[:1] if probe else P) for v in extract(p,prog,tap,prior,offset,probe)]
    table("by.csv",by)
    save("summary.json",dict(prior=prior,pool=cfg["pool"],asset=cfg["asset"],fit=cfg["fit"],route=asdict(r),key=key,
        size=size,levels=LEVELS,offset=offset,probe=probe,peak_mib=torch.cuda.max_memory_allocated()/2**20,
        checked=sum(v["verified"] for v in by),selection="Own entry masked inside early bank. Late min over groups of eight.",
        donor="Opposite half, only if both support sizes <=32. No R estimate with 64."))


if __name__=="__main__":
    main()
