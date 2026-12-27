"""DINO44a. Read representative tokens before restoring within-cell differences."""
from dataclasses import asdict
import sys
import numpy as np
import torch
import torch.nn.functional as F
from common import OUT,expired,save,parent_file
from contrast.score import P
from evidence.verify import groups
from fastpixels import device_rgb,prepare
from peakspace.peaks import select
from reexpand.core import apply
from reexpand.stage import Route,Stage,early_values
from reexpand.propose import Tap
from roles.data import load_rgb
from scorecard import parents,read,table
from smalltower.encoder import Small
from smalltower.peaks import raster
from smalltower.service import upload

# E restored, C actual compact representative, S one restored row at
# the original geometric phase, O the opposite geometric phase, D repeated C.
LOOKUPS=("EE","EC","CE","CC","ES","SE","SS","EO","OE","OO","ED","CD")
VIEWS=("raster","anchor","fine")


def route(k,d):
    assert k in (98,392) and d in (11,12)
    return Route(784,d,3,d,k,"phase" if k==98 else "mean")


class Compare(Stage):
    def encode(self,pixels):
        t=self.tower
        net=t.network
        r=self.route
        z=apply(net,net.embeddings(t.normalize(pixels)),0,3)
        third=t.tap(z,784)
        q=F.normalize(third.float(),dim=-1)
        d=torch.bmm(q,self.early.transpose(1,2)).view(784,4,8,4)
        d.masked_fill_(self.exclude[None,None,:,None],-torch.inf)
        score=(1-d.amax((2,3))).amax(1)
        fine,outer,phase=self.layout.indices(score)
        x,frozen=self.layout.fold(z,fine,outer,phase)
        x=apply(net,x,3,r.end)
        compact=net.layernorm(x)[0,1:]
        dense=self.layout.unfold(x,frozen,fine,outer)
        dense=t.tap(dense,784)
        solo=outer.gather(1,phase[:,None]).flatten()
        opposite=outer.gather(1,(3-phase)[:,None]).flatten()
        slots=torch.arange(len(compact),device=z.device)
        inverse=torch.empty(3136,device=z.device,dtype=torch.long)
        inverse.index_copy_(0,fine,slots[:len(fine)])
        inverse.index_copy_(0,outer.flatten(),slots[len(fine):].repeat_interleave(4))
        ix=torch.cat((fine,solo))
        opp=torch.cat((fine,opposite))
        # Convert dense grouped order to raster before gathering the compressed positions.
        dense_raster=dense.view(-1,384).index_select(0,self.layout.cells.flatten().argsort())
        return dense,compact,dense_raster.index_select(0,ix),dense_raster.index_select(0,opp),inverse,ix,opp,third


def bank(prog,refs):
    allx=[]
    for i,rgb in enumerate(refs):
        prog.exclude[i]=True
        out=upload(prog,rgb)
        allx.append([a.clone() for a in out[:7]])
        prog.exclude[i]=False
    e,c,s,o,inverse,ix,opp=map(torch.stack,zip(*allx,strict=True))
    er=e.permute(1,0,2,3).reshape(-1,384)
    d=torch.stack([x.index_select(0,j) for x,j in zip(c,inverse,strict=True)]).reshape(-1,384)
    keys={"E":er,"C":c,"S":s,"O":o,"D":d}
    return {k:F.normalize(x.float().reshape(-1,384),dim=1) for k,x in keys.items()},ix.cpu().numpy()


def targets(values,anchor,opposite,keep):
    # All distances for localization use the same map as before the score mask.
    masks=np.zeros((len(LOOKUPS),len(VIEWS),3136),bool)
    masks[:,0]=True
    for i,key in enumerate(LOOKUPS):
        ids=opposite if key[0]=="O" else anchor
        masks[i,1,ids]=True
        masks[i,2,ids[:4*keep]]=True
    filt=np.where(masks,values[:,None,:],-np.inf)
    peak=select(filt.reshape(-1,3136),56,"far32")
    assert np.isfinite(peak.score).all()
    ix=peak.positions.reshape(len(LOOKUPS),len(VIEWS),2)
    # far32 never permits both peaks from the same 2x2 cell at 784.
    cells=ix//112*28+ix%56//2
    assert (cells[:,:,0]!=cells[:,:,1]).all()
    return ix


def single(prog,keys,rgb):
    e,c,s,o,inv,ix,opp,h=upload(prog,rgb)
    q={k:F.normalize(v.float().reshape(-1,384),dim=1) for k,v in zip("ECSO",(e,c,s,o),strict=True)}
    fields=[]
    for a,b in LOOKUPS:
        dist=1-(q[a]@keys[b].T).amax(1)
        fields.append(raster(dist,56) if a=="E" else dist.index_select(0,inv))
    arr=torch.stack(fields).cpu().numpy()
    a,b=ix.cpu().numpy().astype(np.int32),opp.cpu().numpy().astype(np.int32)
    loc=targets(arr,a,b,prog.route.k)
    # B3 features are the original query tap even under response replication.
    j=torch.from_numpy(loc.reshape(-1)).to(h.device)
    ri=prog.layout.cells.flatten().argsort().index_select(0,j)
    # Keep the original two-query shape. Batched normalization of all
    # 72 rows can change one FP16 coordinate at a rounding boundary.
    z=h.view(-1,384).index_select(0,ri).float()
    t=torch.cat([F.normalize(entry,dim=1).half() for entry in z.split(2)])
    return arr,loc,t.view(len(LOOKUPS),len(VIEWS),2,384).cpu().numpy(),a,b


def compare(p,prog,tap,prior,probe):
    r=prog.route
    rows,h,g,refs=groups(p)
    items=(rows+h)[:22] if probe else rows+h
    ref=[device_rgb(load_rgb(v)) for v in refs]
    prog.early.copy_(early_values(tap,ref))
    keys,support=bank(prog,ref)
    obs=[]
    for v in items:
        expired()
        obs.append(single(prog,keys,device_rgb(load_rgb(v))))
    val,ix,t,a,b=map(np.stack,zip(*obs,strict=True))
    assert val.shape==(len(items),len(LOOKUPS),3136) and np.isfinite(val).all()
    cfg=read(prior,p+".json")
    assert cfg["ids"][:len(items)]==[v["id"] for v in items] and cfg["refs"]==[v["id"] for v in refs]
    with np.load(parent_file(prior,p+".npz")) as f:
        for k,x in (("field",val[:,0]),("ix",ix[:,0,0]),("third",t[:,0,0]),("kept",a[:,:4*r.k])):
            np.testing.assert_array_equal(x,f[r.name+"."+k][:len(items)])
        np.testing.assert_array_equal(support[:,:4*r.k],f[r.name+".refs"])
    np.testing.assert_array_equal(a[:,:4*r.k],b[:,:4*r.k])
    for option in (a,b):
        assert (np.diff(np.sort(option,axis=1),axis=1)>0).all()
    save(p+".json",dict(ids=cfg["ids"][:len(items)],refs=cfg["refs"]))
    np.savez_compressed(OUT/(p+".npz"),value=val,ix=ix,third=t,anchor=a,opposite=b,support=support)
    stats=[]
    for i,(who,target) in enumerate((("ED","EC"),("CD","CC"),("CC","SS"))):
        x,y=LOOKUPS.index(who),LOOKUPS.index(target)
        err=np.abs(val[:,x]-val[:,y])
        stats.append(dict(product=p,left=who,right=target,n=len(items),count=err.size,
          different=np.count_nonzero(err),worst=err.max(),peak_changed=(ix[:,x,0]!=ix[:,y,0]).any(1).sum()))
    print(p,len(items),max(v["worst"] for v in stats[:2]),flush=True)
    return stats


@torch.inference_mode()
def main():
    prior=parents()[0]
    k=int(sys.argv[1])
    b=int(sys.argv[2])
    probe="probe" in sys.argv
    r=route(k,b)
    cfg=read(prior)
    assert cfg["routes"][r.name]==asdict(r) and not cfg["probe"]
    asset=cfg["asset"]
    prepare(784)
    t=Small(asset)
    prog=Compare(t,r)
    tap=Tap(t,3)
    stats=[a for p in (P[:1] if probe else P) for a in compare(p,prog,tap,prior,probe)]
    table("repeated.csv",stats)
    save("summary.json",dict(asset=asset,prior=prior,fit=cfg["fit"],route=asdict(r),probe=probe,
        lookups=LOOKUPS,views=VIEWS,positions=r.depth_cost,attention_pairs=r.attention_cost,
        compact=784+3*k,full=3136,peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    main()
