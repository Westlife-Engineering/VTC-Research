"""DINO59b. Exhaustive 7 x 7 sub-lattice masks on the *last* nearest-neighbor problem."""
import sys
import numpy as np
import torch
import torch.nn.functional as F
from common import OUT,expired,parent_file,save
from contrast.score import P
from evidence.verify import groups
from fastpixels import device_rgb,prepare
from lattice.phase import ARMS,PHASES,keep
from nativerange.dense import TARGET
from peakspace.peaks import select
from reexpand.stage import Route,build,programs
from roles.data import load_rgb
from scorecard import parents,read
from smalltower.encoder import Small
from smalltower.peaks import raster
from smalltower.service import upload
from subpatch.online import neighborhoods

BLOCK=49
N=56
COUNT=N*N
MODES=("query","key","joint","shift")
SHIFT=[((y+3)%7)*7+(x+3)%7 for y,x in PHASES]


class Matrix:
    def __init__(self):
        self.perm=raster(torch.arange(COUNT,device="cuda"),N)
        self.keep=np.stack([keep(*phase) for phase in PHASES])
        layout=self.keep.reshape(BLOCK,8,7,8,7)[:,0,:,0,:]
        eligible=np.stack([np.flatnonzero(x) for x in layout])
        assert eligible.shape==(BLOCK,36)
        yy,xx=np.divmod(np.arange(COUNT),N)
        np.testing.assert_array_equal(self.keep,layout[:,yy%7,xx%7])
        self.indices=torch.as_tensor(eligible,device="cuda")
        self.near=neighborhoods(N)
        shift=np.array(SHIFT)
        self.q=np.concatenate([np.ones((1,COUNT),bool),self.keep,np.ones_like(self.keep),self.keep,self.keep])
        k=np.arange(BLOCK)+1
        self.b=np.concatenate([np.zeros(BLOCK+1,int),k,k,k[shift]])
        assert len(self.q)==len(self.b)==1+BLOCK*len(MODES)

    def distances(self,bank,z,check):
        q=F.normalize(z.float().view(-1,384),dim=-1)
        sim=q@bank.keys.T
        assert sim.shape==(COUNT,8*COUNT)
        all_map=(1-sim.amax(1)).index_select(0,self.perm)
        grid=sim.view(COUNT,COUNT//4,8,4).amax(2).reshape(COUNT,COUNT).index_select(1,self.perm)
        scores=grid.view(COUNT,8,7,8,7).amax((1,3)).reshape(COUNT,49)
        vals=(1-scores[:,self.indices].amax(2)).T.index_select(1,self.perm)
        assert (vals>=all_map[None]).all()
        if check:
            for i in (0,24,48):
                ok=torch.tensor(self.keep[i],device="cuda")
                merged=ok[self.perm.argsort()].view(-1,1,4).expand(-1,8,-1).reshape(-1)
                assert int(merged.sum())==8*48*48
                reference=1-sim[:,merged].amax(1)
                assert torch.equal(vals[i],reference.index_select(0,self.perm))
        return torch.cat([all_map[None],vals]).cpu().numpy()

    def derive(self,bank,z,h3,check):
        fields=self.distances(bank,z,check)
        allowed=np.where(self.q,fields[self.b],-np.inf)
        peak=select(allowed,N,"far32")
        ix=peak.positions
        near=fields[self.b[:,None,None],self.near[ix]]
        np.testing.assert_array_equal(near[:,:,4].astype(float).mean(1),peak.score)
        pairs,inv=np.unique(ix,return_inverse=True,axis=0)
        pos=self.perm[torch.as_tensor(pairs,device="cuda")]
        h=h3.view(COUNT,384)
        third=torch.stack([F.normalize(h.index_select(0,pp).float(),dim=1).half() for pp in pos]).cpu().numpy()
        return fields[0],dict(near=near,score=peak.score,ix=ix.astype(np.int16),weights=inv.reshape(-1)),third


def process(p,arm,r,taps,stages,job,before,matrix):
    rows,h,_,refs=groups(p)
    meta=read(job,p+".json")
    ids=[v["id"] for v in rows+h]
    assert ids==meta["ids"]==read(before,p+".json")["ids"] and meta["refs"]==[v["id"] for v in refs]
    bank,refkeep=build(stages,taps,[device_rgb(load_rgb(v)) for v in refs])[r]
    collections={};values=[];offset=0
    with np.load(parent_file(job,p+".npz")) as source:
        old={k:source[r.name+"."+k] for k in ("refs","kept","field","score","ix","near","third")}
    np.testing.assert_array_equal(old["refs"],refkeep.cpu().numpy())
    for j,row in enumerate(rows+h):
        expired()
        z,t,fine=upload(stages[r],device_rgb(load_rgb(row)))
        dense,pack,third=matrix.derive(bank,z,t,j in (0,16,len(rows)-1))
        np.testing.assert_array_equal(old["kept"][j],fine.cpu().numpy())
        np.testing.assert_array_equal(old["field"][j],dense)
        np.testing.assert_array_equal(old["third"][j],third[pack["weights"][0]])
        pack["weights"]+=offset
        offset+=len(third)
        for k,v in pack.items():
            collections.setdefault(k,[]).append(v)
        values.append(third)
    out={k:np.stack(v,axis=1) for k,v in collections.items()}
    for k in ("score","ix","near"):
        np.testing.assert_array_equal(old[k],out[k][0])
    with np.load(parent_file(before,p+".npz")) as f:
        for k in ("score","ix"):
            np.testing.assert_array_equal(f[arm+"."+k],out[k][:BLOCK+1])
    out["third"]=np.concatenate(values)
    np.savez_compressed(OUT/(p+".npz"),**out)
    save(p+".json",meta)
    print(p,len(ids),offset,flush=True)
    return len(ids)


@torch.inference_mode()
def main():
    before=parents()[0]
    arm=sys.argv[1]
    r={"native":Route(784,11),"compressed":TARGET}[arm]
    assert ARMS[arm]==r.name
    job=read(before)["sources"][int(arm=="compressed")]
    cfg=read(job)
    prepare(784)
    tower=Small(cfg["asset"])
    stages,taps=programs(tower,[r])
    matrix=Matrix()
    items=sum(process(p,arm,r,taps,stages,job,before,matrix) for p in P)
    assert items==774
    save("summary.json",dict(before=before,job=job,arm=arm,asset=cfg["asset"],fit=cfg["fit"],
       items=items,phases=PHASES,modes=MODES,shift=SHIFT,peak_mib=torch.cuda.max_memory_allocated()/2**20,
       order="Full, query restricted, keys restricted, both same phase, both with key shifted. Each block 49 phases."))

if __name__=="__main__":
    main()
