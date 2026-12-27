"""DINO12a. Full and spatially bounded separated peaks, checked at both IDs."""
import sys
import numpy as np
import torch
from common import expired,save
from contrast.score import P
from evidence.verify import groups
from fastpixels import prepare,device_rgb
from peakspace.peaks import select
from roles.data import load_rgb
from scorecard import parents,read,table
from smalltower.encoder import Small
from smalltower.peaks import PeakBank
from smalltower.score import load
from smalltower.service import upload
from smalltower.stream import Program

DEPTHS=(9,11,12)
MODES=("g2","far32")


class Several(Program):
    def __init__(self,tower,side,taps=DEPTHS):
        self.taps=taps
        super().__init__(tower,side)

    def encode(self,a):
        taps=self.tower.forward(self.tower.normalize(a),self.side,self.taps)
        return tuple(taps[k] for k in self.taps)


def stores(program,refs):
    temp=[]
    for rgb in refs:
        temp.append(tuple(t.clone() for t in upload(program,rgb)))
    return {j:PeakBank(torch.stack(images),program.side) for j,images in zip(program.taps,zip(*temp,strict=True),strict=True)}


def refs_scores(curve,p,side):
    ref=read(curve)["index"][p][str(side)]
    cfg=read(ref,"design.json")
    assert cfg["ids"]==read(curve,p+".json")["ids"]
    g=side//28
    m=load(ref,"half",side)[:,:,cfg["support"].index("global")]
    d=m.reshape(len(m),len(cfg["taps"]),g,g,2,2).transpose(0,1,2,4,3,5).reshape(len(m),len(cfg["taps"]),-1)
    return {(j,k):select(d[:,cfg["taps"].index(j)],2*g,k) for j in DEPTHS for k in MODES}


@torch.inference_mode()
def main():
    asset,curve,pixels,spatial=parents()[:4]
    assert read(pixels)["byte_count"]>0
    assert read(spatial)["d4"] and read(read(spatial)["d4"])["curves"]==curve
    side=int(sys.argv[1])
    prepare(side)
    tower=Small(asset)
    prog=Several(tower,side)
    reports=[];allrows=[]
    for p in P:
        rows,h,g,ref=groups(p)
        ids=read(curve,p+".json")["ids"]
        assert ids==[r["id"] for r in rows+h]
        expected=refs_scores(curve,p,side)
        banks=stores(prog,[device_rgb(load_rgb(r)) for r in ref])
        values={(j,k):[] for j in DEPTHS for k in MODES}
        for i,item in enumerate(rows+h):
            expired()
            features=upload(prog,device_rgb(load_rgb(item)))
            for j,x in zip(DEPTHS,features,strict=True):
                for k in MODES:
                    ref=expected[j,k]
                    z,pair,q,n=banks[j].complete(x,k)
                    err=abs(float(z)-float(ref.score[i]))
                    different=not np.array_equal(pair.cpu().numpy(),ref.positions[i])
                    assert err<3.e-6,(side,i,j,k,err)
                    values[j,k].append(float(z))
                    allrows.append(dict(product=p,id=ids[i],depth=j,mode=k,role=item["role"],
                        score=float(z),err=err,position=int(different),first=int(pair[0]),second=int(pair[1]),
                        truth1=int(ref.positions[i,0]),truth2=int(ref.positions[i,1]),rounds=n,work=q))
            if i%100==0:
                print(p,side,i,len(rows+h),flush=True)
        for (j,k),v in values.items():
            truth=expected[j,k].score
            cur=[r for r in allrows if (r["product"],r["depth"],r["mode"])==(p,j,k)]
            reports.append(dict(product=p,side=side,depth=j,mode=k,n=len(v),
                position=sum(r["position"] for r in cur),error=max(r["err"] for r in cur),
                alerts=int(np.sum((np.asarray(v)>max(v[:16]))!=(truth>max(truth[:16])))),
                dev_mean=np.mean([r["work"] for r in cur if r["role"]=="dev"]),
                late=sum(r["rounds"]>1 for r in cur if r["role"]=="dev")))
    table("product.csv",reports)
    table("all.csv",allrows)
    save("summary.json",dict(side=side,curve=curve,pixels=pixels,asset=asset,spatial=spatial,
       taps=DEPTHS,modes=MODES,n=len(allrows),max_error=max(r["error"] for r in reports),
       locations=sum(r["position"] for r in reports),flips=sum(r["alerts"] for r in reports),
       peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    main()
