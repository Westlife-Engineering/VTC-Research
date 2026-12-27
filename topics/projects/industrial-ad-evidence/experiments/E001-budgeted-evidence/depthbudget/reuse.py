"""D36h. Rank the last verified candidates on a current B11 intermediate state."""
import json,sys
import numpy as np
import torch
import torch.nn.functional as F
from accelerated.bench import timed
from common import OUT,expired,save,parent_file,sha
from contrast.score import P
from depthbudget.cache import Hold
from depthbudget.design import Arm,data
from depthbudget.serve import Graph,Pipeline
from evidence.verify import groups
from fastpixels import device_rgb,prepare
from reviewpath.cpu import Review
from roles.data import load_rgb
from scorecard import parents,read
from smalltower.bounds import MARGIN
from smalltower.encoder import Small
from smalltower.peaks import PeakBank
from smalltower.stream import request,cycle
from timing import observe

ARMS=("fixed11","fixed12","blank12","local11","full11","full12","reuse11","reuse12","short12")
VIEWS={d:Arm(784,d,"far32") for d in (11,12)}
B11=VIEWS[11].first
B12=VIEWS[12].first


class Keep(PeakBank):
    # Same stop rule as PeakBank. Expose only the last verified prefix.
    def complete(self,x,readout,limits=(64,256)):
        q=F.normalize(x.float().view(-1,384),dim=-1)
        u=self.bound(q,self.step)
        work=0
        for rd,k in enumerate(limits,1):
            upper,idx=u.topk(k+1)
            rows=idx[:k]
            values=self.whole(q.index_select(0,rows))
            trial=torch.full_like(u,-1.)
            trial.index_copy_(0,rows,values)
            z,second,pair=self.choose(trial,readout)
            work+=k
            if bool(second>upper[-1]+MARGIN):
                self.rows=rows
                self.values=values
                return z,pair,work,rd
        self.rows=self.index
        self.values=self.whole(q)
        z,_,pair=self.choose(self.values,readout)
        return z,pair,work+len(q),3


class Service(Pipeline):
    def start(self,hold):
        self.hold=hold
        # Add no second copy of the B12 bank.
        optimized=Keep.__new__(Keep)
        optimized.__dict__.update(self.banks[784,12].__dict__)
        self.keep=optimized
        self.base=self.banks[784,12]

    def select(self,short):
        saved=self.keep
        return (saved.rows.index_select(0,saved.values.topk(16).indices) if short else saved.rows)

    def rerank(self,short):
        bank=self.banks[784,11]
        rows=self.select(short)
        ix=bank.reverse.index_select(0,rows)
        raw=self.hold.graph.out[2][0,1:].index_select(0,ix)
        h=self.hold.tower.network.layernorm(raw)
        d=bank.whole(F.normalize(h.float(),dim=-1))
        field=d.new_full((56*56,),-1.)
        field.index_copy_(0,rows,d)
        score,_,peaks=bank.choose(field,"far32")
        z,i,j=torch.cat([score[None],peaks.double()]).cpu().tolist()
        return dict(ix=[int(i),int(j)],raw=z,work=len(rows),rd=1)

    def serve_one(self,img,arm):
        rgb=device_rgb(img)
        reuse=arm.startswith(("reuse","short"))
        self.banks[784,12]=self.keep if reuse else self.base
        top=11 if arm=="fixed11" else 12
        tag=VIEWS[top].first
        prog=self.graphs[784,top] if arm.startswith("fixed") else self.hold
        third,h=prog.run(rgb)
        first=self.read(h,tag)
        t=self.cuts[VIEWS[top].name]
        flag=bool(first["z"]>t)
        center=shape=pixels=second=None
        ix=first["ix"]
        if flag:
            if arm.startswith("full"):
                early=self.hold.norm()
                second=self.read(early,B11)
                ix=second["ix"]
            elif reuse:
                second=self.rerank(arm=="short12")
                ix=second["ix"]
            if arm in ("local11","full11","reuse11"):
                tag=B11
                h=early if arm=="full11" else self.hold.norm()
            center,shape,pixels=self.display(tag,ix,third,h)
        return dict(first=first,second=second,flag=flag,cut=float(t),center=center,shape=shape),pixels

    def collect(self,img):
        # Post-run verification only. Rebuild the last active prefix and provide
        # B3 outputs for independent CPU replay even on unalerted workpieces.
        third,h=self.hold.run(device_rgb(img))
        self.banks[784,12]=self.keep
        self.read(h,B12)
        keep=self.keep
        early=self.hold.norm()
        self.read(early,B11)
        coords={}
        for op in ("reuse","short"):
            coords[op]=self.rerank(op=="short")["ix"]
        return dict(rows=keep.rows.cpu().numpy(),values=keep.values.cpu().numpy(),
                    subset=self.select(True).cpu().numpy(),**coords),third


def observe_one(p,job,graphs,hold,review,pilot,log):
    ids,raw,pair,where=data(p,job)
    rows,_,_,refs=groups(p)
    assert [r["id"] for r in rows]==ids
    dev=rows[16:36] if pilot else rows[16:]
    images=[load_rgb(r) for r in dev]
    with np.load(parent_file(read(read(job)["job"])["fit"],p+".models.npz")) as f:
        head=f["VH.weight"],f["VH.bias"]
    keys=[device_rgb(load_rgb(r)) for r in refs]
    fit=[device_rgb(load_rgb(r)) for r in rows[:16]]
    engine,build=timed(lambda:Service({a.name:a for a in VIEWS.values()},graphs,review,keys,head))
    engine.start(hold)
    train,setup=timed(lambda:engine.setup(fit))
    for k,v in train.items():
        np.testing.assert_allclose(raw[k][:16],v,atol=3.e-6,rtol=0)
    del keys,fit
    base=torch.cuda.memory_allocated()/2**20
    save(p+".json",dict(ids=ids,refs=[r["id"] for r in refs],bank=build,setup=setup,train=train,base=base))
    seen={};count=0
    for phase,order,idx in cycle(dev,ARMS,p):
        for arm in order:
            for i in idx:
                expired()
                (v,arr),stats=request(lambda img:engine.serve_one(img,arm),images[i])
                tag=B11 if arm=="fixed11" else B12
                yes=raw[tag][i+16]>max(raw[tag][:16])
                assert v["flag"]==yes and v["first"]["ix"]==pair[tag][i+16].tolist()
                assert abs(v["first"]["raw"]-raw[tag][i+16])<3.e-6
                if yes and arm.startswith("full"):
                    assert v["second"]["ix"]==pair[B11][i+16].tolist()
                if yes and arm in ("fixed11","fixed12","blank12","full11"):
                    assert v["center"]==where[B11 if arm=="full11" else tag][i].tolist()
                assert (arr is not None)==yes
                v["sha"]=sha(arr.tobytes()) if yes else None
                assert seen.setdefault((i,arm),v)==v
                print(json.dumps(dict(product=p,phase=phase,arm=arm,id=dev[i]["id"],index=i,**stats,
                     above_mib=stats["peak_mib"]-base,**v),allow_nan=False),file=log)
                count+=1
            log.flush()
        print(p,phase,count,flush=True)
    out={}
    for i,img in enumerate(images):
        expired()
        capture,third=engine.collect(img)
        for key in ("reuse","short"):
            if seen[i,key+"12"]["flag"]:
                assert capture[key]==seen[i,key+"12"]["second"]["ix"]
        sites=np.array([pair[B11][16+i],pair[B12][16+i],capture["reuse"],capture["short"]])
        j=engine.lookups[784][1][torch.tensor(sites,device="cuda")]
        feats=F.normalize(third.view(-1,384)[j].float(),dim=-1).half().cpu().numpy()
        for k,v in dict(**capture,sites=sites,features=feats).items():
            out[str(i)+"."+k]=v
    np.savez(OUT/(p+".npz"),**out)
    return count


@torch.inference_mode()
def main():
    asset,job=parents()[:2]
    pilot="pilot" in sys.argv
    review=Review()
    with observe(),(OUT/"latency.jsonl").open("x") as log:
        t,load=timed(lambda:Small(asset))
        _,prep=timed(lambda:prepare((784,)))
        graphs,make=timed(lambda:{(784,d):Graph(t,784,d,False) for d in VIEWS})
        hold,extra=timed(lambda:Hold(t,11))
        n=sum(observe_one(p,job,graphs,hold,review,pilot,log) for p in (P[:1] if pilot else P))
    assert n==len(ARMS)*(50 if pilot else 1072)
    save("summary.json",dict(source=job,asset=asset,pilot=pilot,arms=ARMS,checks=n,load=load,
                             prep=prep,graphs=make,hold=extra,review=review.meta))

if __name__=="__main__":
    main()
