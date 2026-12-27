"""C16e. Keep decision peaks. Choose a neighboring display point at a real early alarm."""
import sys,json
import numpy as np
import torch
from common import OUT,expired,parent_file,read_jsonl,save
from accelerated.bench import timed
from evidence.verify import groups
from fastpixels import prepare,device_rgb
from roles.data import load_rgb
from scorecard import read,parents
from smalltower.encoder import Small
from smalltower.stream import cycle,request
from smalltower.check_peaks import Several
from smalltower.peaks import raster
from subpatch.service import Geometric,Early,models,labels,desired
from subpatch.online import SIZES,FIXED,actual,widen
from semanticpair.score_box import P
from timing import observe

LOCAL=("ray","top","mix","rayall","away")
ARMS=("280b12","588b12","588b12f","shape50.need","shape50.wide","shape50.positive",*LOCAL)


def strategy(arm,far):
    if arm=="mix":
        return "ray" if far else "top"
    if arm=="rayall":
        return "ray"
    if arm=="top" or (far and arm in ("ray","away")):
        return arm
    return "old"


def change_expected(arm,r,ref,loc,j):
    base=arm if arm not in LOCAL else "shape50.need"
    if base=="shape50.wide":
        base="shape50.positive" if r and r["far"] else "shape50.need"
    alarm,call,side,pair,position=desired(base+".VH",j,ref,loc)
    method=strategy(arm,r["far"]) if r else "old"
    if method!="old":
        assert alarm and not call and side==280
        position=[r["first"],r["options"][method+".vh"]]
    return (alarm,call,side,pair,position),method


class Local(Geometric):
    def begin(self,rgb):
        x,ix,d=super().begin(rgb)
        self.low_dist=d
        return x,ix,d

    def locate(self,ix,n,z):
        if n!=20 or self.key not in LOCAL:
            return super().locate(ix,n,z)
        how=strategy(self.key,widen("wide",ix))
        self.used=how
        if how=="old":
            return super().locate(ix,n,z)
        a=ix[0]
        # Image boundaries use distinct adjacent sites. Keep zero directions
        # and angular ties deterministic, as in review_local.choices.
        adj,index,dirn=self.neighbors[a]
        i=int(z[0,index].argmax())
        first=None
        if how in ("ray","away"):
            first=super().locate(ix,n,z)[0]
            self.reads+=2
            offset=np.array(divmod(first,300))%15-7
            if np.any(offset):
                i=int((dirn@offset).argmax())
            if how=="away":
                i=int((dirn@dirn[i]).argmin())
        b=int(adj[i])
        self.new=b
        ids=self.lookups[280][0][b]
        second=raster(self.low_dist,20).index_select(0,ids)
        tail=self.normalize(second,280).cpu().numpy()
        self.reads+=2
        out=super().locate([a,b],n,np.stack([z[0],tail]))
        assert first is None or first==out[0]
        return out

    def __init__(self,programs,refs,params):
        super().__init__(programs,refs,params)
        self.neighbors=[]
        for j,tab in enumerate(self.lookups[280][0].cpu().numpy()):
            ids,k=np.unique(tab,return_index=True)
            rows=ids[ids!=j]
            off=np.stack(np.divmod(rows,20),axis=1)-np.array(divmod(j,20))
            self.neighbors.append((rows,k[ids!=j],off/np.linalg.norm(off,axis=1)[:,None]))

    def run(self,im,key):
        self.key=key
        self.used="old"
        self.new=None
        self.reads=0
        method=key if key not in LOCAL else "shape50.need"
        v=super().call(im,method+".VH")
        return dict(**v,method=self.used,neighbor=self.new,
                    site_reads=self.reads or 2*int(v["flag"]),added_neighborhood=9*int(self.new is not None))


def measure(p,job,cheap,programs,old,log,pilot):
    rows,h,g,refs=groups(p)
    assert [r["id"] for r in rows+h]==read(job,p+".json")["ids"]
    ref,loc=labels(job,cheap,p)
    images=[device_rgb(load_rgb(r)) for r in refs]
    train=[device_rgb(load_rgb(r)) for r in rows[:16]]
    par=models(read(job)["fit"],cheap,p)
    engine,load=timed(lambda:Local(programs,images,par))
    setup,fit=timed(lambda:engine.fit_all(train))
    del train,images
    # Cover a few actual wide cases even in the pilot.
    dev=rows[16:36] if pilot else rows[16:]
    ims=list(map(load_rgb,dev))
    base=torch.cuda.memory_allocated()/2**20
    save(p+".json",dict(build=load,fit=fit,setup=setup,ids=[r["id"] for r in dev],
         train=[r["id"] for r in rows[:16]],refs=[r["id"] for r in refs],resident_mib=base))
    seen={};count=0
    for phase,keys,indices in cycle(dev,ARMS,p):
        for arm in keys:
            for i in indices:
                expired()
                uid=dev[i]["id"]
                v,stats=request(lambda im:engine.run(im,arm),ims[i])
                truth,method=change_expected(arm,old.get(uid),ref,loc,i+16)
                assert actual(v)==truth and v["method"]==method,(p,i,arm,truth,v)
                assert seen.setdefault((i,arm),v)==v
                print(json.dumps(dict(**v,**stats,arm=arm,phase=phase,index=i,id=uid,product=p,
                         above_mib=stats["peak_mib"]-base),allow_nan=False),file=log)
                count+=1
            log.flush()
        print(p,phase,count,flush=True)
    return count


@torch.inference_mode()
def main():
    asset,job,cheap,frozen=parents()[:4]
    assert read(job)["fit"]==read(cheap)["fit"]
    old={r["id"]:r for r in read_jsonl(parent_file(frozen,"local.jsonl"))}
    assert len(old)==168
    pilot="pilot" in sys.argv
    with observe(),(OUT/"latency.jsonl").open("x") as log:
        model,t=timed(lambda:Small(asset))
        _,px=timed(lambda:prepare(SIZES))
        programs={False:{},True:{}}
        setup={}
        for early in (False,True):
            for side in SIZES:
                programs[early][side],setup[str((early,side))]=timed(lambda:Early(model,side) if early else Several(model,side,(12,)))
        checks=sum(measure(p,job,cheap,programs,old,log,pilot) for p in (P[:1] if pilot else P))
    assert checks==(50 if pilot else 1072)*len(ARMS)
    save("summary.json",dict(job=job,cheap=cheap,frozen=frozen,asset=asset,model=t,px=px,setup=setup,
         pilot=pilot,arms=ARMS,checks=checks,n=20 if pilot else 506,boundary="Current decoded RGB to alarm, two decision peaks and two optional 15x display centers."))
if __name__=="__main__":
    main()
