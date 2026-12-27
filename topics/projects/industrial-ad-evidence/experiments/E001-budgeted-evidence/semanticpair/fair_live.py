"""C17d. B1 paired RGB execution. Changing a fixed high point incurs an actual lookup."""
import json,sys
import numpy as np
import torch
import torch.nn.functional as F
from common import OUT,expired,parent_file,save
from accelerated.bench import timed
from evidence.verify import groups
from fastpixels import prepare,device_rgb
from roles.data import load_rgb
from scorecard import read,parents
from smalltower.encoder import Small
from smalltower.stream import cycle,request
from smalltower.check_peaks import Several
from smalltower.peaks import raster
from smalltower.service import upload
from subpatch.service import Geometric,Early,models,labels
from subpatch.online import SIZES,actual,expected,local,DELTA
from semanticpair.fair_position import FIX,P
from mapfusion.subpixel import SUB
from semanticpair.review_live import Local
from timing import observe

ARMS=tuple(f"{k}.{m}.all" for k in FIX for m in
           (("old","mix") if k==FIX[0] else ("old","ray","top","mix") if k==FIX[2] else ("old","ray")))+(
               "need.old.early","need.top.early","need.mix.early","wide.old.early")


def target(arm,i,ref,sites):
    name,method,_=arm.split(".")
    base=name if name in FIX else ("shape50.positive" if name=="wide" and sites["280b12.far"][i] else "shape50.need")
    alarm,call,side,pair,_=expected(ref,base+".alert",i+16)
    tag=name if name in FIX else ("shape50" if call else FIX[0])
    far=sites[tag+".far"][i]
    use="old" if not alarm or call else method
    if use=="mix":
        use="ray" if far else "top"
    if use=="ray" and not far:
        use="old"
    loc=sites[tag+"."+use][i].tolist() if alarm else None
    return base,(alarm,call,side,pair,loc),use


class Fair(Local):
    def fixed(self,rgb,k,correct,alert_only):
        assert correct and alert_only
        side=int(k[:3])
        n=side//14
        bank=self.banks[side]
        rule="far32" if k.endswith("f") else "g2"
        h,=upload(self.programs[side],rgb)
        if bank.step:
            score,ix,work,rounds=bank.complete(h,rule)
        else:
            q=F.normalize(h.float().view(-1,384),dim=-1)
            d=bank.whole(q)
            score,_,ix=bank.choose(d,rule)
            work,rounds=n*n,1
        value,a,b=torch.cat([score[None],ix.double()]).cpu().tolist()
        a,b=int(a),int(b)
        t=self.fixedcut[k]
        extra=0
        center=None
        if value>t:
            tab,perm=self.lookups[side]
            if bank.step:
                q=F.normalize(h.float().view(-1,384),dim=-1)
                near,_=local(bank,q,ix,self.lookups[side])
                extra=18
            else:
                field=raster(d,n)
                near=field[tab.index_select(0,ix)]
            mu,sd=self.norm[k]
            z=(near.cpu().numpy().astype(float)-mu)/sd
            far=((a//n-b//n)**2+(a%n-b%n)**2)*1024**2>(100*n)**2
            if self.key=="mix":
                self.used="ray" if far else "top"
            elif self.key=="top" or (self.key=="ray" and far):
                self.used=self.key
            if self.used=="old":
                center=Geometric.locate(self,[a,b],n,z)
            else:
                v=DELTA+np.array(divmod(a,n))
                valid=np.flatnonzero(np.all((v>=0)&(v<n),axis=1)&np.any(DELTA,axis=1))
                j=valid[z[0,valid].argmax()]
                if self.used=="ray":
                    old=Geometric.locate(self,[a,b],n,z)
                    self.reads+=2
                    diff=np.array(divmod(old[0],n*SUB))%SUB-SUB//2
                    if np.any(diff):
                        dirs=DELTA[valid]
                        j=valid[((dirs/np.linalg.norm(dirs,axis=1,keepdims=True))@diff).argmax()]
                other=int(v[j,0]*n+v[j,1])
                self.new=other
                ids=tab[other]
                if bank.step:
                    end=bank.whole(q.index_select(0,perm.index_select(0,ids)))
                    self.paid=9
                else:
                    end=field.index_select(0,ids)
                tail=(end.cpu().numpy().astype(float)-mu)/sd
                center=Geometric.locate(self,[a,other],n,np.stack((z[0],tail)))
                self.reads+=2
                if self.used=="ray":
                    assert center[0]==old[0]
        return dict(score=value,cut=t,flag=value>t,side=side,called=False,ix=[a,b],center=center,
                    work=work,rounds=rounds,extra=extra)

    def run(self,image,arm):
        name,how,_=arm.split(".")
        if name not in FIX:
            code=how if how!="old" else "shape50."+name
            return dict(**super().run(image,code),paid=0)
        self.key=how
        self.used="old"
        self.new=None
        self.reads=0
        self.paid=0
        v=self.call(image,name+".VH")
        return dict(**v,method=self.used,neighbor=self.new,paid=self.paid,
                    site_reads=self.reads or 2*int(v["flag"]),added_neighborhood=9*int(self.new is not None))

def measure(p,job,cheap,programs,frozen,log,pilot):
    rows,h,g,refs=groups(p)
    assert [r["id"] for r in rows+h]==read(job,p+".json")["ids"]
    ref,loc=labels(job,cheap,p)
    with np.load(parent_file(frozen,p+".npz")) as f:
        sites={k:f[k] for k in f}
        assert sites["ids"].tolist()==[r["id"] for r in rows[16:]]
    images=[device_rgb(load_rgb(r)) for r in refs]
    train=[device_rgb(load_rgb(r)) for r in rows[:16]]
    par=models(read(job)["fit"],cheap,p)
    engine,load=timed(lambda:Fair(programs,images,par))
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
                v,stats=request(lambda im:engine.run(im,arm),ims[i])
                _,truth,method=target(arm,i,ref,sites)
                assert actual(v)==truth and v["method"]==method,(p,i,arm,truth,v)
                assert seen.setdefault((i,arm),v)==v
                print(json.dumps(dict(**v,**stats,arm=arm,phase=phase,index=i,id=dev[i]["id"],product=p,
                         above_mib=stats["peak_mib"]-base),allow_nan=False),file=log)
                count+=1
            log.flush()
        print(p,phase,count,flush=True)
    return count


@torch.inference_mode()
def main():
    asset,job,cheap,frozen=parents()[:4]
    assert read(job)["fit"]==read(cheap)["fit"]
    assert read(frozen)["job"]==job
    pilot="pilot" in sys.argv
    with observe(),(OUT/"latency.jsonl").open("x") as log:
        model,t=timed(lambda:Small(asset))
        _,px=timed(lambda:prepare(SIZES))
        programs={False:{},True:{}}
        setup={}
        for early in (False,True):
            for side in SIZES:
                programs[early][side],setup[str((early,side))]=timed(lambda:Early(model,side) if early else Several(model,side,(12,)))
        checks=sum(measure(p,job,cheap,programs,frozen,log,pilot) for p in (P[:1] if pilot else P))
    assert checks==(50 if pilot else 1072)*len(ARMS)
    save("summary.json",dict(job=job,cheap=cheap,frozen=frozen,asset=asset,model=t,px=px,setup=setup,
         pilot=pilot,arms=ARMS,checks=checks,n=20 if pilot else 506,boundary="Current decoded RGB to alarm, two decision peaks and two optional 15x display centers."))
if __name__=="__main__":
    main()
