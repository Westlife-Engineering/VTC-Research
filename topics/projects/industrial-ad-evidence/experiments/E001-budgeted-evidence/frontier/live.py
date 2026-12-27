"""DINO27c. Matched single-item controls. Only alarmed items return coordinates.

Each timing group includes 18 fixed sides, repeated anchors, all four
dual-view controls and the same four adaptive methods. No arithmetic
cost is transferred across cards.
"""
import json,sys
import numpy as np
import torch
import torch.nn.functional as F
from accelerated.bench import timed
from common import OUT,expired,parent_file,save
from contrast.score import P
from evidence.verify import groups
from fastpixels import device_rgb,prepare
from fastpixels.probe import runtime
from frontier.grid import TILE
from frontier.quality import SIZES,FAMILIES,controls,view
from mapfusion.subpixel import SUB
from roles.data import load_rgb
from scorecard import read,parents
from smalltower.check_peaks import Several
from smalltower.encoder import Small
from smalltower.peaks import PeakBank,raster
from smalltower.service import TILES,upload
from smalltower.stream import cycle,request
from smalltower.views import views,View
from subpatch.online import System,grid,local,center,actual,expected
from timing import observe

ADAPTIVE=("shape50.need","shape50.positive","shape25.need","shape25.positive")
ANCHOR=("504b12","588b12","588b12f","672b12","784b12f")
TILES_ALL={**TILES,**TILE}


def plan(family):
    assert family in FAMILIES
    want=[view(s,family).name for s in SIZES]
    return {k:t for k,t in controls().items() if k in want or k in ANCHOR or t.y}


def units(v):
    return v.side,v.taps


def networks(tower,arms):
    modes=list(dict.fromkeys([units(v) for v in views(arms)]+[(280,(12,)),(784,(12,))]))
    programs={};duration={}
    for u in modes:
        expired()
        programs[u],duration[str(u)]=timed(lambda:Several(tower,*u))
    return programs,duration


def banks(program,ref):
    data=[]
    for im in ref:
        data.append([h.clone() for h in upload(program,im)])
    return tuple(PeakBank(torch.stack(a),program.side,TILES_ALL[program.side]) for a in zip(*data,strict=True))


class Fixed:
    def __init__(self,arms,programs,ref):
        self.arms=arms
        self.programs=programs
        self.banks={u:banks(programs[u],ref) for u in dict.fromkeys(units(v) for v in views(arms))}
        self.lookup={s:grid(s) for s in SIZES}
        self.stats={}
        self.cut={}

    def fit(self,train):
        fit={}
        raw={}
        for u,b in self.banks.items():
            expired()
            data=[]
            for im in train:
                vec=upload(self.programs[u],im)
                dist=[bank.whole(F.normalize(x.float().view(-1,384),dim=-1))
                      for x,bank in zip(vec,b,strict=True)]
                data.append(dist)
            raw[u]=data
        normalized={}
        for v in views(self.arms):
            u=units(v)
            z=np.array([[float(bank.choose(d,v.method)[0]) for bank,d in zip(self.banks[u],a,strict=True)]
                        for a in raw[u]])
            fit[v.name]=z.tolist()
            mu,sd=z.mean(0),z.std(0)
            assert (sd>1.e-9).all()
            self.stats[v]=(mu,sd)
            normalized[v]=((z-mu)/sd).mean(-1)
        for k,t in self.arms.items():
            s=normalized[t.x]
            if t.y:
                s=(s+normalized[t.y])*.5
            self.cut[k]=float(s.max())
        return dict(fit=fit,cut=self.cut)

    def read(self,rgb,v):
        prog=self.programs[units(v)]
        feat=upload(prog,rgb)
        banks=self.banks[units(v)]
        values=[]
        work=[];rounds=[]
        for h,bank in zip(feat,banks,strict=True):
            if bank.step:
                z,ix,q,r=bank.complete(h,v.method)
                dist=None
            else:
                query=F.normalize(h.float().view(-1,384),dim=-1)
                dist=bank.whole(query)
                z,_,ix=bank.choose(dist,v.method)
                q,r=len(query),1
            values.append(torch.cat([z[None],ix.double()]))
            work.append(q);rounds.append(r)
        result=torch.stack(values).cpu().tolist()
        scores=[r[0] for r in result]
        pairs=[[int(r[1]),int(r[2])] for r in result]
        mu,sd=self.stats[v]
        score=float(((scores-mu)/sd).mean())
        return score,dict(raw=scores,pairs=pairs,work=work,rounds=rounds),(
            bank,feat[-1],dist,ix,mu[-1],sd[-1])

    def __call__(self,image,k):
        t=self.arms[k]
        rgb=device_rgb(image)
        scores=[];trace=[]
        for v in ((t.x,t.y) if t.y else (t.x,)):
            z,record,state=self.read(rgb,v)
            scores.append(z)
            trace.append(record)
        score=sum(scores)/len(scores)
        flag=score>self.cut[k]
        ix=trace[-1]["pairs"][-1]
        loc=None
        extra=0
        if flag:
            n=v.side//14
            bank,h,dist,ids,mu,sd=state
            if dist is None:
                q=F.normalize(h.float().view(-1,384),dim=-1)
                near,_=local(bank,q,ids,self.lookup[v.side])
                extra=18
            else:
                near=raster(dist,n)[self.lookup[v.side][0].index_select(0,ids)]
            loc=center(ix,n,(near.cpu().numpy().astype(float)-mu)/sd)
        return dict(score=score,cut=self.cut[k],flag=flag,side=v.side,ix=ix,center=loc,
                    called=bool(t.y),extra=extra,obs=trace)


def check(v,arm,i,truth,adapt,arms):
    if arm in ADAPTIVE:
        assert actual(v)==expected(adapt,arm+".alert",i),(arm,i,v,expected(adapt,arm+".alert",i))
        return
    t=arms[arm]
    s=truth[arm+".s"]
    flag=bool(s[i]>max(s[:16]))
    assert flag==v["flag"] and abs(v["score"]-s[i])<2.e-4 and abs(v["cut"]-max(s[:16]))<2.e-4
    desc=(t.x,t.y) if t.y else (t.x,)
    for a,ob in zip(desc,v["obs"],strict=True):
        for tap,value,pair in zip(a.taps,ob["raw"],ob["pairs"],strict=True):
            name=View(a.side,(tap,),a.method).name
            assert abs(value-truth[name+".raw"][i])<2.e-6
            assert pair==truth[name+".pos"][i].tolist()
    where=truth[name+".center"][i].tolist() if flag else None
    assert v["center"]==where,(arm,i,v,where)
    assert (v["called"],v["side"],v["ix"])==(bool(t.y),a.side,pair)
    assert v["extra"]==18*int(flag and bool(TILES_ALL[a.side]))


def references(source,fixed,p):
    with np.load(parent_file(source,p+".npz")) as f:
        truth={k:f[k] for k in f.files if not k.endswith(".area")}
    with np.load(parent_file(fixed,p+".npz")) as f:
        adaptive={k:f[k] for k in f.files if k.endswith((".ix",".score"))}
    return truth,adaptive


def split_programs(programs):
    return {s:programs[s,(12,)] for s in (280,784)}


def bench(source,fixed,programs,p,arms,log,probe):
    rows,h,g,refs=groups(p)
    ids=[r["id"] for r in rows+h]
    control=read(source,p+".json")
    assert ids==control["ids"]==read(fixed,p+".json")["ids"]
    assert control["refs"]==[r["id"] for r in refs]
    truth,adaptive=references(source,fixed,p)
    ref=[device_rgb(load_rgb(r)) for r in refs]
    train=[device_rgb(load_rgb(r)) for r in rows[:16]]
    fast,build=timed(lambda:System(split_programs(programs),ref,(280,784)))
    locked,fit=timed(lambda:fast.fit(train))
    single,build2=timed(lambda:Fixed(arms,programs,ref))
    details,fit2=timed(lambda:single.fit(train))
    del ref,train
    dev=rows[16:26] if probe else rows[16:]
    ims=[load_rgb(r) for r in dev]
    resident=torch.cuda.memory_allocated()/2**20
    save(p+".json",dict(adaptive=locked,direct=details,build=build,build_fixed=build2,fit=fit,fit_fixed=fit2,
                         ids=[r["id"] for r in dev],refs=control["refs"],train=ids[:16],resident_mib=resident))
    methods=list(arms)+list(ADAPTIVE)
    seen={}
    count=0
    for phase,order,pos in cycle(ims,methods,p):
        for k in order:
            if k in ADAPTIVE:
                fn=lambda im:fast.infer(im,k+".alert")
            else:
                fn=lambda im:single(im,k)
            for i in pos:
                expired()
                pred,latency=request(fn,ims[i])
                check(pred,k,i+16,truth,adaptive,arms)
                assert pred==seen.setdefault((k,i),pred)
                out=dict(product=p,id=dev[i]["id"],arm=k,index=i,phase=phase,**pred,**latency,
                         above_mib=latency["peak_mib"]-resident)
                print(json.dumps(out,allow_nan=False),file=log)
                count+=1
            log.flush()
        print(p,phase,count,len(seen),flush=True)
    assert len(seen)==len(methods)*len(ims)
    return count


@torch.inference_mode()
def main():
    asset,source,base=parents()[:3]
    prior=read(source)
    fixed=prior["fixed"]
    assert read(base)["reference"]==fixed and read(base)["asset"]==asset
    family=sys.argv[1]
    arms=plan(family)
    methods=list(arms)+list(ADAPTIVE)
    probe="--probe" in sys.argv
    products=P[:1] if probe else P
    with observe(),(OUT/"latency.jsonl").open("x") as log:
        tower,model=timed(lambda:Small(asset))
        _,warm=timed(lambda:prepare(SIZES))
        programs,cost=networks(tower,arms)
        count=sum(bench(source,fixed,programs,p,arms,log,probe) for p in products)
    assert count==len(methods)*(30 if probe else 1072)
    save("summary.json",dict(arms=methods,source=source,asset=asset,base=base,reference=fixed,model=model,
        resize=warm,cost=cost,family=family,products=products,batch=1,side=SIZES,env=runtime(),
        warm=10,total=count,probe=probe,sub=SUB,
        boundary="Resident programs, fit and banks. B1 PIL RGB to host binary, two median-refined centers if positive."))


if __name__=="__main__":
    main()
