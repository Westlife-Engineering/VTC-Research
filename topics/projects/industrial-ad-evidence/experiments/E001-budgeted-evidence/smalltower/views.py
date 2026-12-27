"""DINO12b. One live RGB, one or two views. Return the actual peak IDs too.

A view reads one or several levels from one graph. Normalize each score on
its corresponding fit images. The per-view value is the mean of these
normalized scores. Every requested read returns its own two patch centers.
"""
from collections import defaultdict
from dataclasses import asdict,dataclass
import csv,json,sys
import numpy as np
import torch
from accelerated.bench import timed
from common import OUT,expired,parent_file,save
from contrast.score import P
from evidence.verify import groups
from fastpixels import prepare,device_rgb
from fastpixels.probe import runtime
from roles.data import load_rgb
from scorecard import read,parents
from smalltower.check_peaks import Several,stores
from smalltower.encoder import Small
from smalltower.service import TILES,SIZES,upload,combine,need,shuffle
from smalltower.stream import cycle,request
from timing import observe


@dataclass(frozen=True)
class View:
    side:int
    taps:tuple=(12,)
    method:str="g2"

    @property
    def name(self):
        return str(self.side)+"b"+"_".join(map(str,self.taps))+("f" if self.method=="far32" else "")


@dataclass(frozen=True)
class Trial:
    x:View
    y:View|None=None
    op:str="single"
    mode:str="fixed"

    @property
    def name(self):
        return self.x.name if not self.y else ".".join([self.x.name,self.y.name,self.op,self.mode])


def design():
    g=lambda s:View(s)
    f=lambda s:View(s,(12,),"far32")
    m=lambda s:View(s,(11,12))
    h=lambda s:View(s,(11,12),"far32")
    arms=[Trial(g(s)) for s in SIZES]
    arms+=[Trial(f(s)) for s in (588,672,784,896)]
    arms+=[Trial(View(588,(11,))),Trial(m(588)),Trial(View(588,(9,11,12)))]
    for x,y in [(g(280),g(336)),(m(280),m(504)),(m(280),m(588)),(m(336),m(504))]:
        arms.append(Trial(x,y,"mean","all"))
    for y in (g(784),f(784),h(784),f(896),m(588)):
        for mode in (("need","all","perm") if y==f(784) else ("need",)):
            arms.append(Trial(g(280),y,"r15",mode))
    return {a.name:a for a in arms}


def views(arms):
    return list(dict.fromkeys(v for a in arms.values() for v in (a.x,a.y) if v))


def reference(index):
    all_scores=defaultdict(dict)
    for s,r in index.items():
        d=read(r)
        assert d["side"]==s and d["locations"]==d["flips"]==0
        for item in csv.DictReader(parent_file(r,"all.csv").open()):
            k=(s,int(item["depth"]),item["mode"])
            key=item["id"]
            assert key not in all_scores[k]
            all_scores[k][key]=(float(item["score"]),[int(item["truth1"]),int(item["truth2"])])
    return all_scores


def prior(v,ref,ids):
    blocks=[ref[v.side,j,v.method] for j in v.taps]
    z=np.array([[b[i][0] for b in blocks] for i in ids])
    pair=np.array([[b[i][1] for b in blocks] for i in ids])
    return z,pair


class Forward:
    def __init__(self,programs,refs,train,plan):
        self.programs=programs
        self.cache={};self.fit={};self.stage={}
        for v in views(plan):
            expired()
            unit=(v.side,v.taps)
            if unit not in self.cache:
                banks,build=timed(lambda:stores(programs[unit],refs))
                self.cache[unit]=banks
            else:
                build=None
            banks=self.cache[unit]
            self.stage[v]=programs[unit],banks
            cfg,t=timed(lambda:self.observe(v,train))
            self.fit[v]=dict(**cfg,build=build,setup=t,full_bytes=sum(b.keys.numel()*4 for b in banks.values()),
                        tile_bytes=sum(sum(b.bytes().values()) for b in banks.values()))
        self.cut={}
        for k,a in plan.items():
            x=self.fit[a.x]["z"]
            y=self.fit[a.y]["z"] if a.y else x
            self.cut[k]=max(combine(i,j,a.op) for i,j in zip(x,y,strict=True))

    def one(self,v,rgb):
        prog,banks=self.stage[v]
        x=upload(prog,rgb)
        ans=[banks[j].complete(z,v.method) for z,j in zip(x,v.taps,strict=True)]
        out=torch.stack([torch.cat((score[None],ids.double())) for score,ids,q,n in ans]).cpu().tolist()
        return ([a[0] for a in out],[[int(a[1]),int(a[2])] for a in out],
                [a[2] for a in ans],[a[3] for a in ans])

    def observe(self,v,train):
        x=np.asarray([self.one(v,im)[0] for im in train])
        mu=x.mean(0);sd=x.std(0)
        assert np.min(sd)>1.e-8
        return dict(raw=x.tolist(),mu=mu.tolist(),sd=sd.tolist(),z=((x-mu)/sd).mean(1).tolist())

    def score_view(self,v,rgb):
        fit=self.fit[v]
        res=self.one(v,rgb)
        z=sum((x-m)/d for x,m,d in zip(res[0],fit["mu"],fit["sd"],strict=True))/len(v.taps)
        return (z,*res)

    def score(self,im,name,a,force=None):
        rgb=device_rgb(im)
        t=self.cut[name]
        head=self.score_view(a.x,rgb)
        x=head[0]
        call=(a.mode=="all" or (a.mode=="need" and need(x,t,a.op)) or
              (a.mode=="perm" and force))
        if not call:
            return x>t,[head]
        tail=self.score_view(a.y,rgb)
        return combine(x,tail[0],a.op)>t,[head,tail]


def serve(p,programs,plan,ref,d9,probe,log):
    rows,h,g,refs=groups(p)
    ids=[r["id"] for r in rows+h]
    assert ids==read(d9,p+".json")["ids"]
    train=[device_rgb(load_rgb(r)) for r in rows[:16]]
    inputs=[device_rgb(load_rgb(r)) for r in refs]
    runtime=Forward(programs,inputs,train,plan)
    del train,inputs
    dev=rows[16:26] if probe else rows[16:]
    records=[load_rgb(r) for r in dev]
    oracle={v:prior(v,ref,ids) for v in views(plan)}
    with np.load(parent_file(d9,p+".npz")) as old:
        count=int(old["g2_far32.call"][16:len(rows)].sum())
    mask=shuffle(p,len(rows)-16,count)
    base=torch.cuda.memory_allocated()/2**20
    save(p+".json",dict(ids=[r["id"] for r in dev],cut=runtime.cut,mask=mask,
        train=[r["id"] for r in rows[:16]],references=[r["id"] for r in refs],resident_mib=base,
        fit={v.name:cfg for v,cfg in runtime.fit.items()}))
    seen={};count=0
    for phase,order,pos in cycle(records,plan,p):
        for name in order:
            expired()
            a=plan[name]
            for i in pos:
                force=mask[i] if a.mode=="perm" else None
                (flag,obs),stats=request(lambda im:runtime.score(im,name,a,force),records[i])
                assert seen.setdefault((name,i),(flag,obs))==(flag,obs)
                error=0.
                for v,(z,raw,where,work,calls) in zip((a.x,a.y),obs):
                    u,j=oracle[v]
                    assert where==j[16+i].tolist(),(p,name,i,where,j[16+i])
                    error=max(error,float(abs(u[16+i]-raw).max()))
                assert error<2.e-6
                event=dict(phase=phase,product=p,id=dev[i]["id"],index=i,arm=name,alert=flag,
                     threshold=runtime.cut[name],called=len(obs)>1,obs=obs,error=error,
                     above_mib=stats["peak_mib"]-base,**stats)
                print(json.dumps(event,allow_nan=False),file=log)
                count+=1
            log.flush()
        print(p,phase,len(pos),count,flush=True)
    assert len(seen)==len(plan)*len(dev)
    return count


@torch.inference_mode()
def main():
    asset,d9,d11,pix=parents()[:4]
    index={read(r)["side"]:r for r in parents()[4:12]}
    assert set(index)==set(SIZES) and read(d9)["d4"]==read(d11)["source"]
    ref=reference(index)
    probe="--probe" in sys.argv
    plan=design()
    products=P[:1] if probe else P
    units=list(dict.fromkeys((v.side,v.taps) for v in views(plan)))
    with observe(),(OUT/"latency.jsonl").open("x") as log:
        tower,model=timed(lambda:Small(asset))
        _,warm=timed(lambda:prepare(SIZES))
        programs={};prep={}
        for s,t in units:
            programs[s,t],prep[View(s,t).name]=timed(lambda:Several(tower,s,t))
        count=sum(serve(p,programs,plan,ref,d9,probe,log) for p in products)
    assert count==len(plan)*(30 if probe else 2*506+6*10)
    save("summary.json",dict(asset=asset,d9=d9,d11=d11,pixels=pix,index=index,tiles=TILES,
          arms={k:asdict(a) for k,a in plan.items()},model=model,programs=prep,resize=warm,env=runtime(),
          products=products,batch=1,warm=10,probe=probe,total=count,
          scope="Single upload from PIL RGB through host binary decision and two patch IDs per read. All views resident."))


if __name__=="__main__":
    main()
