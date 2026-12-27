"""DINO37h. Split a captured 784 program at B3, replay exactly one tail per query."""
import json,sys
import numpy as np
import torch
import torch.nn.functional as F
from accelerated.bench import timed
from accelerated.static import Capture
from common import OUT,expired,parent_file,save,sha
from contrast.score import P
from evidence.verify import groups
from fastpixels import device_rgb,prepare
from fastpixels.probe import runtime
from reexpand.allocation import options,signals
from reexpand.core import apply
from reexpand.dense import head
from reexpand.propose import NAMES
from reexpand.service import index,truth,Service,verify
from reexpand.stage import Route,plan,programs
from reviewpath.cpu import Review
from roles.data import load_rgb
from scorecard import read,parents
from smalltower.encoder import Small
from smalltower.service import upload
from smalltower.stream import cycle,Program,request
from timing import observe

LOW,HIGH=options()["late"]
BASE=(Route(588,12),Route(672,12),Route(784,11),Route(784,12),
      LOW,Route(784,12,3,12,196,"phase"),HIGH,
      Route(784,12,3,12,392,"mean"),Route(784,11,3,11,392,"mean"),Route(784,12,3,11,392,"mean"))
DYNAMIC={"main":("late","max4"),"reverse":("late","reverse"),"rare":("late","max1"),
         "tail":("late","tail"),"area":("late","area"),"shuffled":("late","shuffled"),
         "split98":("late","never"),"split392":("late","always"),
         "mean":("lateMean","max4"),"depth":("depth","max4"),
         "restored":("restored","max4"),"full":("full12","max4")}
STATIC={r.name:r for r in BASE}
KEYS=tuple(STATIC)+tuple(DYNAMIC)
PAIRS=options()


class Prefix(Program):
    def __init__(self,tower):
        self.early=torch.zeros((784,32,384),device=tower.device)
        super().__init__(tower,784)

    def encode(self,pixels):
        t=self.tower
        net=t.network
        z=apply(net,net.embeddings(t.normalize(pixels)),0,3)
        h=t.tap(z,784)
        q=F.normalize(h.float(),dim=-1)
        v=(1-torch.bmm(q,self.early.transpose(1,2)).amax(2)).amax(1)
        return z,h,v,v.max()


def suffix(stage,z,v):
    r=stage.route
    t=stage.tower
    x=z
    if r.begin:
        assert r.begin==3 and r.rep in ("phase","mean")
        fine,outer,phase=stage.layout.indices(v)
        y,archive=stage.layout.fold(x,fine,outer,phase)
        y=apply(t.network,y,3,r.end,stage.bias)
        x=stage.layout.unfold(y,archive,fine,outer)
    return t.tap(apply(t.network,x,r.end if r.begin else 3,r.stop),784)


def split(tower,stages):
    front=Prefix(tower)
    z,_,v,_=front.capture.out
    tails={}
    for r in {r for key,rule in DYNAMIC.values() for r in PAIRS[key]}:
        tails[r]=Capture(lambda:suffix(stages[r],z,v),torch.cuda.Stream())
    return front,tails


def select(rules,which,score,alternate=None,force=None):
    if which=="never":
        return False
    if which=="always":
        return True
    if which=="shuffled":
        assert force is not None
        return bool(force)
    if which=="reverse":
        return score<=rules["max4"]
    if which in ("max4","max1"):
        return score>rules[which]
    return alternate>rules[which]


def thresholds(fields):
    top=sorted(fields["max"][:16])
    return dict(max4=float(top[-4]),max1=float(top[-1]),
                tail=float(sorted(fields["tail"][:16])[-4]),area=float(sorted(-fields["area"][:16])[-4]))


def assignments(p,raw):
    fields=signals(raw)
    cut=thresholds(fields)
    main=fields["max"][16:]>cut["max4"]
    shuffle=np.random.default_rng(3708+P.index(p)).permutation(main)
    out={}
    for k,(pair,rule) in DYNAMIC.items():
        u=fields["max"][16:]
        extra=fields["tail"][16:] if rule=="tail" else -fields["area"][16:]
        take=[select(cut,rule,float(x),float(y),z) for x,y,z in zip(u,extra,shuffle,strict=True)]
        out[k]=[PAIRS[pair][int(flag)] for flag in take]
    for k,r in STATIC.items():
        out[k]=[r]*len(main)
    return cut,shuffle,out


def expected(p,early,ids):
    meta=read(early,p+".json")
    assert meta["ids"][8:8+len(ids)]==ids and meta["depth"]==3
    return np.load(parent_file(early,p+".npy"))[8:8+len(ids),NAMES.index("aligned")]


def init(service,front,train):
    fitted=service.fit(train)
    for r in service.stages:
        if r.begin:
            assert torch.equal(service.stages[r].early,service.stages[LOW].early)
    front.early.copy_(service.stages[LOW].early)
    raw=torch.stack([upload(front,rgb)[2].clone() for rgb in train]).cpu().numpy()
    return fitted,raw,thresholds(signals(raw))


def dispatch(service,front,tails,rules,k,img,force):
    if k in STATIC:
        route=STATIC[k]
        v,pix,near,t=service(img,route)
        v.update(route=route.name,priority=None,extra_stat=None)
        return v,pix,near,t,None
    pair,rule=DYNAMIC[k]
    _,third,priority,score=upload(front,device_rgb(img))
    mx=float(score)
    extra=None
    if rule in ("tail","area"):
        z=priority.sort(descending=True).values
        extra=float(z[7].double()-z[31].double() if rule=="tail" else
                    -(z.double()>.5*(z[0].double()+z[391].double())).sum())
    upgrade=select(rules,rule,mx,extra,force)
    route=PAIRS[pair][int(upgrade)]
    z=tails[route]()
    v,pix,near,t=service.report(z,third,route)
    if not route.begin:
        v["early"]=3136*32
        v["dots"]+=v["early"]
    v.update(route=route.name,priority=mx,extra_stat=extra)
    return v,pix,near,t,priority


def benchmark(p,stages,taps,front,tails,sources,early,fit,review,probe,log):
    rows,h,_,refs=groups(p)
    train=rows[:16]
    dev=rows[16:26] if probe else rows[16:]
    ids=[r["id"] for r in rows+h]
    refids=[r["id"] for r in refs]
    raw=expected(p,early,ids[:16+len(dev)])
    cut,forced,target=assignments(p,raw)
    truthsets=truth(p,sources,ids,refids)
    model=head(fit,p)
    banks=[device_rgb(load_rgb(r)) for r in refs]
    normal=[device_rgb(load_rgb(r)) for r in train]
    service,setup=timed(lambda:Service(stages,taps,banks,model,review))
    (fitted,features,rules),cost=timed(lambda:init(service,front,normal))
    del banks,normal
    assert rules==cut
    np.testing.assert_array_equal(features,raw[:16])
    for k,r in STATIC.items():
        np.testing.assert_array_equal(service.banks[r][1].cpu().numpy(),truthsets[k][-1])
        np.testing.assert_array_equal(fitted[k],truthsets[k][0][:16])
    images=[load_rgb(v) for v in dev]
    mem=torch.cuda.memory_allocated()/2**20
    save(p+".json",dict(ids=[r["id"] for r in dev],train=ids[:16],refs=refids,setup=fitted,
         cut=rules,forced=forced.tolist(),resident_mib=mem,fit=cost,build=setup))
    count=0;seen={};outputs={}
    for phase,order,indices in cycle(dev,KEYS,p):
        for k in order:
            for i in indices:
                expired()
                control=forced[i] if k=="shuffled" else None
                (v,pix,near,t,signals_),latency=request(
                         lambda img:dispatch(service,front,tails,rules,k,img,control),images[i])
                assert v["route"]==target[k][i].name
                stamp=digest=nb=tap=None
                if signals_ is not None:
                    a=signals_.cpu().numpy()
                    np.testing.assert_array_equal(a,raw[i+16])
                    stamp=sha(a.tobytes())
                if v["flag"]:
                    assert pix.dtype==np.int32 and pix.shape==(2048,)
                    digest=sha(pix.tobytes())
                    outputs.setdefault(digest,pix)
                    nb=sha(near.tobytes())
                    tap=sha(t.tobytes())
                v.update(digest=digest,neighborhood=nb,tap=tap,prefix=stamp)
                verify(v,truthsets[v["route"]],i)
                assert seen.setdefault((k,i),v)==v
                event=dict(arm=k,index=i,phase=phase,product=p,id=dev[i]["id"],**v,**latency,
                          above_mib=latency["peak_mib"]-mem)
                print(json.dumps(event,allow_nan=False),file=log)
                count+=1
            log.flush()
        print(p,phase,count,flush=True)
    assert len(seen)==len(dev)*len(KEYS)
    keys=sorted(outputs)
    save(p+".outputs.json",dict(digests=keys))
    np.save(OUT/(p+".outputs.npy"),np.stack([outputs[k] for k in keys]) if keys else np.empty((0,2048),np.int32))
    return count


@torch.inference_mode()
def main():
    early,*jobs=parents()[:5]
    sources={r:s for r,s in index(jobs).items() if r in BASE}
    assert len(sources)==len(BASE) and read(early)["names"]==list(NAMES)
    fit=read(jobs[0])["fit"]
    asset=read(early)["asset"]
    assert all((read(j)["asset"],read(j)["fit"])==(asset,fit) for j in jobs)
    probe="probe" in sys.argv
    engine=Review()
    with observe(),(OUT/"latency.jsonl").open("x") as log:
        t,init=timed(lambda:Small(asset))
        _,resize=timed(lambda:prepare(sorted({r.side for r in BASE})))
        (stages,taps),prep=timed(lambda:programs(t,BASE))
        (front,tails),pieces=timed(lambda:split(t,stages))
        total=sum(benchmark(p,stages,taps,front,tails,sources,early,fit,engine,probe,log)
                  for p in (P[:1] if probe else P))
    assert total==len(KEYS)*(30 if probe else 1072)
    save("summary.json",dict(jobs=jobs,early=early,fit=fit,asset=asset,probe=probe,model=init,compiler=engine.meta,
           keys=KEYS,events=total,batch=1,warm=10,resize=resize,programs=prep,split=pieces,env=runtime(),
           fixed=list(STATIC),adaptive=DYNAMIC,boundary="PIL RGB to alarm and ordered 2048 on positive. No disk IO.",
           shuffled="Uses dev per-product count of main for control only. All other actions use T16 or constants."))


if __name__=="__main__":
    main()
