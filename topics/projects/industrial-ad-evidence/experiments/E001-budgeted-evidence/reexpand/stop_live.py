"""DINO58c. Host RGB to alarm and 2048 ordered pixels, with a real B3 exit."""
import copy
import json
import sys
import numpy as np
import torch
import torch.nn.functional as F
from accelerated.bench import timed
from accelerated.static import Capture
from common import OUT,expired,parent_file,save,sha
from contrast.score import P
from fastpixels import prepare,device_rgb
from fastpixels.probe import runtime
from reexpand.ceiling import ceiling
from reexpand.dense import head
from reexpand.folds import data
from reexpand.propose import Tap
from reexpand.router import Prefix,suffix
from reexpand.service import Service,verify,truth
from reexpand.split_live import baseline
from reexpand.stage import Route,Stage
from reexpand.streamline import switch,Gradual
from reviewpath.cpu import Review
from roles.data import load_rgb
from scorecard import parents,read
from smalltower.encoder import Small
from smalltower.service import upload
from smalltower.stream import cycle,request
from timing import observe

LAST=Route(784,11,3,11,392,"mean")
PLAIN=(Route(588,12),Route(672,11),Route(784,11),Route(784,11,3,11,196,"mean"),LAST)
CARRY=(switch(294,98),switch(294,294),switch(392,98,3))
STATIC={r.name:r for r in PLAIN+CARRY}
# Query-only random assignments are paired with the corresponding old cutoff.
DYN=("always","rank2","rank4","random4","refit2","refit4")
KEYS=tuple(STATIC)+DYN


class Two(Prefix):
    def encode(self,pixels):
        z,h,v,_=super().encode(pixels)
        return z,h,v,v.topk(2).values.double().mean()


def prep(tower):
    stages={r:Stage(tower,r) for r in PLAIN}
    stages.update({r:Gradual(tower,r) for r in CARRY})
    front=Two(tower)
    x,_,v,_=front.capture.out
    last=Capture(lambda:suffix(stages[LAST],x,v),torch.cuda.Stream())
    return stages,{3:Tap(tower,3)},front,last


def archive(p,jobs,rows,h,rest,refs):
    source,medium,core,timing=jobs
    ids=[v["id"] for v in rows+h]
    refids=[v["id"] for v in refs]
    extra=[v["id"] for v in rest]
    refs672=read(medium,p+".json")
    assert refs672["members"]==refids+extra
    choices={r:source for r in PLAIN if r.side!=672}
    choices.update({r:core if r in CARRY[:2] else timing for r in CARRY})
    for job in set(choices.values()):
        assert read(job,p+".json")["rest"]==extra
    d=baseline(p,choices,ids,refids)
    native=Route(672,11)
    d.update(truth(p,{native:medium},ids,refids))
    with np.load(parent_file(medium,p+".npz")) as z:
        checks=z["f0."+native.name+".s"]
        np.testing.assert_array_equal(d[native.name][0],checks[:len(ids)])
        d[native.name]=(checks,*d[native.name][1:])
    with np.load(parent_file(source,p+".npz")) as z:
        priors=z["aligned"]
    return d,priors


def decisions(v,y):
    """Use 16 normals for the exit threshold and first 30 of the 56 for alarms."""
    train,donors=v[:16],v[-56:-26]
    fixed=np.sort(y[-56:-26])[-2]
    d={"always":(None,float(fixed))}
    for n in (2,4):
        floor=float(np.sort(train)[n-1])
        gated=np.where(donors>floor,y[-56:-26],-4.)
        d["rank"+str(n)]=(floor,float(fixed))
        d["refit"+str(n)]=(floor,float(np.sort(gated)[-2]))
    d["random4"]=d["rank4"]
    return d


def setup(service,front,normal,donors):
    fitted=service.fit(normal)
    front.early.copy_(service.stages[LAST].early)
    raw=torch.stack([upload(front,x)[2].clone() for x in normal+donors]).cpu().numpy()
    calibrated={}
    for k,r in STATIC.items():
        expired()
        bank=service.banks[r][0]
        a=[]
        for rgb in donors:
            z=upload(service.stages[r],rgb)[0]
            q=F.normalize(z.float().view(-1,384),dim=-1)
            a.append(float(bank.choose(bank.whole(q),"far32")[0]))
        calibrated[k]=a
    return fitted,raw,calibrated


def route(k):
    return STATIC[k] if k in STATIC else LAST


def choice(k,u,limit,forced):
    return bool(k=="always" or (forced if k=="random4" else u>limit))


def run(im,k,actor,front,tail,limit,forced):
    r=route(k)
    signal=None
    priority=None
    go=True
    if k in STATIC:
        res=actor(im,r)
    else:
        _,third,priority,early=upload(front,device_rgb(im))
        signal=float(early)
        go=choice(k,signal,limit,forced)
        if go:
            res=actor.report(tail(),third,r)
        else:
            info=dict(flag=False,score=None,ix=[-1,-1],cut=actor.norm[r][2],side=784,center=None,style=None,called=False,
                size=8,rounds=0,work=0,tile=0,full=False,dots=3136*32,lookup=0,early=3136*32,queries=0,
                layer_positions=3136*3,attention_pairs=3137**2*3)
            res=(info,None,None,None)
    event,pix,near,t=res
    event.update(signal=signal,go=go,rule=limit)
    return event,pix,near,t,priority


def decision(k,v,info,prior,controls,forced,i):
    u=float(ceiling(prior[i+16:i+17],2)[0])
    if k in DYN:
        assert v["signal"]==u and v["prefix"]==sha(prior[i+16].tobytes())
        limit,t=controls[k]
        go=choice(k,u,limit,forced[i])
    else:
        assert v["signal"] is None and v["prefix"] is None
        go=True
        limit=None
        t=float(np.sort(info[0][-56:-26])[-2])
    assert v["go"]==go and v["cut"]==t and v["rule"]==limit
    assert v["flag"]==bool(go and info[0][i+16]>t)
    if go:
        # D37 verifies the current cut against its setup maximum. Here the
        # audited fixed setup is the second largest donor score, already checked.
        s=info[0].copy()
        s[:16]=t
        verify(v,(s,*info[1:]),i)
    else:
        assert v["ix"]==[-1,-1] and all(v[q] is None for q in ("score","center","digest","style","neighborhood","tap"))


def bench(p,jobs,cfg,probe,stages,taps,front,tail,review,log):
    rows,h,rest,refs=data(cfg["pool"],p,0)
    dev=rows[16:26] if probe else rows[16:]
    d,prior=archive(p,jobs,rows,h,rest,refs)
    train=[device_rgb(load_rgb(r)) for r in rows[:16]]
    donors=[device_rgb(load_rgb(r)) for r in rest[:30]]
    support=[device_rgb(load_rgb(r)) for r in refs]
    model=head(cfg["fit"],p)
    service,init=timed(lambda:Service(stages,taps,support,model,review))
    (fitted,raw,cal),cost=timed(lambda:setup(service,front,train,donors))
    del train,donors,support
    np.testing.assert_array_equal(raw,np.concatenate((prior[:16],prior[-56:-26])))
    for k,r in STATIC.items():
        np.testing.assert_array_equal(fitted[k],d[k][0][:16])
        np.testing.assert_array_equal(cal[k],d[k][0][-56:-26])
        np.testing.assert_array_equal(service.banks[r][1].cpu().numpy(),d[k][-1])
    # Bind live rules to the actually measured fit & calibration samples.
    pad=np.zeros(26)
    rules=decisions(np.r_[ceiling(raw,2),pad],np.r_[cal[LAST.name],pad])
    expected=decisions(ceiling(prior,2),d[LAST.name][0])
    assert rules==expected
    gates=ceiling(prior,2)[16:16+len(dev)]>rules["rank4"][0]
    forced=np.random.default_rng(5803+P.index(p)).permutation(gates)
    actors={}
    for k in KEYS:
        r=route(k)
        mu,sd,_=service.norm[r]
        cut=rules[k][1] if k in DYN else float(np.sort(cal[k])[-2])
        actors[k]=copy.copy(service)
        actors[k].norm={r:(mu,sd,cut)}
    images=[load_rgb(r) for r in dev]
    mem=torch.cuda.memory_allocated()/2**20
    save(p+".json",dict(ids=[r["id"] for r in dev],train=[r["id"] for r in rows[:16]],refs=[r["id"] for r in refs],
        donors=[r["id"] for r in rest[:30]],setup=fitted,cal=cal,raw=sha(raw.tobytes()),forced=forced.tolist(),rules=rules,
        resident_mib=mem,build=init,fit=cost))
    count=0;seen={};output={}
    for phase,keys,order in cycle(dev,KEYS,p):
        for k in keys:
            gate=rules[k][0] if k in DYN else None
            for i in order:
                expired()
                (ev,pix,near,t,priority),lat=request(lambda im:run(im,k,actors[k],front,tail,gate,forced[i]),images[i])
                code=nb=tap=prefix=None
                if priority is not None:
                    prefix=sha(priority.cpu().numpy().tobytes())
                if ev["flag"]:
                    assert pix.shape==(2048,) and pix.dtype==np.int32
                    code=sha(pix.tobytes())
                    output.setdefault(code,pix)
                    nb=sha(near.tobytes())
                    tap=sha(t.tobytes())
                ev.update(digest=code,neighborhood=nb,tap=tap,prefix=prefix)
                decision(k,ev,d[route(k).name],prior,rules,forced,i)
                assert seen.setdefault((i,k),ev)==ev
                print(json.dumps(dict(product=p,id=dev[i]["id"],arm=k,phase=phase,index=i,**ev,**lat,
                    above_mib=lat["peak_mib"]-mem),allow_nan=False),file=log)
                count+=1
            log.flush()
        print(p,phase,count,flush=True)
    assert len(seen)==len(dev)*len(KEYS)
    hashes=sorted(output)
    save(p+".outputs.json",dict(digests=hashes))
    np.save(OUT/(p+".outputs.npy"),np.stack([output[k] for k in hashes]) if hashes else np.empty((0,2048),np.int32))
    return count


@torch.inference_mode()
def main():
    jobs=parents()[:4]
    probe="probe" in sys.argv
    cfg=read(jobs[0])
    assert cfg["fold"]==0 and not cfg["probe"]
    scope=P[:1] if probe else P
    review=Review()
    with observe(),(OUT/"latency.jsonl").open("x") as log:
        net,model=timed(lambda:Small(cfg["asset"]))
        _,resize=timed(lambda:prepare([588,672,784]))
        (stages,taps,front,tail),capture=timed(lambda:prep(net))
        count=sum(bench(p,jobs,cfg,probe,stages,taps,front,tail,review,log) for p in scope)
    assert count==len(KEYS)*(30 if probe else 1072)
    save("summary.json",dict(jobs=jobs,asset=cfg["asset"],pool=cfg["pool"],fit=cfg["fit"],probe=probe,products=scope,
        keys=KEYS,compiler=review.meta,programs=capture,resize=resize,model=model,env=runtime(),events=count,batch=1,warm=10,
        boundary="PIL RGB through CPU alarm and positive review pixels. First 30 of 56 normals for thresholds. No labels used to gate."))


if __name__=="__main__":
    main()
