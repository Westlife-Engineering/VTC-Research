"""DINO69c. Actual first lookup and conditional layer continuation, B=1."""
from dataclasses import asdict
import json,sys
import numpy as np
import torch
import torch.nn.functional as F
from accelerated.bench import timed
from common import OUT,expired,save,sha
from contrast.score import P
from fastpixels import prepare,device_rgb
from fastpixels.probe import runtime
from lateexit.branch import First,decision,train_gate
from reexpand.blend_live import Actor,Dual,basic,compile_stages,dense,plan
from reexpand.dense import head
from reexpand.folds import data
from reexpand.stage import Route
from reviewpath.cpu import Review
from roles.data import load_rgb
from scorecard import read,parents
from smalltower.encoder import Small
from smalltower.service import upload
from smalltower.stream import cycle,request
from timing import observe

EARLY=basic(11)
LATE=Dual("map",(11,12))
STATIC={"b10":basic(10),"b11":EARLY,"b12":basic(12),"s672.b11":Route(672,11),
        "map.10.11":Dual("map",(10,11)),"map.11.12":LATE,
        "image.11.12":Dual("image",(11,12)),"add.11.12":Dual("add",(11,12))}
DYN=("neg","band","random.neg","random.band","always")
KEYS=tuple(STATIC)+DYN


def prep(net):
    stages,taps=compile_stages(net,STATIC.values())
    front=First(net,EARLY)
    return stages,taps,front,front.tail()


def build(actor,front,train,donors):
    fit=actor.fit(train)
    front.early.copy_(actor.stages[EARLY].early)
    np.testing.assert_array_equal(actor.banks[EARLY][1].cpu().numpy(),actor.banks[LATE][1].cpu().numpy())
    assert torch.equal(actor.banks[EARLY][0].keys,actor.banks[LATE][0].a.keys)
    samples={}
    for key,r in STATIC.items():
        expired()
        bank=actor.banks[r][0]
        scores=[]
        for image in donors:
            query=upload(actor.stages[r],image)[0]
            normalized=F.normalize(query.float().view(-1,384),dim=-1)
            scores.append(float(bank.choose(bank.whole(normalized),"far32")[0]))
        samples[key]=np.r_[fit[r.name],scores]
        mu,sd,_=actor.norm[r]
        actor.norm[r]=(mu,sd,float(np.sort(scores)[-2]))
    return samples


def archive(jobs,p,rows,h,rest,refs):
    ids=[v["id"] for v in rows+h]
    other=[v["id"] for v in rest]
    refids=[v["id"] for v in refs]
    selected=plan(jobs)
    for j in set(selected.values()):
        m=read(j,p+".json")
        assert (m["members"] if "members" in m else m["refs"]+m["rest"])==refids+other
    baseline=dense(p,{r:selected[r] for r in STATIC.values()},ids,refids)
    return {k:baseline[r.name] for k,r in STATIC.items()}


def settings(scores):
    return {k:train_gate(scores["b11"],scores[LATE.name],k) for k in ("neg","band","always")}


def assignment(p,values,gates):
    return {k:np.random.default_rng(69000+20*P.index(p)+i).permutation(gates[k].need(gates[k].early(values)))
                     for i,k in enumerate(("neg","band"))}


def execute(im,key,actor,front,tail,gate,force):
    if key in STATIC:
        ev,pix,near,t=actor(im,STATIC[key])
        ev.update(go=False,first_ix=None,first_score=None,first_work=0,first_rounds=0)
        return ev,pix,near,t
    return decision(actor,im,front,tail,EARLY,LATE,gate,force)


def verify(ev,key,i,expected,gates,force):
    j=16+i
    if key in STATIC:
        target=key
        cutoff=float(np.sort(expected[target][0][-56:-26])[-2])
        alert=expected[target][0][j]>cutoff
    else:
        name=key.split(".")[-1]
        gate=gates[name]
        cutoff=gate.threshold
        x=expected["b11"][0][j]
        assert ev["first_score"]==x and ev["first_ix"]==expected["b11"][1][j].tolist()
        u=gate.early(x)
        v=gate.final(expected[LATE.name][0][j])
        go=force[name][i] if key.startswith("random.") else (key=="always" or gate.need(u))
        target=LATE.name if go else "b11"
        assert ev["go"]==go==ev["called"]
        if key=="neg":
            alert=min(u+1,v)>cutoff
        elif key=="band":
            alert=max(u-1,min(u+1,v))>cutoff
        else:
            alert=(v if go else u)>cutoff
    s,ix,pt,near,t,_=expected[target]
    assert ev["cut"]==cutoff and ev["flag"]==alert
    assert ev["score"]==s[j] and ev["ix"]==ix[j].tolist()
    if alert:
        assert ev["center"]==pt[j].tolist() and ev["neighborhood"]==sha(near[j].tobytes())
        assert ev["tap"]==sha(t[j].tobytes()) and ev["digest"]
    else:
        assert all(ev[v] is None for v in ("digest","center","style","neighborhood","tap"))


def benchmark(p,probe,jobs,prepared,review,log):
    stages,taps,front,tail=prepared
    cfg=read(jobs[0])
    rows,h,rest,refs=data(cfg["pool"],p,0)
    dev=rows[16:26] if probe else rows[16:]
    expected=archive(jobs,p,rows,h,rest,refs)
    model=head(cfg["fit"],p)
    def load(rs):
        return [device_rgb(load_rgb(r)) for r in rs]
    train=load(rows[:16]);support=load(refs);donors=load(rest[:30])
    actor,init=timed(lambda:Actor(stages,taps,support,model,review))
    samples,fit=timed(lambda:build(actor,front,train,donors))
    del train,support,donors
    for k,r in STATIC.items():
        s=expected[k][0]
        np.testing.assert_array_equal(samples[k],np.r_[s[:16],s[-56:-26]])
        np.testing.assert_array_equal(actor.banks[r][1].cpu().numpy(),expected[k][-1])
    gates=settings(samples)
    force=assignment(p,expected["b11"][0][16:16+len(dev)],gates)
    images=[load_rgb(r) for r in dev]
    mem=torch.cuda.memory_allocated()/2**20
    save(p+".json",dict(ids=[v["id"] for v in dev],refs=[v["id"] for v in refs],train=[v["id"] for v in rows[:16]],
         donors=[v["id"] for v in rest[:30]],gates={k:asdict(v) for k,v in gates.items()},
         samples={k:v.tolist() for k,v in samples.items()},forced={k:v.tolist() for k,v in force.items()},
         build=init,fit=fit,resident_mib=mem))
    output={};seen={}
    count=0
    for phase,keys,order in cycle(dev,KEYS,p):
        for k in keys:
            name=k.split(".")[-1]
            gate=gates.get(name)
            for i in order:
                expired()
                forced=bool(force[name][i]) if k.startswith("random.") else None
                (ev,pix,near,t),lat=request(lambda im:execute(im,k,actor,front,tail,gate,forced),images[i])
                code=nb=tap=None
                if ev["flag"]:
                    assert pix.dtype==np.int32 and pix.shape==(2048,)
                    code=sha(pix.tobytes())
                    nb=sha(near.tobytes());tap=sha(t.tobytes())
                    output.setdefault(code,pix)
                ev.update(digest=code,neighborhood=nb,tap=tap)
                verify(ev,k,i,expected,gates,force)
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
    cfg=read(jobs[0])
    probe="probe" in sys.argv
    scope=P[:1] if probe else P
    engine=Review()
    with observe(),(OUT/"latency.jsonl").open("x") as log:
        tower,init=timed(lambda:Small(cfg["asset"]))
        _,resize=timed(lambda:prepare([672,784]))
        stages,setup=timed(lambda:prep(tower))
        events=sum(benchmark(p,probe,jobs,stages,engine,log) for p in scope)
    assert events==len(KEYS)*(30 if probe else 1072)
    save("summary.json",dict(jobs=jobs,probe=probe,events=events,asset=cfg["asset"],pool=cfg["pool"],fit=cfg["fit"],
            products=scope,keys=KEYS,model=init,resize=resize,programs=setup,compiler=engine.meta,env=runtime(),
            batch=1,warm=10,boundary="Decoded PIL RGB to alarm and positive 2048 ordered pixels. First 30 donors, second maximum."))


if __name__=="__main__":
    main()
