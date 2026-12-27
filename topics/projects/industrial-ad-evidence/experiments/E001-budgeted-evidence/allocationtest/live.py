"""DINO76d. One resident product. Matched request rotation at fixed T16."""
from dataclasses import replace
import json,sys
import numpy as np
import torch
from accelerated.bench import timed
from allocationtest.collect import BASE,const
from allocationtest.design import RULES
from common import OUT,expired,parent_file,save,sha
from contrast.score import P
from fastpixels import device_rgb,prepare
from fastpixels.probe import runtime
from reexpand.dense import head
from reexpand.propose import Tap
from reexpand.service import Service,verify
from reexpand.stage import Stage,Route,early_values
from reviewpath.cpu import Review
from roles.data import load_rgb
from scorecard import read,parents
from shiftphase.design import sources
from smalltower.encoder import Small
from smalltower.peaks import PeakBank
from smalltower.service import upload
from smalltower.stream import request
from spatialzoom.regions import distributed
from structuretest.policies import Alternative,selections
from subpatch.online import grid
from timing import observe

NATIVE=Route(672,11)
KEYS=("AA","CA","CC","PA","PP","FA","FF",NATIVE.name)
ROUTES={k:NATIVE if k==NATIVE.name else replace(BASE,signal=k) for k in KEYS}
COST={"A":3136*32,"P":784*16,"C":3136,"F":0,"s":0}


def dense(job,nat,p,rows,refs):
    info=read(job,p+".0.json")
    prior=read(nat,p+".json")
    assert prior["ids"]==info["ids"] and info["ids"][:len(rows)]==[r["id"] for r in rows]
    assert prior["members"][:8]==info["refs"]==[r["id"] for r in refs]
    truth={}
    with np.load(parent_file(job,p+".0.npz")) as a,np.load(parent_file(nat,p+".npz")) as b:
        for k,r in ROUTES.items():
            z,prefix=(b,"f0."+k+".") if r==NATIVE else (a,k+".")
            m=np.unpackbits(z[k[1]+".mask"],axis=1)[:8] if r.begin else np.empty((8,0))
            truth[k]=(*(z[prefix+t] for t in ("s","ix","point","near","third")),m)
    return truth


def programs(t):
    m={"A":Stage(t,BASE),"s":Stage(t,NATIVE)}
    for name in "CPF":
        prog=Alternative(t,replace(BASE,signal=RULES[name]))
        # The graph path for a local or static rule never reads Stage.early.
        del prog.early
        m[name]=prog
    return m,Tap(t,3)


def independent(prog,refs):
    vals=[];keep=[]
    for rgb in refs:
        z,_,ix=upload(prog,rgb)
        vals.append(z.clone())
        keep.append(ix.clone())
    return PeakBank(torch.stack(vals),784),torch.stack(keep)


class Rotating(Service):
    def __init__(self,programs,tap,refs,model,engine):
        a=programs["A"].build(refs,early_values(tap,refs))
        assert programs["A"].early.numel()*programs["A"].early.element_size()==784*32*384*4
        selected=selections(a[1].cpu().numpy(),392)
        const(programs["F"],784*selected.sum(0).astype(int)+783-np.argsort(distributed()))
        banks={"A":a,"s":programs["s"].build(refs)}
        for key in "CPF":
            banks[key]=independent(programs[key],refs)
        self.head=model
        self.review=engine
        self.stages={r:programs[k[0]] for k,r in ROUTES.items()}
        self.banks={r:banks[k[1] if r.begin else "s"] for k,r in ROUTES.items()}
        self.norm={}
        self.tab={x:grid(x) for x in (672,784)}
        self.cost={r:dict(queries=(r.side//14)**2,early=COST[k[0]],layer_positions=r.depth_cost,
                           attention_pairs=r.attention_cost) for k,r in ROUTES.items()}


def sequence(n,p):
    for phase,m in (("warm",10),("forward",n),("reverse",n)):
        rev=phase=="reverse"
        for j in range(m):
            i=m-1-j if rev else j
            order=[KEYS[(t+i+P.index(p))%8] for t in (0,1,7,2,6,3,5,4)]
            for slot,k in enumerate(order[::-1] if rev else order):
                yield phase,i,k,slot


def measure(p,rows,refs,job,nat,programs,tap,engine,probe,log):
    target=dense(job,nat,p,rows,refs)
    dev=rows[16:26] if probe else rows[16:]
    support=[device_rgb(load_rgb(r)) for r in refs]
    normal=[device_rgb(load_rgb(r)) for r in rows[:16]]
    w=head(read(job)["fit"],p)
    service,init=timed(lambda:Rotating(programs,tap,support,w,engine))
    fitted,cost=timed(lambda:service.fit(normal))
    fitted={k:fitted[r.name] for k,r in ROUTES.items()}
    for k,r in ROUTES.items():
        np.testing.assert_array_equal(fitted[k],target[k][0][:16])
        keep=service.banks[r][1].cpu().numpy()
        np.testing.assert_array_equal(selections(keep,392) if r.begin else keep,target[k][-1])
    del support,normal
    images=[load_rgb(r) for r in dev]
    mem=torch.cuda.memory_allocated()/2**20
    save(p+".json",dict(ids=[r["id"] for r in dev],train=[r["id"] for r in rows[:16]],refs=[r["id"] for r in refs],
                        build=init,fit=cost,resident_mib=mem,setup=fitted))
    seen={};outputs={};count=0
    for phase,i,k,slot in sequence(len(dev),p):
        expired()
        (v,pixels,near,t),latency=request(lambda im:service(im,ROUTES[k]),images[i])
        digest=nb=tap_hash=None
        if v["flag"]:
            assert pixels.shape==(2048,) and pixels.dtype==np.int32
            digest=sha(pixels.tobytes())
            outputs.setdefault(digest,pixels)
            nb=sha(near.tobytes());tap_hash=sha(t.tobytes())
        v.update(digest=digest,neighborhood=nb,tap=tap_hash)
        verify(v,target[k],i)
        assert seen.setdefault((k,i),v)==v
        row=dict(product=p,id=dev[i]["id"],arm=k,index=i,slot=slot,phase=phase,
                 above_mib=latency["peak_mib"]-mem,**v,**latency)
        print(json.dumps(row,allow_nan=False),file=log)
        count+=1
    assert len(seen)==len(dev)*len(KEYS)
    tags=sorted(outputs)
    save(p+".outputs.json",dict(digests=tags))
    np.save(OUT/(p+".outputs.npy"),np.stack([outputs[t] for t in tags]))
    print(p,count,flush=True)
    log.flush()
    return count


@torch.inference_mode()
def main():
    pool,pre,history,job,nat=parents()[:5]
    cfg=read(job)
    assert read(history)["jobs"][-2]==nat and cfg["fit"]==read(nat)["fit"] and cfg["pool"]==pool
    assert cfg["jobs"]==read(nat)["sources"] and cfg["folds"]==[0]
    parts=sources(cfg["jobs"][0])
    probe="probe" in sys.argv
    engine=Review()
    products=P[:1] if probe else P
    with observe(),(OUT/"latency.jsonl").open("x") as log:
        t,init=timed(lambda:Small(cfg["asset"]))
        _,resize=timed(lambda:prepare([672,784]))
        (stages,tap),capture=timed(lambda:programs(t))
        count=sum(measure(p,*parts[p],job,nat,stages,tap,engine,probe,log) for p in products)
    assert count==len(KEYS)*(30 if probe else 1072)
    save("summary.json",dict(job=job,nat=nat,products=products,fit=cfg["fit"],events=count,
         asset=cfg["asset"],keys=KEYS,probe=probe,batch=1,warm=10,env=runtime(),compiler=engine.meta,
         model=init,resize=resize,capture=capture,boundary="PIL RGB to alarm and positive ordered 2048 pixel IDs."))
if __name__=="__main__":
    main()
