"""DINO40c2. Same-card, B1, resident 784² to ordered 2048-pixel lists."""
import json
import torch
import numpy as np
from accelerated.bench import timed
from common import OUT,expired,save,parent_file,sha
from contrast.score import P
from ensemblebank.model import Two,S,SPACE
from evidence.verify import groups
from fastpixels import prepare,device_rgb
from fastpixels.probe import runtime
from reservoir.distances import extension
from reviewpath.cpu import Review
from reviewpath.live import style
from roles.data import load_rgb
from scorecard import parents,read
from smalltower.encoder import Small
from smalltower.stream import request,cycle
from subpatch.service import Early
from timing import observe

ARMS=("min.min","min.tile","map32.map32","map32.min")

def validate(v,arm,j,oracle):
    a,b=arm.split(".")
    if b=="tile":b="min"
    x=oracle["0."+a+".raw"]
    assert v["score"]==x[j] and v["flag"]==(x[j]>x[:16].max()) and v["cut"]==x[:16].max()
    assert v["ix"]==oracle["0."+a+".ix"][j].tolist()
    assert v["location_ix"]==oracle["0."+b+".ix"][j].tolist()
    if v["flag"]:
        assert v["center"]==oracle["0."+b+".center"][j].tolist()
        assert v["style"]==style(v["center"],SPACE,"inverse")
        assert len(v["digest"])==64
    else:
        assert v["center"] is None and v["digest"] is None and v["style"] is None

def bench(p,job,prog,engine,log):
    c=read(job)
    rows,_,_,old=groups(p)
    refs=old+extension(c["pool"],p)
    with np.load(parent_file(c["fit"],p+".models.npz")) as f:
        w,bias=f["VH.weight"],f["VH.bias"]
    with np.load(parent_file(job,p+".npz")) as f:
        oracle={k:f[k] for k in f.files if k.startswith("0.")}
        assert f["ids"].tolist()==[r["id"] for r in rows]
        assert f["refs"].tolist()==[r["id"] for r in refs]
    np.testing.assert_array_equal(oracle["0.order"],np.arange(64))
    images=[device_rgb(load_rgb(r)) for r in refs]
    train=[device_rgb(load_rgb(r)) for r in rows[:16]]
    model,build=timed(lambda:Two(prog,images,w,bias))
    setup,fit=timed(lambda:model.fit(train))
    for k in setup:
        np.testing.assert_array_equal(setup[k],oracle["0."+k+".raw"][:16])
    del images,train
    dev=rows[16:]
    ims=[load_rgb(r) for r in dev]
    mem=torch.cuda.memory_allocated()/2**20
    save(p+".json",dict(ids=[r["id"] for r in dev],train=[r["id"] for r in rows[:16]],
         refs=[r["id"] for r in refs],setup=setup,fit=fit,build=build,resident_mib=mem,pack_mib=model.memory[S,64]))
    seen={}
    recorded={}
    count=0
    for phase,order,indices in cycle(dev,ARMS,p):
        for arm in order:
            for i in indices:
                expired()
                (v,name,ids),tim=request(lambda image:model.serve(image,arm,engine),ims[i])
                digest=None
                if ids is not None:
                    assert ids.shape==(2048,) and ids.dtype==np.int32
                    digest=sha(ids.tobytes())
                    recorded.setdefault(digest,ids)
                v.update(style=name,digest=digest)
                assert seen.setdefault((i,arm),v)==v
                validate(v,arm,i+16,oracle)
                row=dict(product=p,id=dev[i]["id"],index=i,phase=phase,arm=arm,**v,**tim,above_mib=tim["peak_mib"]-mem)
                print(json.dumps(row,allow_nan=False),file=log)
                count+=1
            log.flush()
        print(p,phase,count,flush=True)
    keys=sorted(recorded)
    assert len(seen)==len(dev)*len(ARMS)
    np.savez_compressed(OUT/(p+".outputs.npz"),digests=keys,pixels=np.stack([recorded[k] for k in keys]))
    return count

@torch.inference_mode()
def main():
    job,check=parents()[:2]
    asset=read(job)["asset"]
    engine=Review()
    assert engine.meta["source"]==read(check)["compiler"]["source"]
    with observe(),(OUT/"latency.jsonl").open("x") as log:
        tower,init=timed(lambda:Small(asset))
        _,resize=timed(lambda:prepare((S,)))
        prog,prep=timed(lambda:Early(tower,S))
        count=sum(bench(p,job,prog,engine,log) for p in P)
    assert count==len(ARMS)*1072
    save("summary.json",dict(asset=asset,job=job,side=S,products=P,arms=ARMS,batch=1,warm=10,events=count,
         program=prep,resize=resize,model=init,env=runtime(),compiler=engine.meta,
         boundary="Decoded RGB in RAM through synchronized host alarm, VH centers and ordered 2048 int32 pixel IDs for positives; marker inverse; no logging/IO."))
if __name__=="__main__":main()
