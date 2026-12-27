"""DINO44c. D37e EE and live CC on the same timing boundary."""
import json
import sys
import numpy as np
import torch
from accelerated.bench import timed
from common import OUT, expired, save, sha
from compactlive.paths import ORIGINAL, LOW, HIGH, KEYS, OPTIONS, Compact, Short, expected
from contrast.score import P
from evidence.verify import groups
from fastpixels import device_rgb, prepare
from fastpixels.probe import runtime
from reexpand.dense import head
from reexpand.service import Service, verify
from reexpand.stage import programs
from reviewpath.cpu import Review
from roles.data import load_rgb
from scorecard import parents, read
from smalltower.encoder import Small
from smalltower.stream import cycle, request
from timing import observe


def setup(stages,taps,shorts,support,model,engine):
    ee=Service(stages,taps,support,model,engine)
    cc={r:Compact(shorts[r],stages[r].early,support,model,engine) for r in shorts}
    return ee,cc


def calibrate(ee,cc,normal):
    full=ee.fit(normal)
    short={r:s.fit(normal) for r,s in cc.items()}
    return {k:full[r.name] if mode=="EE" else short[r] for k,(r,mode) in OPTIONS.items()}


def serve(img,k,ee,cc):
    r,mode=OPTIONS[k]
    if mode=="EE":
        return ee(img,r)
    return cc[r](img,mode=="bound")


def grouped(dev,keys,p):
    for phase,methods,order in cycle(dev,keys,p):
        for name in methods:
            for i in order:
                yield phase,name,i,{}


def benchmark(p,stages,taps,shorts,jobs,fit,engine,probe,log,mixed=False):
    rows,h,_,refs=groups(p)
    dev=rows[16:26] if probe else rows[16:]
    ids=[r["id"] for r in rows+h]
    refids=[r["id"] for r in refs]
    target=expected(p,ids,refids,jobs)
    model=head(fit,p)
    support=[device_rgb(load_rgb(r)) for r in refs]
    normal=[device_rgb(load_rgb(r)) for r in rows[:16]]
    (ee,cc),init=timed(lambda:setup(stages,taps,shorts,support,model,engine))
    fitted,cost=timed(lambda:calibrate(ee,cc,normal))
    for name,(r,mode) in OPTIONS.items():
        kept=ee.banks[r][1] if mode=="EE" else cc[r].kept
        np.testing.assert_array_equal(fitted[name],target[name][0][:16])
        np.testing.assert_array_equal(kept.cpu().numpy(),target[name][-1])
    del support,normal
    images=[load_rgb(r) for r in dev]
    mem=torch.cuda.memory_allocated()/2**20
    save(p+".json",dict(ids=[r["id"] for r in dev],train=ids[:16],refs=refids,build=init,
         fit=cost,resident_mib=mem,setup=fitted))
    seen={};outputs={};count=0
    if mixed:
        from compactlive.order import sequence
    else:
        sequence=grouped
    for phase,name,i,stamp in sequence(dev,KEYS,p):
        expired()
        (v,pixels,near,third),latency=request(lambda img:serve(img,name,ee,cc),images[i])
        digest=nb=tap=None
        if v["flag"]:
            assert pixels.shape==(2048,) and pixels.dtype==np.int32
            digest=sha(pixels.tobytes())
            outputs.setdefault(digest,pixels)
            nb=sha(near.tobytes())
            tap=sha(third.tobytes())
        v.update(digest=digest,neighborhood=nb,tap=tap)
        try:
            verify(v,target[name],i)
        except AssertionError:
            print("mismatch",p,name,phase,i,v,flush=True)
            if v["flag"]:
                expected_near=target[name][3][i+16]
                print("neighbor max",np.abs(expected_near-near).max(),flush=True)
            raise
        assert seen.setdefault((name,i),v)==v
        evt=dict(product=p,id=dev[i]["id"],arm=name,index=i,phase=phase,**v,**latency,**stamp,
                 above_mib=latency["peak_mib"]-mem)
        print(json.dumps(evt,allow_nan=False),file=log)
        count+=1
        if count%70==0:
            log.flush()
    log.flush()
    print(p,count,flush=True)
    assert len(seen)==len(dev)*len(KEYS)
    keys=sorted(outputs)
    save(p+".outputs.json",dict(digests=keys))
    np.save(OUT/(p+".outputs.npy"),np.stack([outputs[k] for k in keys]) if keys else np.empty((0,2048),np.int32))
    return count


@torch.inference_mode()
def main():
    probe="probe" in sys.argv
    mixed="mixed" in sys.argv
    assert not (probe and mixed)
    jobs=parents()[:4]
    src=read(jobs[0])
    fit,asset=src["fit"],src["asset"]
    products=P[:1] if probe else P
    engine=Review()
    with observe(),(OUT/"latency.jsonl").open("x") as log:
        tower,init=timed(lambda:Small(asset))
        _,resize=timed(lambda:prepare([588,784]))
        (stages,taps),prep=timed(lambda:programs(tower,ORIGINAL))
        shorts,ccprep=timed(lambda:{r:Short(tower,r) for r in (LOW,HIGH)})
        total=sum(benchmark(p,stages,taps,shorts,jobs,fit,engine,probe,log,mixed) for p in products)
    assert total==len(KEYS)*(30 if probe else (2084 if mixed else 1072))
    save("summary.json",dict(jobs=jobs,asset=asset,fit=fit,probe=probe,products=products,keys=KEYS,
         compiler=engine.meta,programs=prep,compact=ccprep,resize=resize,model=init,env=runtime(),
         events=total,mixed=mixed,batch=1,warm=10,options={k:[r.name,h] for k,(r,h) in OPTIONS.items()},
         boundary="PIL RGB to host alarm and positive ordered 2048 pixels. Excludes logging and disk IO."))


if __name__=="__main__":
    main()
