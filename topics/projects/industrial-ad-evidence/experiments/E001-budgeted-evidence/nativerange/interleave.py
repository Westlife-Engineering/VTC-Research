"""D53d. Counterbalanced B1 requests. The tile change only affects the query index."""
from dataclasses import asdict
import json
import numpy as np
import torch
from accelerated.bench import timed
from common import OUT,expired,save,sha
from contrast.score import P
from evidence.verify import groups
from fastpixels import device_rgb,prepare
from fastpixels.probe import runtime
from nativerange.dense import TARGET
from nativerange.live import paths,Native,load
from reexpand.dense import head
from reexpand.stage import Route
from reexpand.service import Service,truth,verify
from reviewpath.cpu import Review
from roles.data import load_rgb
from scorecard import parents,read
from smalltower.encoder import Small
from smalltower.peaks import PeakBank
from smalltower.service import upload
from smalltower.stream import request
from timing import observe


class Wider(Route):
    @property
    def name(self):
        return super().name+".tile5"


class Five(Native):
    def build(self,refs,early=None):
        assert self.side==700 and early is None
        features=[];kept=[]
        for rgb in refs:
            x,_,empty=upload(self,rgb)
            features.append(x.clone())
            kept.append(empty.clone())
        return PeakBank(torch.stack(features),700,5),torch.stack(kept)


OLD="s700.b11"
NEW=Wider(700,11)
MENU=(Route(644,11),Route(672,11),Route(700,11),NEW,Route(784,11),TARGET)


def order(p,n):
    m=len(MENU)
    for phase in ("warm","forward","reverse"):
        for j in range(10 if phase=="warm" else n):
            i=n-j-1 if phase=="reverse" else j
            k=(P.index(p)+i)%m
            routes=MENU[k:]+MENU[:k]
            for r in (routes[::-1] if phase=="reverse" else routes):
                yield phase,r,i


def references(jobs,p,rows,h,refs):
    routes=paths(jobs)
    chosen={r:routes[r] for r in MENU if r!=NEW}
    expected=truth(p,chosen,[v["id"] for v in rows+h],[v["id"] for v in refs])
    expected[NEW.name]=expected[OLD]
    return expected


def run(jobs,p,stages,taps,fit,review,f):
    rows,h,_,refs=groups(p)
    expected=references(jobs,p,rows,h,refs)
    ref=[device_rgb(load_rgb(r)) for r in refs]
    fit_images=[device_rgb(load_rgb(r)) for r in rows[:16]]
    w=head(fit,p)
    service,init=timed(lambda:Service(stages,taps,ref,w,review))
    fitted,cost=timed(lambda:service.fit(fit_images))
    for r in MENU:
        np.testing.assert_array_equal(fitted[r.name],expected[r.name][0][:16])
        np.testing.assert_array_equal(service.banks[r][1].cpu().numpy(),expected[r.name][-1])
    assert torch.equal(service.banks[NEW][0].keys,service.banks[Route(700,11)][0].keys)
    del ref,fit_images
    dev=rows[16:]
    images=[load_rgb(r) for r in dev]
    mem=torch.cuda.memory_allocated()/2**20
    save(p+".json",dict(ids=[r["id"] for r in dev],train=[r["id"] for r in rows[:16]],
         refs=[r["id"] for r in refs],build=init,fit=cost,resident_mib=mem,setup=fitted))
    seen={};outputs={};count=0
    for phase,r,i in order(p,len(dev)):
        expired()
        (v,pixels,near,third),latency=request(lambda img:service(img,r),images[i])
        digest=nb=tap=None
        if v["flag"]:
            assert pixels.shape==(2048,) and pixels.dtype==np.int32
            digest=sha(pixels.tobytes())
            outputs.setdefault(digest,pixels)
            nb=sha(near.tobytes())
            tap=sha(third.tobytes())
        v.update(digest=digest,neighborhood=nb,tap=tap)
        verify(v,expected[r.name],i)
        assert seen.setdefault((r.name,i),v)==v
        evt=dict(product=p,id=dev[i]["id"],arm=r.name,index=i,phase=phase,**v,**latency,
                 above_mib=latency["peak_mib"]-mem)
        print(json.dumps(evt,allow_nan=False),file=f)
        count+=1
    f.flush()
    assert len(seen)==len(dev)*len(MENU)
    keys=sorted(outputs)
    save(p+".outputs.json",dict(digests=keys))
    np.save(OUT/(p+".outputs.npy"),np.stack([outputs[k] for k in keys]) if keys else np.empty((0,2048),np.int32))
    print(p,count,flush=True)
    return count


@torch.inference_mode()
def main():
    jobs=read(parents()[0])["sources"]
    src=read(jobs[0])
    engine=Review()
    with observe(),(OUT/"latency.jsonl").open("x") as log:
        t,init=timed(lambda:Small(src["asset"]))
        _,resize=timed(lambda:prepare(sorted({r.side for r in MENU})))
        (stages,taps),prep=timed(lambda:load(t,[r for r in MENU if r!=NEW]))
        wider,five=timed(lambda:Five(t,NEW))
        stages[NEW]=wider
        total=sum(run(jobs,p,stages,taps,src["fit"],engine,log) for p in P)
    assert total==len(MENU)*1072
    save("summary.json",dict(jobs=jobs,asset=src["asset"],fit=src["fit"],probe=False,products=P,
         keys=[r.name for r in MENU],routes={r.name:asdict(r) for r in MENU},compiler=engine.meta,
         programs=prep,extra=five,resize=resize,model=init,env=runtime(),events=total,batch=1,warm=10,
         boundary="PIL RGB to alert and int32[2048] host outputs, when positive. Interleaved. Excludes logging and IO."))


if __name__=="__main__":
    main()
