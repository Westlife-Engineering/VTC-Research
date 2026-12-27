"""T6c. Fresh host RGB to synchronized device uint8 HWC, one request at a time."""
import json
import time
import numpy as np
from PIL import Image
import torch
from common import OUT,PRODUCTS,EXPAND,expired,save
from fastpixels import SIDES,device_rgb,prepare,resize
from fastpixels.check import population,Four
from fastpixels.probe import runtime
from roles.data import load_rgb
from scorecard import parents,read
from timing import observe

METHODS=("PIL","PIL4","GPU")


def upload(im):
    return torch.from_numpy(np.array(im,copy=True)).to("cuda")


def score(im,side,method,pool):
    if method=="GPU":
        return resize(device_rgb(im),side)
    if method=="PIL":
        return upload(im.resize((side,side),Image.Resampling.BICUBIC))
    assert method=="PIL4"
    return upload(pool(im,side))


def requests(n,phase):
    order=list(range(n))
    arms=[(s,m) for s in SIDES for m in METHODS]
    if phase=="reverse":
        order.reverse()
        arms.reverse()
    if phase=="warm":
        order=order[:10]
    for j in order:
        for s,k in arms:
            yield j,s,k


def measure(call):
    torch.cuda.synchronize()
    t=time.perf_counter_ns()
    c=time.process_time_ns()
    result=call()
    torch.cuda.synchronize()
    wall=(time.perf_counter_ns()-t)*1.e-6
    cpu=(time.process_time_ns()-c)*1.e-6
    return result,wall,cpu


@torch.inference_mode()
def main():
    prior=parents()[0]
    checked=read(prior)
    assert checked["n"]==506 and not any(v for q in checked["different"].values() for v in q.values())
    assert json.loads(json.dumps(runtime()))==read(prior,"environment.json")
    samples=population()
    with observe(),(OUT/"latency.jsonl").open("x") as f:
        t=time.perf_counter_ns()
        torch.cuda.init()
        torch.cuda.synchronize()
        init=(time.perf_counter_ns()-t)*1.e-6
        _,pre,pre_cpu=measure(prepare)
        def warm():
            p=Four()
            p(load_rgb(samples[0]),392)
            return p
        pool,pil,pil_cpu=measure(warm)
        count=0
        try:
            for name in PRODUCTS+EXPAND:
                sub=[x for x in samples if x["product"]==name]
                images=list(map(load_rgb,sub))
                for phase in ("warm","forward","reverse"):
                    for j,s,k in requests(len(sub),phase):
                        expired()
                        im=images[j]
                        torch.cuda.reset_peak_memory_stats()
                        q,ms,cpu=measure(lambda:score(im,s,k,pool))
                        assert q.is_contiguous() and q.is_cuda and q.dtype==torch.uint8 and q.shape==(s,s,3)
                        peak=torch.cuda.max_memory_allocated()/2**20
                        record=dict(product=name,id=sub[j]["id"],phase=phase,side=s,method=k,ms=ms,cpu_ms=cpu,
                                    peak_mib=peak,reserved_mib=torch.cuda.memory_reserved()/2**20)
                        print(json.dumps(record),file=f)
                        del q
                        count+=1
                    f.flush()
                    print(name,phase,count)
                del images
        finally:
            pool.close()
    assert count==1072*len(SIDES)*3
    save("summary.json",dict(source=prior,sizes=SIDES,methods=METHODS,n=506,calls=count,batch=1,warm=10,
                             init_ms=init,jit_ms=pre,jit_cpu_ms=pre_cpu,pool_ms=pil,pool_cpu_ms=pil_cpu,
                             settings="Device-ready contiguous RGB, synchronize, no overlap. PIL4 startup includes one decode."))


if __name__=="__main__":
    main()
