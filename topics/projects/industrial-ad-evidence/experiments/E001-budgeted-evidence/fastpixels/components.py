"""T6d. Single-query diagnostics. Split stages synchronize deliberately."""
import json
import numpy as np
import torch
from common import OUT,expired,save
from timing import observe
from fastpixels import device_rgb,prepare,resize,SIDES
from fastpixels.bench import measure
from fastpixels.check import population
from roles.data import load_rgb
from scorecard import parents,read


@torch.inference_mode()
def main():
    probe=parents()[0]
    assert read(probe)["requests"]==4048
    rows=population()
    count=0
    with observe(),(OUT/"parts.jsonl").open("x") as f:
        prepare()
        a,b=(torch.cuda.Event(enable_timing=True) for _ in range(2))
        def record(call,name,side):
            nonlocal count
            obj,ms,cpu=measure(call)
            ev=dict(product=row["product"],id=row["id"],phase=phase,name=name,side=side,ms=ms,cpu_ms=cpu)
            if name=="resize":
                ev["event_ms"]=a.elapsed_time(b)
            print(json.dumps(ev),file=f)
            count+=1
            return obj
        def compute(s):
            a.record()
            out=resize(device,s)
            b.record()
            return out
        for phase in ("warm","forward","reverse"):
            items=rows[:10] if phase=="warm" else rows if phase=="forward" else rows[::-1]
            for row in items:
                expired()
                image=load_rgb(row)
                src=record(lambda:torch.from_numpy(np.array(image,copy=True)),"pack",1024)
                device=record(lambda:src.to("cuda"),"upload",1024)
                actual=record(lambda:device_rgb(image),"current",1024)
                assert torch.equal(actual,device)
                for s in SIDES if phase!="reverse" else SIDES[::-1]:
                    q=record(lambda:compute(s),"resize",s)
                    assert q.shape==(s,s,3)
            f.flush()
            print(phase,count)
    assert count==1022*(3+len(SIDES))
    save("summary.json",dict(source=probe,n=506,requests=count,sides=SIDES,warm=10,
                             note="Stage-local synchronization. Event ms includes any host starvation between two kernels."))


if __name__=="__main__":
    main()
