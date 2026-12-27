"""Z04. CPU timing of RGB -> RGB only; same decoded PIL objects for each branch."""
import json
import time
import numpy as np
from PIL import Image
from common import OUT,expired,product_rows,PRODUCTS,save,sha
from roles.data import load_rgb
from scorecard import parents,read,table
from warp.raster import Resample,SIDE,inverse
from warp.geometry import P,ARMS

KEYS=("pil","uniform","stable")


def ramp(grids):
    y,x=np.indices((1024,1024))
    z=np.stack([y//4,x//4,x//8+y//8],axis=-1)
    im=Image.fromarray(z.astype(np.uint8))
    checks=[]
    for p in P:
        for k in ARMS:
            g=np.array(grids[p][k])
            rgb=np.asarray(Resample(g)(im)).astype(float)
            yy,xx=[256*inverse(d,(np.arange(SIDE)+.5)/SIDE)-.5 for d in g]
            dy=abs(rgb[:,:,0]-yy[:,None]).max()
            dx=abs(rgb[:,:,1]-xx[None,:]).max()
            assert max(dy,dx)<1.1,(p,k,dy,dx)
            checks.append(dict(product=p,arm=k,y=dy,x=dx))
    return checks


def main():
    root=parents()[0]
    grids=read(root,"grid.json")
    checks=ramp(grids)
    by_key={k:[] for k in KEYS}
    with (OUT/"events.jsonl").open("x") as f:
        for p in P:
            rows=product_rows(p,"manifest" if p in PRODUCTS else "extension",roles=("dev",))["dev"]
            rows=sorted(rows,key=lambda v:sha(("Z04/42/"+v["id"]).encode()))
            funcs={k:Resample(np.array(grids[p][k])) for k in KEYS[1:]}
            funcs["pil"]=lambda im:im.resize((SIDE,SIDE),Image.Resampling.BICUBIC)
            images=[load_rgb(r) for r in rows]
            cache={}
            for stage in ("warm","forward","reverse"):
                for k in (KEYS[::-1] if stage=="reverse" else KEYS):
                    expired()
                    fn=funcs[k]
                    seq=list(range(len(rows)))
                    if stage=="warm":
                        seq=seq[:10]
                    elif stage=="reverse":
                        seq.reverse()
                    for j in seq:
                        src=images[j]
                        ti=time.process_time_ns()
                        st=time.perf_counter_ns()
                        result=fn(src)
                        ms=(time.perf_counter_ns()-st)*1e-6
                        cpu=(time.process_time_ns()-ti)*1e-6
                        digest=sha(result.tobytes())
                        del result
                        idx=rows[j]["id"]
                        key=("stable" if k=="stable" else "uniform",idx)
                        assert cache.setdefault(key,digest)==digest
                        event=dict(product=p,id=idx,arm=k,stage=stage,ms=ms,cpu=cpu,pixels=digest)
                        if stage!="warm":
                            by_key[k].append(event)
                        print(json.dumps(event),file=f)
                    f.flush()
            print(p,len(rows),flush=True)
    summary=[]
    for k,events in by_key.items():
        assert len(events)==1012 and len({(e["stage"],e["id"]) for e in events})==1012
        for p in (*P,"all"):
            part=[e for e in events if p=="all" or e["product"]==p]
            vals=np.array([e["ms"] for e in part])
            summary.append(dict(product=p,arm=k,n=len(part),total_ms=vals.sum(),mean_ms=vals.mean(),
                                p50_ms=np.median(vals),p95_ms=np.percentile(vals,95),
                                mean_cpu_ms=np.mean([e["cpu"] for e in part]),
                                forward_ms=np.mean([e["ms"] for e in part if e["stage"]=="forward"]),
                                reverse_ms=np.mean([e["ms"] for e in part if e["stage"]=="reverse"])))
    table("cost.csv",summary)
    save("summary.json",dict(geometry=root,scope="B1 CPU RGB->RGB; no GPU timing or decode",warm=180,requests=3036,
                              checks=checks,arms=KEYS,products=P))


if __name__=="__main__":
    main()
