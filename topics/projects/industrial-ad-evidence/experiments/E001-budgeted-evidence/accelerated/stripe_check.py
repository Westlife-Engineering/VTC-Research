"""CPU-only PIL exactness and process-time controls."""
import argparse
import json
import time
import numpy as np
import PIL
from PIL import Image
from common import OUT,PRODUCTS,EXPAND,expired,save,sha,product_rows
from roles.data import load_rgb
from accelerated.stripes import Stripes


def samples(probe):
    rng=np.random.default_rng(70)
    y,x=np.indices((1024,1024))
    for i,v in enumerate([rng.integers(0,256,(1024,1024,3),dtype=np.uint8),
                         np.stack([x%256,y%256,255*((x+y)%2)],-1).astype(np.uint8),
                         np.stack([(y%256==0)*255,(y%256==255)*255,(x%256==0)*255],-1).astype(np.uint8)]):
        yield "synthetic",str(i),Image.fromarray(v)
    for p in PRODUCTS+EXPAND:
        rows=product_rows(p,"manifest" if p in PRODUCTS else "extension",roles=("dev",))["dev"]
        rows=sorted(rows,key=lambda r:sha(("M05/856/"+r["id"]).encode()))
        for r in (rows[:10] if probe else rows):
            yield p,r["id"],load_rgb(r)
        if probe:
            break


def stat(a):
    return dict(n=len(a),mean=float(np.mean(a)),p50=float(np.median(a)),p95=float(np.percentile(a,95)))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--probe",action="store_true")
    args=ap.parse_args()
    methods={1:lambda im,s:im.resize((s,s),Image.Resampling.BICUBIC),2:Stripes(2),4:Stripes(4)}
    records=[]
    with (OUT/"pil.jsonl").open("x") as f:
        for p,ident,im in samples(args.probe):
            expired()
            for side in (392,672):
                expected=methods[1](im,side).tobytes()
                for phase in ("forward","reverse"):
                    for k in ([1,2,4] if phase=="forward" else [4,2,1]):
                        clock=time.process_time_ns()
                        t=time.perf_counter_ns()
                        result=methods[k](im,side)
                        wall=(time.perf_counter_ns()-t)*1.e-6
                        cpu=(time.process_time_ns()-clock)*1.e-6
                        actual=result.tobytes()
                        diff=0 if actual==expected else int(np.count_nonzero(
                            np.frombuffer(actual,np.uint8)!=np.frombuffer(expected,np.uint8)))
                        rec=dict(product=p,id=ident,side=side,phase=phase,workers=k,ms=wall,cpu_ms=cpu,
                                 diff=diff,actual=sha(actual),expected=sha(expected))
                        print(json.dumps(rec,allow_nan=False),file=f)
                        records.append(rec)
            f.flush()
    for j in (2,4):
        methods[j].close()
    summaries=[]
    for side in (392,672):
        for j in methods:
            rows=[r for r in records if r["side"]==side and r["workers"]==j and r["product"]!="synthetic"]
            summary=dict(side=side,workers=j,wall=stat([r["ms"] for r in rows]),
                         cpu=stat([r["cpu_ms"] for r in rows]),changed=sum(r["diff"]>0 for r in rows))
            summaries.append(summary)
            print(summary)
    save("summary.json",dict(pillow=PIL.__version__,probe=args.probe,summaries=summaries,
                             rows=len(records),max_byte_count=max(r["diff"] for r in records)))


if __name__=="__main__":
    main()
