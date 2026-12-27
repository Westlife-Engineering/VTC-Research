"""Low-cost scalar and grid map from a precomputed normal luminance envelope."""
import argparse
import json
import time
import numpy as np
from common import PRODUCTS, EXPAND, OUT, save,paired,expired
from frontend.probe import population,load_rgb,gray,blur,envelope,diff,grid,cv,EXTRA


def normal(ref,side):
    return envelope([gray(im,side) for im in ref],side//48)


def infer(image,side,env):
    x=gray(image,side)
    r=diff(x,env)
    power=blur(r*r,1.5)
    n=side//24
    pools=cv.dilate(power,np.ones((n,n),np.uint8),anchor=(0,0))[::n,::n]
    m=np.sqrt(pools.reshape(-1))
    s=float(np.partition(m,-2)[-2:].mean())
    return s,m


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('product',choices=PRODUCTS+EXPAND)
    ap.add_argument('side',type=int,choices=[192,384,768])
    args=ap.parse_args()
    bank,query=population(args.product)
    save('selection.json',dict(product=args.product,side=args.side,extra_sha256=EXTRA,
                               bank=[r['id'] for r in bank],ids=[r['id'] for r in query]))
    ref=[np.array(load_rgb(r)) for r in bank]
    start=time.perf_counter()
    env=normal(ref,args.side)
    setup=time.perf_counter()-start
    for r in query[:10]:
        image=np.array(load_rgb(r))
        s,m=infer(image,args.side,env)
        d=diff(gray(image,args.side),env)
        assert np.array_equal(m,np.sqrt(grid(blur(d*d,1.5))))
    recs,fields=[],[]
    with (OUT/'predictions.jsonl').open('x') as f:
        for row in query:
            expired()
            im=np.array(load_rgb(row))
            start=time.perf_counter_ns()
            s,m=infer(im,args.side,env)
            elapsed=(time.perf_counter_ns()-start)/1e6
            assert np.isfinite(m).all() and m.shape==(576,)
            rec=dict(id=row['id'],product=row['product'],role=row['role'],ms=elapsed,score=s)
            fields.append(m[None])
            recs.append(rec)
            print(json.dumps(rec),file=f)
    paired(recs,query)
    save('channels.json',['light_local'])
    np.save(OUT/'distances.npy',np.stack(fields),allow_pickle=False)
    ms=np.array([r['ms'] for r in recs])
    save('summary.json',dict(config=vars(args),n=len(recs),opencv=cv.__version__,threads=cv.getNumThreads(),
                            bank_seconds=setup,bank_bytes=sum(x.nbytes for x in env),
                            mean_all_ms=float(ms.mean()),p50=float(np.median(ms)),p95=float(np.quantile(ms,.95))))


if __name__=='__main__':
    main()
