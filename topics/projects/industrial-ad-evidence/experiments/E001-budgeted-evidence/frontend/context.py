"""Factor spatial tolerance, brightness and local contrast under integer first downsampling."""
import argparse
import time
import json
import numpy as np
from common import PRODUCTS,EXPAND,OUT,expired,paired,save
from frontend.probe import cv,load_rgb,population,envelope,diff,blur,EXTRA


def channels(image,side):
    small=cv.resize(image,((256 if side==240 else 512),)*2,interpolation=cv.INTER_AREA)
    frame=cv.resize(small,(side,side),interpolation=cv.INTER_LINEAR)
    y,cr,cb=cv.split(cv.cvtColor(frame,cv.COLOR_RGB2YCrCb))
    x=y.astype(np.float32)
    mean=np.float32(cv.mean(x)[0])
    return dict(lum=x,centered=x-mean,contrast=x-cv.blur(x,(side//12+1,)*2),
                red=cr.astype(np.float32),blue=cb.astype(np.float32)),mean


def prepare(images,side):
    values,means=zip(*(channels(im,side) for im in images))
    env={k:envelope([v[k] for v in values],side//48) for k in values[0]}
    return env,np.mean(means)


def measure(m,side):
    z=blur(m*m,1.5)
    n=side//24
    return np.sqrt(cv.dilate(z,np.ones((n,n),np.uint8),anchor=(0,0))[::n,::n]).reshape(-1)


def infer(image,side,bank):
    env,center=bank
    features,mean=channels(image,side)
    values={k:measure(diff(x,env[k]),side) for k,x in features.items()}
    values['gray_mean']=np.full(576,abs(mean-center),np.float32)
    frame=np.ones((24,24),bool)
    frame[3:-3,3:-3]=False
    values['rim']=np.where(frame.reshape(-1),values['lum'],0)
    values['middle']=np.where(frame.reshape(-1),0,values['lum'])
    values['color']=np.hypot(values.pop('red'),values.pop('blue'))
    return values


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('product',choices=PRODUCTS+EXPAND)
    ap.add_argument('side',type=int,choices=(240,384))
    args=ap.parse_args()
    bank,query=population(args.product)
    save('selection.json',dict(product=args.product,side=args.side,extra_sha256=EXTRA,
                               bank=[r['id'] for r in bank],ids=[r['id'] for r in query]))
    ref=[np.array(load_rgb(r)) for r in bank]
    env=prepare(ref,args.side)
    recs,fields=[],[]
    with (OUT/'predictions.jsonl').open('x') as f:
        for row in query:
            expired()
            im=np.array(load_rgb(row))
            start=time.perf_counter_ns()
            maps=infer(im,args.side,env)
            elapsed=(time.perf_counter_ns()-start)/1e6
            tensor=np.stack(list(maps.values()))
            assert np.isfinite(tensor).all() and tensor.shape==(len(maps),576)
            rec=dict(id=row['id'],product=row['product'],role=row['role'],ms=elapsed)
            fields.append(tensor)
            recs.append(rec)
            print(json.dumps(rec),file=f)
    paired(recs,query)
    save('channels.json',list(maps))
    np.save(OUT/'distances.npy',np.stack(fields),allow_pickle=False)
    save('summary.json',dict(config=vars(args),n=len(recs),opencv=cv.__version__,
                            mean_all_ms=float(np.mean([r['ms'] for r in recs]))))


if __name__=='__main__':
    main()
