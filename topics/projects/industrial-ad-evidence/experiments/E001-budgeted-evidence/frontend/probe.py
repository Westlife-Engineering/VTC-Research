"""Cheap local anomaly maps on anonymous in-memory images, fit and dev only."""
import argparse
import json
import time
import cv2 as cv
import numpy as np
from common import (ROOT, OUT, PRODUCTS, EXPAND, sha, read_jsonl, product_rows,
                    paired, expired, save)
from roles.data import load_rgb

cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)
EXTRA = '7c89dfaf7ec3d2bbb6cef81b4c7b21d83e20ddc1d4dec3da6502ed79486c54ad'


def population(product):
    assert product in PRODUCTS+EXPAND
    data = product_rows(product, 'manifest' if product in PRODUCTS else 'extension', ('fit','dev'))
    path = ROOT/'roles/extra.jsonl'
    assert sha(path.read_bytes()) == EXTRA
    bank = [r for r in read_jsonl(path) if r['product']==product]
    query = data['fit']+data['dev']
    assert all(r['role']=='extra' and r['e003']=='train' for r in bank)
    assert [r['p0_rank'] for r in bank]==list(range(1,9))
    assert len(data['fit'])==16 and all(r.get('cohort')!='transfer' for r in bank+query)
    assert len({r['group'] for r in bank+query})==len(bank+query)
    return bank,query


def gray(image, side):
    return cv.cvtColor(cv.resize(image,(side,side),interpolation=cv.INTER_AREA),
                       cv.COLOR_RGB2GRAY).astype(np.float32)


def grid(m):
    size=m.shape[0]//24
    return m.reshape(24,size,24,size).max((1,3)).reshape(-1)


def blur(x,sigma):
    return cv.GaussianBlur(x,(0,0),sigmaX=sigma)


def band(x):
    return x-blur(x,2)


def envelope(fields, radius):
    lo=np.minimum.reduce(fields)
    hi=np.maximum.reduce(fields)
    kernel=np.ones((2*radius+1,)*2,np.uint8)
    return cv.erode(lo,kernel),cv.dilate(hi,kernel)


def diff(x, env):
    lo,hi=env
    return np.maximum(np.maximum(x-hi,lo-x),0)


def phase(x):
    z=cv.dft(x,flags=cv.DFT_COMPLEX_OUTPUT)
    z/=np.maximum(cv.magnitude(z[:,:,0],z[:,:,1]),1e-5)[:,:,None]
    return cv.idft(z,flags=cv.DFT_REAL_OUTPUT|cv.DFT_SCALE)


def prepare(bank,side):
    x=[gray(im,side) for im in bank]
    d=[band(a) for a in x]
    r=side//48
    return [envelope(x,0), envelope(x,r), envelope(d,0), envelope(d,r)]


def probe(image,side,env):
    x=gray(image,side)
    d=band(x)
    g=cv.magnitude(cv.Sobel(x,-1,1,0),cv.Sobel(x,-1,0,1))
    fields={'edge':g, 'band':d,'phase':phase(x),'light':diff(x,env[0]),
            'light_local':diff(x,env[1]),'detail':diff(d,env[2]),'detail_local':diff(d,env[3])}
    return {k:grid(blur(v*v,1.5))**.5 for k,v in fields.items()}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('product',choices=PRODUCTS+EXPAND)
    ap.add_argument('side',type=int,choices=(384,768))
    args=ap.parse_args()
    bank,query=population(args.product)
    save('selection.json',dict(product=args.product,side=args.side,extra_sha256=EXTRA,
                              bank=[r['id'] for r in bank],ids=[r['id'] for r in query]))
    ref=[np.array(load_rgb(r)) for r in bank]
    t=time.perf_counter()
    env=prepare(ref,args.side)
    setup=time.perf_counter()-t
    recs,fields=[],[]
    with (OUT/'predictions.jsonl').open('x') as f:
        for row in query:
            expired()
            im=np.array(load_rgb(row))
            start=time.perf_counter_ns()
            maps=probe(im,args.side,env)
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
    save('summary.json',dict(config=vars(args),n=len(recs),opencv=cv.__version__,threads=cv.getNumThreads(),
                            bank_seconds=setup,bank_bytes=sum(x.nbytes for pair in env for x in pair),
                            mean_all_ms=float(np.mean([r['ms'] for r in recs]))))


if __name__=='__main__':
    main()
