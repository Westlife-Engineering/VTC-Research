"""Raw, label-free visual summaries of the 24 by 24 cell grid, as CPU input for P7."""
import argparse
import os
import sys
from pathlib import Path
import resource
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image
from common6 import DS, R, check_image, cohort, digest, hashfile, keyset, load, put, require
from verification.archived import install

DIR=Path(__file__).resolve().parent
RUN=R/'extension/response_model'
OUT=DIR/'results'
for part in (DIR.parent,DIR.parent/'local_reference',DIR.parent/'adaptive'):
    sys.path.insert(0,str(part))
from normal_support import stable_array

DIM=('red','green','blue','sat','gray','std','edge_x','edge_y','laplacian',
     'dark','light','local','ring','chroma','quarters','max_gradient')
SPLITS=tuple((d,s) for s in ('refs','dev','cal','test') for d in DS if s!='dev' or d=='KSDD2')


def tiles(x):
    return x.reshape(24,28,24,28).transpose(0,2,1,3)


def mean(x):
    return tiles(x).mean((2,3))


def neighbor_change(x):
    pad=np.pad(x,1,mode='edge')
    return x-(pad[1:-1,:-2]+pad[1:-1,2:]+pad[2:,1:-1]+pad[:-2,1:-1])*.25


def describe(image):
    rgb=np.asarray(image.resize((672,672),Image.Resampling.BICUBIC),dtype=np.float32)/255.
    r,g,b=rgb.transpose(2,0,1)
    gray=.299*r+.587*g+.114*b
    sat=np.maximum(np.maximum(r,g),b)-np.minimum(np.minimum(r,g),b)
    intensity=tiles(gray)
    bright=intensity.mean((2,3))
    gray14=gray.reshape(48,14,48,14).mean((1,3))
    fine=gray14.reshape(24,2,24,2)
    pad=np.pad(gray,((0,1),(0,1)),mode='edge')
    dx=np.abs(gray-pad[:-1,1:])
    dy=np.abs(gray-pad[1:,:-1])
    lap=np.abs(neighbor_change(gray))
    result=np.stack([mean(r),mean(g),mean(b),mean(sat),bright,intensity.std((2,3)),
                     mean(dx),mean(dy),mean(lap),bright-intensity.min((2,3)),
                     intensity.max((2,3))-bright,neighbor_change(bright),
                     np.abs(neighbor_change(bright)),np.abs(neighbor_change(mean(sat))),
                     fine.max((1,3))-fine.min((1,3)),tiles(dx+dy).max((2,3))],axis=-1)
    require(result.shape==(24,24,len(DIM)) and result.dtype==np.float32 and np.isfinite(result).all(),
            'bad appearance features')
    return result.reshape(576,-1)


def task(item):
    start=time.process_time()
    values=describe(check_image(item))
    return values,time.process_time()-start


def inputs(ds,split):
    require((ds,split) in SPLITS,'unknown split')
    ref,q=cohort(ds,'cal' if split=='refs' else split)
    if split=='refs':
        return [item for cat in sorted(ref) for item in ref[cat]]
    require(not {s['group_id'] for s in q}&{s['group_id'] for c in ref.values() for s in c},
            'overlap with reference images')
    return q


def where(ds,split):
    return RUN/'appearance'/f'{ds}-{split}'


def evidence(ds,split,query):
    return dict(dataset=ds,split=split,source=hashfile(__file__),signature=keyset(query),
                n=len(query),columns=list(DIM),side=672,interpolation='PIL.BICUBIC')


def read(ds,split):
    out=where(ds,split)
    info=load(out/'accepted.json')
    name=out/'data.npy'
    require(info['sha256']==hashfile(name) and
            all(info[k]==v for k,v in evidence(ds,split,inputs(ds,split)).items()),'appearance binding')
    values=np.load(name,allow_pickle=False,mmap_mode='r')
    require(values.shape==(info['n'],576,len(DIM)) and values.dtype==np.float32,'appearance shape')
    return values


def build(pool,ds,split,verify):
    dest=where(ds,split)
    info=dest/'accepted.json'
    if info.exists() and not verify:
        read(ds,split)
        print('retained',ds,split,flush=True)
        return
    query=inputs(ds,split)
    start=time.time()
    cpu=time.process_time()
    out=np.empty((len(query),576,len(DIM)),dtype=np.float32)
    work=0.
    for i,(arr,elapsed) in enumerate(pool.map(task,query,chunksize=8)):
        out[i]=arr
        work+=elapsed
        if (i+1)%1000==0:
            print('cached',ds,split,i+1,round(time.time()-start,2),flush=True)
    expected=evidence(ds,split,query)
    expected['sha256']=stable_array(dest/'data.npy',out,verify)
    if not verify and not info.exists():
        put(info,dict(**expected,start=start,end=time.time(),worker_cpu=work,
                      parent_cpu=time.process_time()-cpu))
    require(all(load(info)[k]==v for k,v in expected.items()),'appearance rebuild')
    np.testing.assert_array_equal(read(ds,split),out)
    print('verified',ds,split,len(query),digest(expected),'worker_cpu',round(work,3),
          'seconds',round(time.time()-start,2),flush=True)


def run(workers,verify):
    require(os.environ['CUDA_VISIBLE_DEVICES']=='' and 1<=workers<=12,'CPU only')
    install()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for ds,split in SPLITS:
            build(pool,ds,split,verify)
    times=resource.getrusage(resource.RUSAGE_CHILDREN)
    print('workers',times.ru_utime+times.ru_stime,'parent',time.process_time(),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=6)
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    run(args.workers,args.verify)
