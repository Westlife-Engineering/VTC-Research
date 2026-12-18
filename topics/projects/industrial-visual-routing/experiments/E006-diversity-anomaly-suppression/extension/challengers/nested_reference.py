"""Reference-only location/scale for three-block A. No self image in any fit."""
import argparse
import functools
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from safetensors.torch import load_file

from common6 import DS, R, cohort, hashfile, keyset, load, put, require
from contract6 import bank_source
from features6 import normalize, tensor_hash
from verification.archived import install

DIR=Path(__file__).resolve().parent
sys.path.insert(0,str(DIR.parent))
from adaptive.normal_support import AR, LAYERS, reference, stable_array

INDEX=R/'extension/challengers/scales'


def layer_context(x):
    """For each directed patch-to-image pair, store the maximum patch similarity."""
    n,patches,_=x.shape
    require(n>=3 and patches%4==0 and x.device.type=='cpu' and x.dtype==torch.float32,
            'need three or more complete images')
    d=torch.full((n,n,patches),-torch.inf,dtype=torch.float32)
    for i in range(n):
        for j in range(i):
            gram=x[i]@x[j].T
            d[i,j]=gram.amax(dim=1)
            d[j,i]=gram.amax(dim=0)
    for held in (None,*range(n)):
        if held is None:
            selected=d
        else:
            ids=torch.arange(n)
            ids=ids[ids!=held]
            selected=d.index_select(0,ids).index_select(1,ids)
        v=selected.amax(dim=1)
        require(torch.isfinite(v).all(),'empty leave-one-out normal library')
        yield (1-v.clamp_(-1,1)).view(len(v),patches//4,4).amax(2).numpy()


def scale(x):
    x=x.astype(np.float64)
    mid=np.median(x)
    return np.array([mid,max(1.e-8,np.median(np.abs(x-mid)))],np.float64)


def check():
    """Slow, independent nested query to all allowed reference rows."""
    gen=torch.Generator().manual_seed(697)
    x=normalize(torch.randn(5,16,33,generator=gen))
    for held,values in enumerate(layer_context(x),start=-1):
        src=[i for i in range(len(x)) if i!=held]
        rows=[]
        for i in src:
            others=x[[j for j in src if j!=i]].flatten(0,1)
            worst=(1-(x[i]@others.T).amax(1).clamp(-1,1)).view(-1,4).amax(1)
            rows.append(worst.numpy())
        np.testing.assert_allclose(values,rows,rtol=0,atol=1.e-6)
        np.testing.assert_allclose(scale(values),scale(np.stack(rows)),rtol=0,atol=2.e-6)
    np.testing.assert_array_equal(scale(np.zeros(4)),[0,1.e-8])


def paths(ds,cat):
    p=INDEX/f'{ds}-{cat}'
    return p/'scales.npy',p/'accepted.json'


def identities(ds,cat):
    refs=cohort(ds,'cal')[0][cat]
    return dict(dataset=ds,category=cat,n=len(refs),order=keyset(refs),
                reference=hashfile(AR/'library'/f'{ds}-{cat}'/'accepted.json'),
                script=hashfile(__file__))


@functools.lru_cache(maxsize=28)
def read(ds,cat):
    x,r=paths(ds,cat)
    a=load(r)
    require(all(a[k]==v for k,v in identities(ds,cat).items())
            and a['sha256']==hashfile(x),'nested scales drift')
    m=np.load(x,allow_pickle=False)
    require(m.shape==(a['n']+1,3,2) and m.dtype==np.float64 and
            np.isfinite(m).all() and (m[:,:,1]>0).all(),'nested scales layout')
    m.setflags(write=False)
    return m


@torch.inference_mode()
def compute(ds,cat,stamp,verify):
    begin,start=time.time(),time.process_time()
    stats,receipt=paths(ds,cat)
    if receipt.exists() and not verify:
        read(ds,cat)
        print('retained',ds,cat)
        return
    normal=reference(ds,cat)
    n=len(normal)
    folder,identity=bank_source(ds,cat,stamp)
    spec=load(folder/'bank.json')
    require(hashfile(folder/'bank.json')==identity and spec['protocol']==stamp
            and spec['sha256']==hashfile(folder/'bank.safetensors')
            and spec['keyset']==identities(ds,cat)['order'],'nested bank binding')
    data=load_file(str(folder/'bank.safetensors'),device='cpu')
    by_holdout=np.empty((n+1,3,2),dtype=np.float64)
    for b,k in enumerate(LAYERS):
        x=data[f'layer{k}']
        require(tensor_hash(x)==spec['tensors'][f'layer{k}']['sha']
                and x.shape==(2304*n,1280),'layer drift')
        for t,f in enumerate(layer_context(normalize(x).view(n,2304,1280))):
            if t==0:
                np.testing.assert_array_equal(f,normal[:,b+1])
            by_holdout[t,b]=scale(f)
    info=dict(**identities(ds,cat),sha256=stable_array(stats,by_holdout,verify),
              parent=stamp,bank=spec['sha256'],threads=torch.get_num_threads())
    if not verify and not receipt.exists():
        put(receipt,dict(**info,start=begin,end=time.time(),cpu_seconds=time.process_time()-start))
    cached=load(receipt)
    require(all(cached[k]==v for k,v in info.items()),'nested rebuild')
    np.testing.assert_array_equal(read(ds,cat),by_holdout)
    print('verified' if verify else 'generated',ds,cat,n,'wall',time.time()-begin,
          'cpu',time.process_time()-start,flush=True)


if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('--verify',action='store_true')
    verify=arg.parse_args().verify
    require(os.environ['CUDA_VISIBLE_DEVICES']=='' and not torch.cuda.is_initialized(),'CPU only')
    check()
    parent=install()
    for dataset in ('KSDD2',*DS[:2]):
        for category in sorted(cohort(dataset,'cal')[0]):
            compute(dataset,category,parent,verify)
    print('all nested normal fits checked',time.time(),flush=True)
