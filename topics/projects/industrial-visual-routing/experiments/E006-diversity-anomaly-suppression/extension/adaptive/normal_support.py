"""Only the fixed normal libraries. Leave entire source images out of the search."""
import argparse
import io
import os
from pathlib import Path
import time

import numpy as np
import torch
from safetensors.torch import load_file

from common6 import (DS, HERE, R, cohort, digest, hashfile, keyset, load, publish, put, require, sha)
from contract6 import bank_source
from features6 import normalize, tensor_hash
from verification.archived import install

HERE_A=HERE/'extension/adaptive'
AR=R/'extension/adaptive'
LAYERS=(8,16,24)
MAP_ORDER=('a0',*(f'a2_block{i}' for i in LAYERS))


def stable_array(path,arr,verify=False):
    fp=io.BytesIO()
    np.save(fp,arr,allow_pickle=False)
    raw=fp.getvalue()
    if not path.exists() and not verify:
        path.parent.mkdir(parents=True,exist_ok=True)
        tmp=path.with_name(f'.{path.name}.{time.time_ns()}')
        tmp.write_bytes(raw)
        tmp.chmod(0o400)
        publish(tmp,path)
    require(sha(raw)==hashfile(path),'array drift '+str(path))
    return sha(raw)


def leave_image_out(x):
    """For a pair of distinct images one GEMM updates both directed maxima."""
    require(x.dtype==torch.float32 and x.ndim==3 and 2<=len(x)<=32 and x.shape[1]%4==0,'bank')
    best=torch.full(x.shape[:2],-torch.inf,dtype=x.dtype)
    for i in range(len(x)):
        for j in range(i):
            gram=x[i] @ x[j].T
            torch.maximum(best[i],gram.amax(dim=1),out=best[i])
            torch.maximum(best[j],gram.amax(dim=0),out=best[j])
            del gram
    require(torch.isfinite(best).all(),'incomplete similarity')
    return (1-best.clamp(-1,1)).reshape(len(x),-1,4).amax(dim=2).numpy()


def self_test():
    gen=torch.Generator().manual_seed(21)
    for n in (2,3,5):
        x=normalize(torch.randn(n,24,11,generator=gen))
        z=x.flatten(0,1)
        sim=z @ z.T
        for i in range(n):
            sim[24*i:24*(i+1),24*i:24*(i+1)]=-torch.inf
        chk=(1-sim.amax(dim=1).clamp(-1,1)).view(n,6,4).amax(dim=2)
        np.testing.assert_allclose(leave_image_out(x),chk.numpy(),rtol=0,atol=1.e-6)
    x=torch.eye(3)[:,None,:].expand(-1,4,-1)
    np.testing.assert_array_equal(leave_image_out(x),np.ones((3,1)))


def reference(ds,cat):
    p=AR/'library'/f'{ds}-{cat}'
    rec=load(p/'accepted.json')
    refs=cohort(ds,'cal')[0][cat]
    path=p/'normal.npy'
    require(rec['dataset']==ds and rec['category']==cat and rec['order']==keyset(refs)
            and rec['sources']==hashfile(__file__) and rec['maps']==list(MAP_ORDER)
            and hashfile(path)==rec['sha256'],'reference drift')
    data=np.load(path,allow_pickle=False)
    require(data.shape==(len(refs),len(MAP_ORDER),576) and data.dtype==np.float32 and
            np.isfinite(data).all() and data.min()>=0 and data.max()<=2,'normal array')
    return data


@torch.inference_mode()
def calculate(ds,cat,stamp,verify):
    start=time.time()
    cpu=time.process_time()
    refs=cohort(ds,'cal')[0][cat]
    n=len(refs)
    require(all(r['split']=='dev' and not r['gold'] and r['official']=='train' for r in refs)
            and n==len({r['group_id'] for r in refs}),'must leave each group out')
    folder,h=bank_source(ds,cat,stamp)
    spec=load(folder/'bank.json')
    out=AR/'library'/f'{ds}-{cat}'
    receipt=out/'accepted.json'
    require(hashfile(folder/'bank.json')==h and spec['protocol']==stamp and
            spec['keyset']==keyset(refs) and hashfile(folder/'bank.safetensors')==spec['sha256'],
            'normal input drift')
    if receipt.exists() and not verify:
        reference(ds,cat)
        require(load(receipt)['bank']==spec['sha256'],'bank changed')
        print('retained',ds,cat,time.time(),flush=True)
        return
    data=load_file(str(folder/'bank.safetensors'),device='cpu')
    lists=[data['loo'].numpy().reshape(n,576)]
    for layer in LAYERS:
        x=data[f'layer{layer}']
        require(tensor_hash(x)==spec['tensors'][f'layer{layer}']['sha'] and
                x.shape==(2304*n,1280),'layer dimensions')
        z=normalize(x).view(n,2304,1280)
        lists.append(leave_image_out(z))
        print('normal',ds,cat,layer,n,round(time.time()-start,3),flush=True)
        del z
    matrix=np.stack(lists,axis=1)
    info=dict(dataset=ds,category=cat,references=n,order=keyset(refs),parent=stamp,
              bank=spec['sha256'],sha256=stable_array(out/'normal.npy',matrix,verify),
              maps=list(MAP_ORDER),sources=hashfile(__file__),threads=torch.get_num_threads())
    if not verify and not receipt.exists():
        put(receipt,dict(**info,start=start,end=time.time(),cpu_seconds=time.process_time()-cpu))
    require(all(load(receipt)[k]==v for k,v in info.items()),'normal rebuild')
    np.testing.assert_array_equal(reference(ds,cat),matrix)


def run(verify):
    require(os.environ['CUDA_VISIBLE_DEVICES']=='' and not torch.cuda.is_initialized(),'CPU only')
    self_test()
    stamp=install()
    n=0
    for ds in ('KSDD2','VisA','MVTec'):
        for cat in sorted(cohort(ds,'cal')[0]):
            calculate(ds,cat,stamp,verify)
            n+=len(cohort(ds,'cal')[0][cat])
    require(n==876,'number of library images')
    print('checked',n,time.time(),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    run(parser.parse_args().verify)
