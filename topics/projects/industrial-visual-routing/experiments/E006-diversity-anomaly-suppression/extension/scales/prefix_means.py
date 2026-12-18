"""FP32 reductions in stable neighbor order, vectorized over independent features."""
import ctypes
import fcntl
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from common6 import R,require
from routes import KERNEL_FLAGS

SOURCE=Path(__file__).resolve().with_name('neighbor_sum.cpp')


@lru_cache(maxsize=1)
def prepare():
    code=SOURCE.read_bytes()
    name=hashlib.sha256(b'\0'.join((code,*[f.encode() for f in KERNEL_FLAGS]))).hexdigest()
    cache=R/'extension/build'
    cache.mkdir(parents=True,exist_ok=True)
    path=cache/f'neighbor-sum-{name}.so'
    with path.with_suffix('.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        if not path.exists():
            with tempfile.TemporaryDirectory(dir=cache,prefix='neighbor-') as tmp:
                inp=Path(tmp)/'sum.cpp'
                so=Path(tmp)/'sum.so'
                inp.write_bytes(code)
                subprocess.run(['nice','-n','10','g++',*KERNEL_FLAGS,str(inp),'-o',str(so)],check=True)
                os.replace(so,path)
    fx=ctypes.CDLL(str(path)).e006_prefix_means
    fx.argtypes=[ctypes.c_int]*4+[ctypes.c_void_p]*4
    fx.restype=ctypes.c_int
    return path,fx


def accelerated(bank,order,counts,reference):
    bank=np.ascontiguousarray(bank,dtype=np.float32)
    order=np.ascontiguousarray(order,dtype=np.int64)
    k=np.ascontiguousarray(counts,dtype=np.int64)
    require(bank.ndim==order.ndim==2 and k.ndim==1 and len(bank)==order.shape[1]
            and all(0<n<2**31 for n in (*order.shape,*bank.shape,len(k))),'unsafe array shape')
    out=np.empty((len(k),len(order),bank.shape[1]),dtype=np.float32)
    code=prepare()[1](len(order),len(bank),bank.shape[1],len(k),
                      *(a.ctypes.data for a in (bank,order,k,out)))
    require(code==0,'invalid prefix data')
    # Independently recheck every count for two distant query rows, on every D1 image.
    idx=[0,len(order)-1]
    check=reference(bank,order[idx],counts)
    require(all(np.array_equal(out[j,idx],check[h]) for j,h in enumerate(counts)),'reduction drift')
    return dict(zip(counts,out,strict=True))


if __name__=='__main__':
    from neighbor_path import ordered_centers
    rng=np.random.default_rng(6)
    for n,dim,queries in [(192,113,5),(19,3,8),(1,1,1),(4129,130,12),(135,3584,11)]:
        values=rng.standard_normal((n,dim),dtype=np.float32)
        values[::3]*=np.float32(1.e10)
        indices=np.array([rng.permutation(n) for _ in range(queries)])
        levels=sorted({min(n,c) for c in (1,5,10,64,121,128,4096,n)})
        expected=ordered_centers(values,indices,levels)
        actual=accelerated(values,indices,levels,ordered_centers)
        require(all(np.array_equal(actual[k],expected[k]) for k in levels),'native sum differs')
    print('pass',prepare()[0])
