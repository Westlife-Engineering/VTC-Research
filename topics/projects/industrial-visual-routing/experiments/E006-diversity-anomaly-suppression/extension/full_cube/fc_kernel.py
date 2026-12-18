"""P40. Three groups have independent action indices, but a common calibration threshold."""
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
import ctypes as ct
import os,shutil,subprocess
import numpy as np
from common6 import R,hashfile,digest,require

SOURCE=Path(__file__).with_suffix('.cpp').resolve()
FLAGS=('-std=c++17','-O3','-mavx2','-fPIC','-shared','-Wall','-Wextra','-ffp-contract=off','-fno-fast-math')
DTYPES=dict(alarms=(np.uint32,np.int16,np.int16),roc=(np.uint32,np.uint8,np.uint8,np.uint32),
            detail=(np.uint32,np.uint32,np.uint8,np.uint8,np.uint16,np.float64),
            ap=(np.uint32,np.uint8,np.uint8,np.float64))
COLS=(0,1,3,4,5,6)


@lru_cache(maxsize=1)
def kernel():
    folder=R/'tmp/full-cube-kernel'
    folder.mkdir(parents=True,exist_ok=True)
    cxx=shutil.which(os.environ.get('CXX','g++'))
    info=dict(compiler=cxx,version=subprocess.check_output([cxx,'--version'],text=True).splitlines()[0],
              flags=list(FLAGS),source=hashfile(SOURCE),p33=hashfile(SOURCE.parent.parent/'tri_everywhere/te_points.cpp'))
    lib=folder/(digest(info)+'.so')
    if not lib.exists():
        with TemporaryDirectory(dir=folder) as tmp:
            built=Path(tmp)/'kernel.so'
            subprocess.run([cxx,*FLAGS,str(SOURCE),'-o',str(built)],check=True)
            built.chmod(0o500)
            try: os.link(built,lib)
            except FileExistsError: require(hashfile(built)==hashfile(lib),'P40 concurrent build')
    handle=ct.CDLL(str(lib))
    functions={}
    for k,types in DTYPES.items():
        f=getattr(handle,'cube_'+k)
        f.restype=ct.c_int
        f.argtypes=[ct.c_int]*(5 if k=='detail' else 3)+[np.ctypeslib.ndpointer(dtype=v,flags=('ALIGNED','C_CONTIGUOUS'))for v in types]
        functions[k]=f
    return functions,dict(**info,binary=hashfile(lib))


def branches(product,axis,t,u):
    require(np.isfinite(t)and np.isfinite(u)and axis in (0,1,2),'global gate')
    return np.where(product.risk[:,axis]<t,0,np.where(product.cp>=u,1,2)).astype(np.uint8)


def alarm_table(x,n,y,g):
    a=x.shape[1]
    k=n//20+1
    # Padded columns use a sentinel outside the codebook. Keep the largest k per branch.
    top=np.full((3,a,k),-np.inf)
    for b in range(3):
        z=x[:n][g[:n]==b]
        size=min(len(z),k)
        if size:
            top[b,:,:size]=np.sort(z,axis=0)[-size:][::-1].T
    codes=np.unique(top[np.isfinite(top)])
    ranks=np.where(np.isfinite(top),np.searchsorted(codes,top)+1,0).astype(np.uint32)
    count=len(codes)
    lookup=np.empty((3,a,count,6),np.int16)
    # A monotone tie mapping sends the original order statistic to its rounded counterpart.
    rounded=np.rint(codes*8.)
    for b in range(3):
        for label in (0,1):
            block=x[n:][(g[n:]==b)&(y==label)]
            values=np.sort(block,axis=0)
            merged=np.rint(values*8.)
            col=1-label
            # For all threshold rows at once, accumulate reverse histograms.
            for j,(v,w,side) in enumerate(((values,codes,'left'),(merged,rounded,'right'),(merged,rounded,'left'))):
                ix=np.searchsorted(w,v,side=side)
                # left gives the number of codes strictly below v, right includes equality.
                hist=np.zeros((count+1,a),np.int16)
                np.add.at(hist,(ix,np.arange(a)[None,:]),1)
                lookup[b,:,:,col+2*j]=np.cumsum(hist[:0:-1],axis=0,dtype=np.int16)[::-1].T
    return ranks,lookup


def product_scores(x,n,y,g,alarms=None,ap=False):
    a=x.shape[1]
    require(0<n<len(x)<32767 and 1<=a<=512 and y.shape==(len(x)-n,)and g.shape==(len(x),)
            and g.dtype==np.uint8 and int(g.max())<3 and x.dtype==np.float64 and
            np.all(np.isfinite(x))and np.isin(y,(0,1,2)).all(),'product matrix')
    test=np.ascontiguousarray(g[n:])
    positive=np.ascontiguousarray(y>0,dtype=np.uint8)
    den=2*int(positive.sum())*int((positive==0).sum())
    require(den>0,'rank denominator')
    f,_=kernel()
    if not ap:
        require(alarms.shape==(a,a,a,6)and alarms.dtype==np.int16 and alarms.flags.writeable,'alarm buffer')
        top,hist=alarm_table(x,n,y,g)
        require(f['alarms'](a,top.shape[-1],hist.shape[2],top,hist,alarms)==0,'alarm kernel')
    values,raw=np.unique(x[n:],return_inverse=True)
    ranked=np.ascontiguousarray(raw.reshape(-1),dtype=np.uint32)
    # Equal values in the second pass are exactly the 1/8-precision tie blocks.
    groups=np.r_[False,np.diff(np.rint(values*8.))!=0].cumsum(dtype=np.uint32)
    out=[]
    for ids,levels in ((ranked,len(values)),(groups[ranked],int(groups[-1])+1)):
        if ap:
            result=np.empty((a,a,a),np.float64)
            require(f['ap'](a,len(y),levels,ids,test,positive,result)==0,'AP kernel')
        else:
            result=np.empty((3,a,a),np.uint32)
            require(f['roc'](a,len(y),levels,ids,test,positive,result)==0,'AUC kernel')
            result=result.astype(np.float64)/den
        out.append(result)
    return out


def roc_tile(matrix,lo,hi):
    return (matrix[0,lo:hi,:,None]+matrix[1,None,:,:])+matrix[2,:,lo:hi].T[:,None,:]


def prepare(product,a):
    values,raw=np.unique(product.scores[:,:a],return_inverse=True)
    ids=np.ascontiguousarray(raw,dtype=np.uint32).reshape(-1,a)
    index=np.r_[False,np.diff(np.rint(8*values))!=0].cumsum(dtype=np.uint32)
    return ids,index,np.ascontiguousarray(product.y,dtype=np.uint8)


def detail(source,groups,triple):
    ids,merged,y=source
    require(groups.shape==(len(ids),)and int(groups.max())<3 and triple.shape==(len(triple),3)
        and len(triple)>0 and 0<=triple.min()<=triple.max()<ids.shape[1],'direct P40 layout')
    coords=np.ascontiguousarray(triple,np.uint16)
    out=np.empty((len(coords),13),np.float64)
    require(kernel()[0]['detail'](ids.shape[1],len(ids)-len(y),len(y),len(merged),len(coords),
        ids,merged,groups,y,coords,out)==0 and np.isfinite(out).all(),'direct P40 measurements')
    return out
