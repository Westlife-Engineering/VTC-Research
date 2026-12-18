"""P33 compiled exact count and ROC path, restricted to the two main benchmarks."""
import ctypes as ct
import os
import subprocess
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

import te_index as g
from stats_bootstrap6 import groups_for,row_weights,REPS,BATCH

SOURCE=g.HERE/'te_alarms.cpp'
FLAGS=('-std=c++17','-O3','-mavx2','-fPIC','-shared','-Wall','-Wextra','-ffp-contract=off','-fno-fast-math')
LIB=None


def build():
    compiler=shutil.which(os.environ.get('CXX','g++'))
    g.require(compiler,'C++ compiler')
    key=dict(source=g.hashfile(SOURCE),compiler=compiler,
             version=subprocess.check_output([compiler,'--version'],text=True).splitlines()[0],flags=list(FLAGS))
    dest=g.ROOT/('alarms-'+g.digest(key)+'.so')
    if not dest.exists():
        with TemporaryDirectory(dir=g.ROOT)as tmp:
            path=Path(tmp)/'alarms.so'
            subprocess.run([compiler,*FLAGS,str(SOURCE),'-o',str(path)],check=True)
            path.chmod(0o500)
            try:
                os.link(path,dest)
            except FileExistsError:
                g.require(g.hashfile(path)==g.hashfile(dest),'binary collision')
    key['binary']=g.hashfile(dest)
    return key,dest


def prepare():
    global LIB
    spec,path=build()
    fn=ct.CDLL(str(path)).product_scores
    def ptr(dtype):
        return np.ctypeslib.ndpointer(dtype=dtype,flags=('ALIGNED','C_CONTIGUOUS'))
    u8=ptr(np.uint8)
    fn.argtypes=[ct.c_int]*4+[ptr(np.float64),u8,u8,u8,u8,ptr(np.uint16),ptr(np.uint32)]
    fn.restype=ct.c_int
    LIB=fn
    return spec


def weights(part,checkpoint):
    """Generate the exact calibration and test resamples once per product."""
    rc,rt=g.draw.reset()
    rc.bit_generator.state,rt.bit_generator.state=checkpoint
    a=groups_for(part.calgroups,np.zeros(part.n,np.int8))
    b=groups_for(part.testgroups,part.y)
    def matrix(layout,rng):
        w=np.concatenate([row_weights(layout,rng,start,min(REPS+1,start+BATCH))
                          for start in range(0,REPS+1,BATCH)])
        u=np.ascontiguousarray(w.T,np.uint8)
        g.require(np.array_equal(u.T,w) and np.all(u[:,0]==1),'multiplicity width')
        return u
    wc,wt=matrix(a,rc),matrix(b,rt)
    cal=wc.sum(0,dtype=np.int32)
    neg=wt[part.y==0].sum(0,dtype=np.int32)
    pos=wt[part.y>0].sum(0,dtype=np.int32)
    micro=wt[part.y==1].sum(0,dtype=np.int32)
    den=2*pos*neg
    g.require(np.min(den)>0 and np.min(cal)>0 and np.max(cal)<=65535,'empty strata')
    return wc,wt,np.asarray(cal//20,dtype=np.uint16),den,micro,neg


def compute(part,codes,draws):
    wc,wt,limit,den,micro,neg=draws
    n,c=part.values.shape
    data=np.ascontiguousarray(codes)
    labels=np.ascontiguousarray(part.y,np.uint8)
    g.require(LIB is not None and labels.shape==(n-part.n,)and np.isin(labels,(0,1,2)).all()and
          wc.shape==(part.n,2001)and wt.shape==(len(labels),2001)and limit.shape==(2001,)and
          wc.ndim==wt.ndim==2 and data.ndim==2 and data.shape[1]==n and data.dtype==np.uint8 and
          len(data)>0 and int(data.max())<c<=256 and np.isfinite(part.values).all()
          and den.max()<=65535 and max(micro.max(),neg.max())<256,'packing contract')
    out=np.empty((len(data),2001),np.uint32)
    code=LIB(len(data),c,part.n,len(labels),part.values,data,labels,wc,wt,limit,out)
    g.require(code==0,'ROC kernel')
    return out


def expand(data,draws):
    return data&255,(data>>8)&255,(data>>16)/draws[3]
