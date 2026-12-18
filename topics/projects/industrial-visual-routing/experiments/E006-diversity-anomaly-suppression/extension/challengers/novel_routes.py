"""Greedy facility coverage and prior-normalized evidence in the five-term score."""
import ctypes
import fcntl
import functools
import os
import subprocess
import tempfile
from pathlib import Path
import sys

import numpy as np
import torch

from common6 import R, digest, hashfile, p, require
from contract6 import packet
import features6
import routes

DIR=Path(__file__).resolve().parent
sys.path.insert(0,str(DIR.parent))
import cross_routes
import dpp_routes
import patch_routes

PATCH=patch_routes.ARMS[2:]
DP=('DP_plain','DP_ap','DP_question')
FL=('FL_plain',)
CA=('CA_only','CA_res','CA_rank')
ARMS=PATCH+DP+FL+CA
ANCHORS=patch_routes.ARMS[:2]
require(p.PROMPT==dpp_routes.E006_QUESTION+' Answer yes or no only.' and len(set(ARMS))==12,
        'Qwen question or arm count')


def facility_binary():
    source=DIR/'facility.cpp'
    build=R/'extension/build'
    build.mkdir(exist_ok=True,parents=True)
    name='facility-'+digest([hashfile(source),*cross_routes.FLAGS])
    out=build/(name+'.so')
    with (build/(name+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not out.is_file():
            with tempfile.TemporaryDirectory(dir=build) as tmp:
                path=Path(tmp)/'a.so'
                subprocess.run(['nice','-n','10','g++',*cross_routes.FLAGS,str(source),'-o',str(path)],check=True)
                os.replace(path,out)
    return out


@functools.lru_cache(maxsize=1)
def greedy():
    fun=ctypes.CDLL(str(facility_binary())).e006_facility
    ptr,i=ctypes.c_void_p,ctypes.c_int
    fun.argtypes=[i,i,ptr,ptr,ptr,ptr]
    fun.restype=i
    return fun


def facility(gram,k=192):
    """Exact lazy greedy. Each past gain bounds future gains on a longer prefix."""
    n=len(gram)
    require(gram.shape==(n,n) and 0<k<=n and gram.dtype==np.float32
            and np.isfinite(gram).all() and np.max(abs(gram))<=1.0001,'facility input')
    a=np.ascontiguousarray(gram)
    best=np.zeros(n,dtype=np.float64)
    order=np.empty(k,dtype=np.int64)
    gains=np.zeros(k,dtype=np.float64)
    count=greedy()(n,k,*(v.ctypes.data for v in (a,order,gains,best)))
    require(count>=n and np.all(np.diff(gains)<=0) and abs(gains.sum()-best.sum())<1.e-8,
            'facility marginal invariant')
    return order,dict(first=int(order[0]),marginal_evaluations=count,
                      first_gain=float(gains[0]),last_gain=float(gains[-1]),
                      objective=float(best.sum()),min_coverage=float(best.min()))


def signal(maps,scales):
    """Layerwise median and MAD on normal images and cells, aligned per merger row."""
    raw=np.stack([maps['a2_block'+str(layer)] for layer in (8,16,24)])
    require(raw.shape==(3,576) and scales.shape==(3,2) and raw.dtype==np.float32
            and scales.dtype==np.float64 and (scales[:,1]>0).all(),'wrong normal scale or map')
    x=raw.astype(np.float64)
    field=((x-scales[:,0,None])/scales[:,1,None]).mean(0)
    require(np.isfinite(field).all(),'nonfinite anomaly field')
    return field


def combined(gram,a0,residual_sim,field,small):
    gram,distance,base=routes._image_scores(gram,a0)
    scaled,fallback=routes._rank_scale(field,np.sort(base,kind='stable'),base)
    require(np.array_equal(np.sort(base),np.sort(scaled)),'CA anomaly scale')
    orders={CA[0]:np.argsort(-field,kind='stable')[:192].astype(np.int64)}
    info={CA[0]:dict(peak=float(field.max()),top3=float(np.sort(field)[-3:].mean()))}
    for a,mode,c in ((CA[1],'off','base'),(CA[2],'fixed','rank')):
        beta=cross_routes._beta_schedule(mode,.1)
        order,stats=cross_routes._trajectory(gram,distance,base,scaled,lam=2.,beta=beta,c=c,
            residual_distance=np.float32(1.)-residual_sim,residual_sim=residual_sim)
        require(stats['max_step_candidate_mass_error']<=1.e-9,'conditional C scale drift')
        orders[a]=order
        info[a]=dict(**stats,a_fallback=int(fallback),small_residual_fallback_cells=small)
    return orders,info


@torch.inference_mode()
def choose(merger,block16,bank,b16,maps,scales,question):
    x=features6.normalize(merger)
    gram=(x@x.T).cpu().numpy()
    a0,_,nn=features6.stable_neighbors(x,bank,k=10)
    np.testing.assert_array_equal(a0.cpu().numpy(),maps['a0'])
    _,resid,small=cross_routes._residual_profile(x,bank,nn,need_sim=True)
    field=signal(maps,scales)
    ca,cs=combined(gram,maps['a0'],resid,field,small)
    po,pm,ps=patch_routes.select(block16,b16)
    np.testing.assert_array_equal(pm['AN16'],maps['a2_block16'])
    dp,ds=dpp_routes.select(gram,pm['AP192'],question=question)
    fl,fs=facility(gram)
    orders={**{a:po[a] for a in PATCH},**dp,FL[0]:fl,**ca}
    require(tuple(orders)==ARMS and all(v.shape==(192,) and v.dtype==np.int64 and
            len(np.unique(v))==192 and 0<=v.min() and v.max()<576 for v in orders.values()),
            'incomplete routes or invalid candidates')
    data=dict(patch=ps,dpp=ds,facility=fs,cell=cs,
              maps={**{a:packet(pm[a]) for a in PATCH},'question':packet(question),'field':packet(field)})
    return orders,{a:po[a] for a in ANCHORS},data,pm['AP192']
