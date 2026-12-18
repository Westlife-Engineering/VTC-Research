"""P42. Compare a full 341-cube against P39 and coinciding P40 gates."""
from functools import lru_cache
from itertools import product
from pathlib import Path
from types import FunctionType
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/a)for a in ('full_cube','tail_mixture')]
import fc_scan as old
import fc_run as prior
import tm_run as mixture
from fc_scan import (f,native,h,DS,V,M,K,ARMS,TOL,REF,WIDTH,PREVIOUS,LEGACY,R,FIELDS,TRIPLES,
                     ENDPOINT,coordinates,positions,prepare,p,ev,require,digest,hashfile,run_dir,load)
ROOT=R/'extension/mixture_cube'
LOCK=ROOT/'protocol.json'
OUT=HERE/'results'
PREFIX='mixture-action-cube'
RISKS=('TM0177','TM0176','TM0190','TM0206','TM0448','TM0012','TM0312','TM3462')
THRESHOLDS=(.75,1.1663,1.2,1.2496,1.29,1.30,1.35,1.75)
SPLITS=(.40,.435,.435696935861624,.44,.46)
GATES=tuple(product(range(len(RISKS)),THRESHOLDS,SPLITS))
require(len(GATES)==320 and len(TRIPLES)==8 and tuple(TRIPLES)==tuple(mixture.t.TRIPLES),'P42 inventory')


def key(gate):
    z,t,u=GATES[gate]
    return dict(gate=gate,risk=RISKS[z],t=t,u=u,cp='CP31')


@lru_cache(maxsize=1)
def grid():
    result=mixture.open_grid()
    axes=result[2]
    require(all(x in mixture.LEVELS for x in SPLITS),'P39 nested levels')
    for d in DS:
        for part in f.inputs().products[d]:
            for phase,idx,sec in zip(('cal','test'),part.indices,(slice(None,part.n),slice(part.n,None)),strict=True):
                suffix='-'+phase+'-'+d
                require(np.array_equal(axes['TM0012'+suffix][idx],part.risk[sec,2])
                        and np.array_equal(axes['CP31'+suffix][idx],part.cp[sec]),'P42 visual order')
    return result


def grouping(part,d,gate):
    k=key(gate)
    rows=grid()[2]
    z=np.concatenate([rows[k['risk']+'-'+phase+'-'+d][ids]
                      for phase,ids in zip(('cal','test'),part.indices,strict=True)])
    return np.where(z<k['t'],0,np.where(part.cp>=k['u'],1,2)).astype(np.uint8)


def coincident(gate):
    a,t,u=GATES[gate]
    if RISKS[a]=='TM0012' and (2,t,u) in old.GATES[:72]:
        return old.GATES.index((2,t,u))
    return None


def overlap(data,gate):
    k=key(gate)
    name=k['risk']
    archive=grid()
    ti=int(np.searchsorted(archive[2][name],k['t']))
    ui=mixture.LEVELS.index(k['u'])
    tile=mixture.read(archive,(name,0,mixture.WIDTH))
    at=((ui*len(TRIPLES)+np.arange(len(TRIPLES)))*len(archive[2][name])+ti)
    rows=np.searchsorted(tile['change'],at,side='right')-1
    return tile['decisions'][rows],tile['conditions'][rows],tile,(ui,ti)


def compare(data,gate,code,arr):
    overlap_stats=match(data,gate,code,arr)
    before=coincident(gate)
    if before is not None:
        ref=prior.read(prior.open_grid(),before)
        require(np.array_equal(code,ref['decisions']),'P42 per-label P40 comparison')
        for field,values in arr.items():
            require(np.array_equal(values,ref[field]),'P42 exact P40 overlap '+field)
    return overlap_stats


def bind(source,**functions):
    scope=dict(vars(old),**functions)
    return FunctionType(source.__code__,scope,source.__name__,source.__defaults__)


base=bind(old.base,grouping=grouping)
def match(data,gate,code,arr):
    ids=positions(PREVIOUS)
    want,cond,old,(ui,ti)=overlap(data,gate)
    require(np.array_equal(code[ids],want),'P39 joint and 12 readings')
    eligible=(want&np.uint64(ev.FULL))==ev.FULL
    where=np.searchsorted(arr['raw'],ids[eligible])
    require(np.array_equal(arr['raw'][where],ids[eligible])and
            np.array_equal(arr['conditions'][where],cond[eligible]),'P39 raw positions')
    mask=(old['state']==ti)&(old['u']==ui)
    row=old['line'][mask]
    here=np.searchsorted(arr['full'],ids[row])
    require(np.array_equal(row,np.flatnonzero(cond&128))and
            np.array_equal(arr['full'][here],ids[row]),'P39 full')
    for d in DS:
        for suffix in ('_counts','_rank')+(('_minimum',)if d!=K else ()):
            a=arr[d+suffix][here]
            b=old[d+suffix][mask]
            require(np.array_equal(a,b) if suffix=='_counts'else np.allclose(a,b,atol=TOL,rtol=0),
                    'P39 overlap '+d+suffix)
    return len(ids),int(eligible.sum()),len(row)


evaluate=bind(old.evaluate,base=base,compare=compare)
