"""Combine signed P53 low-risk and P52 high-risk policies with no score interpolation."""
from dataclasses import replace
from functools import lru_cache
from itertools import product
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
EXT=HERE.parent
sys.path[:0]=[str(EXT/k)for k in ('normal_switch','coverage_choice')]
import ns_grid as ns
import cc_grid as cc
import ns_run as prior_low
import cc_run as prior_high
from cc_grid import (AUTH,DS,FIELDS,K,M,R,REF,RISK,RISKS_BY_ID,SPLITS,V,CP31,WIDTH,LEVELS,
                     STATE_COUNT,AXIS,THRESHOLDS,BACKGROUNDS,Inputs,allocate,axis_arrays,base,bind,
                     branch_grid,checked_csv,digest,g,h,hashfile,histories,keyset,load,masks,
                     mixture,p,previous,profile,quantize,rd,read_masks,require,run_dir,s,sha,
                     surface,verify_archive,weighted)

TAG='joint-switch'
ROOT=R/'extension'/HERE.name
OUT=ROOT/'results'
LOCK=ROOT/'protocol.json'
LOW_ID=(0,1,2,16,28,52,56,58,88,90,115,119,120,121,122,123)
UP_ID=(0,1,12,28,29,30,31,32,50,52,66,68,84,86,99,119)
LOWER=tuple(ns.LOWER[i]for i in LOW_ID)
UPPER=tuple(cc.UPPER[i]for i in UP_ID)
TRIPLES=tuple(product(LOWER,UPPER,BACKGROUNDS))
LINES=tuple(range(len(TRIPLES)))
ENDPOINTS=(*LOWER,*UPPER,*base.BACKGROUNDS)
COLUMNS=tuple(dict.fromkeys((*REF,*ENDPOINTS)))
ACTIONS=np.asarray([[COLUMNS.index(arm)for arm in triple]for triple in TRIPLES],np.int32)
PARENTS={'P52':prior_high,'P53':prior_low}
OLD_LINES={name:tuple((r.u.TRIPLES.index(t),i)for i,t in enumerate(TRIPLES)if t in r.u.TRIPLES)
           for name,r in PARENTS.items()}
TOTAL=len(RISK)*WIDTH*len(TRIPLES)*STATE_COUNT
require(len(set(ENDPOINTS))==34 and all(len(v)==32 for v in OLD_LINES.values())and
        len(set(TRIPLES))==256 and TOTAL==1198080,'P55 coordinates')
Library,reduce_state=branch_grid._kernel(TRIPLES,ENDPOINTS)


def labels():
    low,high=ns.labels(),cc.labels()
    rows=[]
    for i,(lo,up,other) in enumerate(TRIPLES):
        l,r=divmod(i,len(UPPER))
        a,b=low[2*LOW_ID[l]],high[UP_ID[r]]
        require(lo==a['low']and up==b['upper']and other==a['other']==b['other'],'parent labels')
        rows.append(dict(index=i,arm='JSD%03d'%(i+1),low=lo,upper=up,other=other,
              low_id=LOW_ID[l],up_id=UP_ID[r],low_feature=a['feature'],low_threshold=a['threshold'],
              replacement=a['replacement'],when=a['when'],up_feature=b['feature'],up_threshold=b['threshold'],
              q=b['q'],choose_fo=b['choose_fo'],prior=','.join(k for k,pairs in OLD_LINES.items()
              if i in dict((now,old)for old,now in pairs))))
    return rows


def mask_labels():
    return [dict(index=i,mask='JSM%02d'%(i+1),kind='CP31',a=v)for i,v in enumerate(CP31)]


def combine(original,parents,columns,endpoints):
    require(all(parent.datasets==original.datasets for parent in parents),'original ordered cohorts')
    scores,parts={},{}
    for key,values in original.scores.items():
        merged=dict(zip(base.COLUMNS,values.T,strict=True))
        for parent,cols in zip(parents,(ns.COLUMNS,cc.COLUMNS),strict=True):
            for k,v in zip(cols,parent.scores[key].T,strict=True):
                if k in merged:
                    require(mixture.same_bits(merged[k],v),'signed common rows')
                merged[k]=v
        v=np.column_stack([merged[k]for k in columns])
        require(v.dtype==np.float64 and np.isfinite(v).all(),'original FP64 answers')
        v.flags.writeable=False
        scores[key]=v
    cols=[columns.index(a)for a in endpoints]
    for d in DS:
        parts[d]={}
        for cat,part in original.parts[d].items():
            pair=tuple(scores[ph,d][ids][:,cols]for ph,ids in zip(('cal','test'),part['indices'],strict=True))
            parts[d][cat]=dict(part,scores=pair)
    return replace(original,scores=scores,parts=parts)


@lru_cache(maxsize=1)
def score_source():
    return combine(base.score_source(),(ns.score_source(),cc.score_source()),COLUMNS,ENDPOINTS)


_scope=dict(vars(cc),**globals())
for _k in ('read_scores','prepare'):
    globals()[_k]=_scope[_k]=bind(getattr(cc,_k),_scope)
mask_cells=_scope['mask_cells']=bind(base.mask_cells,_scope)
mask_cells.__defaults__=(range(WIDTH),)
tile=_scope['tile']=bind(base.tile,_scope)
