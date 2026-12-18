"""P53. Decide whether to change suppression on the low side before querying Qwen."""
from dataclasses import replace
from functools import lru_cache
from itertools import product
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
EXT=HERE.parent
sys.path[:0]=[str(EXT/k)for k in ('coverage_choice','low_crossing')]
import cc_grid as fixed
import lc_grid as early
from cc_grid import (AUTH,DS,FIELDS,K,M,R,REF,RISK,RISKS_BY_ID,SPLITS,V,CP31,WIDTH,LEVELS,
                     STATE_COUNT,AXIS,THRESHOLDS,BACKGROUNDS,Inputs,allocate,axis_arrays,base,bind,
                     branch_grid,checked_csv,digest,g,h,hashfile,histories,keyset,load,masks,
                     mixture,p,previous,profile,quantize,rd,read_masks,require,run_dir,s,sha,
                     surface,verify_archive,weighted)

TAG='normal-switch'
ROOT=R/'extension'/HERE.name
OUT=ROOT/'results'
LOCK=ROOT/'protocol.json'
FIXED=(*base.LOWER,'X_RO_2_FR')
CUES=tuple(product(('MS0297','TM0177','TM0711'),(-2.,-1.,-.5,0.,.25,.50,.75,1.,1.25)))+tuple(
      ('CP31',a)for a in (.35,.40,.435696935861624,.50))
GATES=tuple((k,t,arm,side)for (k,t),arm,side in product(CUES,FIXED[1:],('lt','ge')))
LOWER=(*FIXED,*('NSL%03d'%(v+1)for v in range(len(GATES))))
UPPER=base.UPPER
TRIPLES=tuple(product(LOWER,UPPER,BACKGROUNDS))
LINES=tuple(range(len(TRIPLES)))
ENDPOINTS=(*LOWER,*UPPER,*base.BACKGROUNDS)
COLUMNS=tuple(dict.fromkeys((*REF,*ENDPOINTS)))
ACTIONS=np.asarray([[COLUMNS.index(arm)for arm in triple]for triple in TRIPLES],np.int32)
HISTORY_LINES=tuple((i,TRIPLES.index(t))for i,t in enumerate(base.TRIPLES)if t in TRIPLES)
TOTAL=len(RISK)*WIDTH*len(TRIPLES)*STATE_COUNT
require(len(set(GATES))==124 and len(TRIPLES)==254 and len(LOWER)==127 and TOTAL==1188720
        and HISTORY_LINES==((0,0),(2,1),(4,2),(6,3))and set(FIXED)<=set(early.LOWER),
        'P53 coordinates')
Library,reduce_state=branch_grid._kernel(TRIPLES,ENDPOINTS)


def choose(signals):
    require(all(a.dtype==np.float64 and np.isfinite(a).all()for a in signals.values()),'raw visual levels')
    select=np.column_stack([signals[k]<t if side=='lt'else signals[k]>=t for k,t,arm,side in GATES])
    require(np.array_equal(select[:,::2],~select[:,1::2]),'complementary replacements')
    return select


@lru_cache(maxsize=1)
def policy():
    axes=histories()[2]
    return {(ph,d):choose({k:axes[f'{k}-{ph}-{d}']for k,_ in CUES})for ph,d in SPLITS}


def labels():
    chosen=policy()
    earlier={j:i for i,j in HISTORY_LINES}
    result=[]
    for i,(lo,up,b) in enumerate(TRIPLES):
        j=LOWER.index(lo)-len(FIXED)
        name,t,arm,op=GATES[j] if j>=0 else ('fixed','',lo,'')
        counts={ph+'_'+d:int(x[:,j].sum())if j>=0 else len(x)*int(lo!=FIXED[0])
                for (ph,d),x in chosen.items()}
        result.append(dict(index=i,arm='NSD%03d'%(i+1),low=lo,upper=up,other=b,
            feature=name,threshold=t,replacement=arm,when=op,prior=earlier.get(i,''),**counts))
    return result


def mask_labels():
    return [dict(index=i,mask='NSM%02d'%(i+1),kind='CP31',a=v)for i,v in enumerate(CP31)]


@lru_cache(maxsize=1)
def score_source():
    old=base.score_source()
    chosen=policy()
    scores,parts={},{}
    for key,values in old.scores.items():
        ph,d=key
        rows,early_raw=early.read_scores(d,ph)
        x=dict(zip(base.COLUMNS,values.T,strict=True))
        require(keyset(rows)==old.datasets[d][ph]and
                all(mixture.same_bits(x[a],early_raw[a])for a in base.COLUMNS),'P49 inputs')
        x[FIXED[2]]=early_raw[FIXED[2]]
        for j,(_,_,arm,_) in enumerate(GATES):
            x[LOWER[j+len(FIXED)]]=np.where(chosen[key][:,j],x[arm],x[FIXED[0]])
        v=np.column_stack([x[k]for k in COLUMNS])
        require(v.dtype==np.float64 and np.isfinite(v).all(),'P53 FP64 columns')
        v.flags.writeable=False
        scores[key]=v
    cols=[COLUMNS.index(a)for a in ENDPOINTS]
    for d in DS:
        parts[d]={}
        for cat,part in old.parts[d].items():
            pair=tuple(scores[ph,d][ids][:,cols]for ph,ids in zip(('cal','test'),part['indices'],strict=True))
            parts[d][cat]=dict(part,scores=pair)
    return replace(old,scores=scores,parts=parts)


_scope=dict(vars(fixed),**globals())
for _k in ('read_scores','prepare'):
    globals()[_k]=_scope[_k]=bind(getattr(fixed,_k),_scope)
mask_cells=_scope['mask_cells']=bind(base.mask_cells,_scope)
mask_cells.__defaults__=(range(WIDTH),)
tile=_scope['tile']=bind(base.tile,_scope)
