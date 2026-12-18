"""Full thresholds for risk and compact high/low policies on the historical CP31 cuts."""
from dataclasses import replace
from functools import lru_cache
from itertools import product
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
EXT=HERE.parent
sys.path[:0]=[str(EXT/k)for k in ('prefix_boundary','normal_switch','coverage_choice')]
import kb_grid as kb
import kb_run as prior_prefix
import ns_grid as ns
import ns_run as prior_low
import cc_run as prior_high
import cc_grid as cc
from cc_grid import (AUTH,DS,FIELDS,K,M,R,REF,RISK,RISKS_BY_ID,SPLITS,V,CP31,WIDTH,LEVELS,
                     BACKGROUNDS,Inputs,allocate,axis_arrays,base,bind,branch_grid,checked_csv,digest,
                     g,h,hashfile,histories,keyset,load,masks,mixture,p,previous,profile,rd,read_masks,
                     require,run_dir,s,sha,surface,verify_archive,visual,weighted)

TAG='policy-range'
ROOT=R/'extension'/HERE.name
OUT=ROOT/'results'
LOCK=ROOT/'protocol.json'
STATE_COUNT=base.STATE_COUNT
LOW_ID=(0,119,16,28)
OPS=((96,3,'ge'),(180,4,'ge'),(41,1,'lt'),(170,3,'ge'),(15,1,'ge'),(154,4,'ge'))
LOWER=tuple(ns.LOWER[i]for i in LOW_ID)
UPPER=(*base.UPPER,*('PRU%03d'%(j+1)for j in range(len(OPS))))
TRIPLES=tuple(product(LOWER,UPPER,BACKGROUNDS))
LINES=tuple(range(len(TRIPLES)))
ENDPOINTS=tuple(dict.fromkeys((*base.ENDPOINTS,*LOWER,*UPPER)))
COLUMNS=tuple(dict.fromkeys((*REF,*ENDPOINTS)))
ACTIONS=np.asarray([[COLUMNS.index(arm)for arm in triple]for triple in TRIPLES],np.int32)
HISTORY_LINES=tuple((i,TRIPLES.index(t))for i,t in enumerate(base.TRIPLES)if t in TRIPLES)
TOTAL=len(RISK)*WIDTH*len(TRIPLES)*STATE_COUNT
require(HISTORY_LINES==((0,0),(2,1))and len(ENDPOINTS)==15 and TOTAL==54579200,'P56 scope')
Library,reduce_state=branch_grid._kernel(TRIPLES,ENDPOINTS)


def labels():
    low=ns.labels()
    out=[]
    for i,(lo,up,b)in enumerate(TRIPLES):
        l,r=divmod(i,len(UPPER))
        a=low[2*LOW_ID[l]]
        k,h,side=OPS[r-2] if r>=2 else ('','','fixed')
        out.append(dict(index=i,arm='PRD%03d'%(i+1),low=lo,upper=up,other=b,
            low_id=LOW_ID[l],up_id=r,low_feature=a['feature'],low_threshold=a['threshold'],
            replacement=a['replacement'],when=a['when'],k=k,h=h,choose_fo=side,
            prior=dict((j,v)for v,j in HISTORY_LINES).get(i,'')))
    return out


def mask_labels():
    return [dict(index=i,mask='PRM%02d'%(i+1),kind='CP31',a=v)for i,v in enumerate(CP31)]


def choose(prefix):
    require(prefix.shape[1]==192 and prefix.dtype==np.int16,'signed prefix')
    return np.column_stack([prefix[:,k-1]>=t if op=='ge'else prefix[:,k-1]<t for k,t,op in OPS])


@lru_cache(maxsize=1)
def score_source():
    original=base.score_source()
    low=ns.score_source()
    high=cc.score_source()
    require(original.datasets==low.datasets==high.datasets,'P56 signed cohorts')
    scores,parts={},{}
    f=kb.observed()
    for key,base_scores in original.scores.items():
        ph,d=key
        selected=choose(visual.subset(f,ph,d,base.cohort(d,ph)[1])['prefix'])
        x=dict(zip(base.COLUMNS,base_scores.T,strict=True))
        for k in LOWER:
            col=low.scores[key][:,ns.COLUMNS.index(k)]
            require(k not in x or mixture.same_bits(x[k],col),'P53 fixed answer')
            x[k]=col
        for k,which in zip(UPPER[2:],selected.T,strict=True):
            x[k]=np.where(which,x[UPPER[1]],x[UPPER[0]])
        require(mixture.same_bits(x[UPPER[2]],high.scores[key][:,cc.COLUMNS.index(cc.UPPER[30])]),
                'P52 switch at 96')
        v=np.column_stack([x[k]for k in COLUMNS])
        require(v.dtype==np.float64 and np.isfinite(v).all(),'P56 untouched answer')
        v.flags.writeable=False
        scores[key]=v
    cols=[COLUMNS.index(a)for a in ENDPOINTS]
    for d in DS:
        parts[d]={}
        for cat,part in original.parts[d].items():
            pair=tuple(scores[ph,d][ids][:,cols]for ph,ids in zip(('cal','test'),part['indices'],strict=True))
            parts[d][cat]=dict(part,scores=pair)
    return replace(original,scores=scores,parts=parts)


def prepare(prior):
    bank=score_source()
    require(bank.datasets==load(prior[0]/'inputs.json')['datasets'],'P47 raw cohorts')
    risk,columns={},{}
    for ph,d in SPLITS:
        suffix=f'-{ph}-{d}'
        risk[ph,d]=np.stack([prior[2][k+suffix]for k in RISK])
        columns[ph,d]=masks(bank.cp[ph,d]['CP31'],bank.cp[ph,d]['CP30'])
        require(np.array_equal(columns[ph,d],prior[2]['masks'+suffix][:,:WIDTH]),'P47 masks')
    for j,name in enumerate(RISK):
        shared,_,_=rd.grid(risk,j)
        require(len(shared)==STATE_COUNT and mixture.same_bits(shared,prior[2][name]),'P47 cuts')
    return Inputs(risk,bank.cp,columns,bank)


_scope=dict(vars(cc),**globals())
read_scores=_scope['read_scores']=bind(cc.read_scores,_scope)
mask_cells=_scope['mask_cells']=bind(base.mask_cells,_scope)
mask_cells.__defaults__=(range(WIDTH),)
tile=_scope['tile']=bind(base.tile,_scope)
