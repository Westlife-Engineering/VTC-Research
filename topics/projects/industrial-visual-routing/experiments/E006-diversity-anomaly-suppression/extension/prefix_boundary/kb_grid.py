"""P54. Sweep every attainable integer disagreement, keeping the image gates fixed."""
from dataclasses import replace
from functools import lru_cache
from itertools import product
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
EXT=HERE.parent
sys.path.insert(0,str(EXT/'coverage_choice'))
import cc_grid as cc
import cc_run as previous
from cc_grid import (AUTH,DS,FIELDS,K,M,R,REF,SPLITS,V,CP31,Inputs,allocate,axis_arrays,base,bind,
                     branch_grid,checked_csv,digest,g,h,hashfile,keyset,load,mixture,p,read_masks,
                     require,run_dir,s,sha,surface,verify_archive,visual,weighted)

TAG='prefix-boundary'
ROOT=R/'extension'/HERE.name
OUT=ROOT/'results'
LOCK=ROOT/'protocol.json'
RISK=tuple('K%03d'%k for k in range(1,193))
RISKS_BY_ID={k:i for i,k in enumerate(RISK)}
WIDTH=1
LEVELS=(0,)
PRIMARY=(('TM0177',(1.295,1.298,1.30,1.301,1.305)),('TM0711',(1.20,1.205,1.2085)),
         ('TM0133',(1.26,)),('TM0148',(1.26,)))
SETTINGS=tuple((z,t,c,0,0)for z,ts in PRIMARY for t,c in product(ts,CP31[3:6]))+tuple(
          (z,t,CP31[4],l,b)for z,t in (('TM0177',1.30),('TM0711',1.2085))for l,b in ((1,0),(0,1),(1,1)))
THRESHOLDS=tuple(range(15))
AXIS=np.r_[np.arange(14,dtype=np.float64),np.inf]
STATE_COUNT=len(AXIS)
PAIRS=tuple(('KB%02d_FR'%i,'KB%02d_FO'%i)for i in range(len(SETTINGS)))
LOWER=UPPER=tuple(x for pair in PAIRS for x in pair)
BACKGROUNDS=base.BACKGROUNDS
TRIPLES=tuple((pair[side],pair[1-side],BACKGROUNDS[0])for pair in PAIRS for side in (0,1))
LINES=tuple(range(len(TRIPLES)))
ENDPOINTS=(*base.ENDPOINTS,*LOWER)
COLUMNS=tuple(dict.fromkeys((*REF,*ENDPOINTS)))
ACTIONS=np.asarray([[COLUMNS.index(arm)for arm in triple]for triple in TRIPLES],np.int32)
TOTAL=len(RISK)*WIDTH*len(TRIPLES)*STATE_COUNT
require(len(set(SETTINGS))==36 and len(set(TRIPLES))==72 and len(set(ENDPOINTS))==78
        and TOTAL==207360,'P54 scope')
Library,reduce_state=branch_grid._kernel(TRIPLES,ENDPOINTS)


def prefixes(a,b):
    """Maintain signed membership differences and the number of positive cells."""
    require(a.ndim==2 and a.shape==b.shape and a.dtype==b.dtype==np.int16,'prefix inputs')
    for z in (a,b):
        require(np.all((0<=z)&(z<576)) and np.all(np.diff(np.sort(z),axis=1)>0),'row set')
    row=np.arange(len(a))
    counts=np.zeros((len(a),576),np.int8)
    positives=np.zeros(len(a),np.int16)
    out=np.empty_like(a)
    for j in range(a.shape[1]):
        positives+=counts[row,a[:,j]]>=0
        counts[row,a[:,j]]+=1
        positives-=counts[row,b[:,j]]>0
        counts[row,b[:,j]]-=1
        out[:,j]=positives
    require(np.array_equal(positives,(counts>0).sum(1))and np.all(out>=0),'prefix accounting')
    return out


@lru_cache(maxsize=1)
def observed():
    a=visual.load_features()
    w=prefixes(a['fr_order'],a['fo_order'])
    require(w.shape==(17275,192) and w.max()<14,'registered range')
    for k in (24,48,96,144,192):
        require(np.array_equal(w[:,k-1],a['values'][:,list(a['feature_names']).index('swap_'+str(k))]),
                'P52 paired selection counts')
    a['prefix']=w
    return a


def labels():
    rows=[]
    for i,(lo,hi,_)in enumerate(TRIPLES):
        z,t,c,l,b=SETTINGS[i//2]
        rows.append(dict(index=i,arm='KBD%03d'%(i+1),low=lo,upper=hi,other=BACKGROUNDS[0],
            gate=i//2,signal=z,t=t,u=c,L=base.LOWER[l],B=base.BACKGROUNDS[b],
            choose_fo='lt' if i%2 else 'ge',prior=''))
    return rows


def mask_labels():
    return [dict(index=0,mask='KBM01',kind='always',a=1)]


def masks(cp31,cp30):
    require(cp31.shape==cp30.shape and cp31.ndim==1,'partition length')
    return np.ones((len(cp31),1),bool)


@lru_cache(maxsize=1)
def histories():
    verify_archive()
    return previous.open_grid()


@lru_cache(maxsize=1)
def score_source():
    old=base.score_source()
    axes=cc.histories()[2]
    scores,parts={},{}
    for key,values in old.scores.items():
        ph,d=key
        x=dict(zip(base.COLUMNS,values.T,strict=True))
        c=old.cp[key]['CP31']
        for (z,t,cut,l,b),arms in zip(SETTINGS,PAIRS,strict=True):
            risk=axes[f'{z}-{ph}-{d}']
            low=risk<t
            concentrated=c>=cut
            for arm,upper in zip(arms,base.UPPER,strict=True):
                x[arm]=np.where(low,x[base.LOWER[l]],np.where(concentrated,x[upper],x[base.BACKGROUNDS[b]]))
        v=np.column_stack([x[k]for k in COLUMNS])
        require(v.dtype==np.float64 and np.isfinite(v).all(),'P54 FP64 columns')
        v.flags.writeable=False
        scores[key]=v
    cols=[COLUMNS.index(a)for a in ENDPOINTS]
    for d in DS:
        parts[d]={}
        for cat,part in old.parts[d].items():
            pair=tuple(scores[ph,d][ids][:,cols]for ph,ids in zip(('cal','test'),part['indices'],strict=True))
            parts[d][cat]=dict(part,scores=pair)
    return replace(old,scores=scores,parts=parts)


def prepare(prior):
    bank=score_source()
    require(bank.datasets==load(prior[0]/'inputs.json')['datasets'],'P52 cohort')
    risk,columns={},{}
    a=observed()
    for ph,d in SPLITS:
        v=visual.subset(a,ph,d,base.cohort(d,ph)[1])
        risk[ph,d]=np.ascontiguousarray(v['prefix'].T,np.float64)
        columns[ph,d]=masks(bank.cp[ph,d]['CP31'],bank.cp[ph,d]['CP30'])
    return Inputs(risk,bank.cp,columns,bank)


def grid(blocks,j):
    _,native,_=base.rd.grid(blocks,j)
    require(all(np.isin(z,AXIS).all()for z in native.values()),'native integer support')
    return AXIS,native,{d:np.searchsorted(z,AXIS)for d,z in native.items()}


def profile(data):
    a=observed()
    normal=a['prefix'][a['phase']=='normal']
    out=[]
    for j,name in enumerate(RISK):
        shared,native,_=grid(data.risk,j)
        freq=np.bincount(normal[:,j],minlength=14)
        out.append(dict(index=j,arm=name,source='P52',shared=len(shared),k=j+1,
            sha=digest([sha(data.risk[k][j].tobytes())for k in SPLITS]),
            **{d:len(native[d])for d in DS},**{'normal_'+str(i):int(n)for i,n in enumerate(freq)}))
    return out


_scope=dict(vars(base),**globals())
_scope['rd']=SimpleNamespace(grid=grid)
rd=base.rd
read_scores=_scope['read_scores']=bind(cc.read_scores,_scope)
mask_cells=_scope['mask_cells']=bind(base.mask_cells,_scope)
mask_cells.__defaults__=(range(WIDTH),)
tile=_scope['tile']=bind(base.tile,_scope)
