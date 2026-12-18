"""P52. Route using paired visual selections only, then use one FP64 answer."""
from dataclasses import replace
from functools import lru_cache
from itertools import product
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
EXT=HERE.parent
sys.path.insert(0,str(EXT/'dual_scale'))
import cc_features as visual
import du_grid as base
import du_run as previous
from du_grid import (AUTH,DS,FIELDS,K,LOWER,M,R,REF,RISK,RISKS_BY_ID,SPLITS,V,CP31,
                     Inputs,allocate,axis_arrays,branch_grid,checked_csv,digest,g,h,
                     hashfile,keyset,load,mixture,p,rd,read_masks,require,run_dir,s,
                     sha,surface,verify_archive,weighted)
from ua_grid import bind

TAG='coverage-choice'
ROOT=R/'extension'/HERE.name
OUT=ROOT/'results'
LOCK=ROOT/'protocol.json'
FEATURES=('swap_24','swap_96','swap_192','delta_nn_mean','delta_density_r2',
          'delta_cover_mean','exchange_distance')
QUANTILES=(.005,.025,.1,.25,.5,.75,.9,.975,.995)
GATES=tuple(product(FEATURES,QUANTILES,('ge','lt')))
LEVELS=CP31
WIDTH=len(LEVELS)
THRESHOLDS=(-2.,-1.,0.,.25,.50,.75,.90,1.,1.05,1.10,1.15,1.1663,1.18,1.195,1.20,1.205,1.2085,1.22,1.23,1.24,1.25,1.26,1.27,1.275,1.28,1.29,1.295,1.30,1.305,1.31,1.32,1.33,1.35,1.4,1.45,1.5,1.6,1.75,2.,2.5,3.,4.,6.)
BINS=np.r_[-1e9,THRESHOLDS]
AXIS=np.r_[BINS,np.inf]
STATE_COUNT=len(AXIS)
BACKGROUNDS=(base.BACKGROUNDS[0],)
UPPER=(*base.UPPER,*('CCU%03d'%(j+1)for j in range(len(GATES))))
TRIPLES=tuple(product(LOWER,UPPER,BACKGROUNDS))
LINES=tuple(range(len(TRIPLES)))
ENDPOINTS=(*LOWER,*UPPER,*base.BACKGROUNDS)
COLUMNS=tuple(dict.fromkeys((*REF,*ENDPOINTS)))
ACTIONS=np.asarray([[COLUMNS.index(arm) for arm in triple]for triple in TRIPLES],np.int32)
HISTORY_LINES=tuple((i,TRIPLES.index(t))for i,t in enumerate(base.TRIPLES)if t in TRIPLES)
TOTAL=len(RISK)*WIDTH*len(TRIPLES)*STATE_COUNT
require(len(set(COLUMNS))==len(COLUMNS) and len(UPPER)==128 and len(TRIPLES)==256
        and len(set(ENDPOINTS))==132 and (np.diff(AXIS)>0).all() and len(AXIS)==45
        and HISTORY_LINES==((0,0),(2,1),(4,128),(6,129)) and TOTAL==1198080
        and base.UPPER==visual.ACTIONS,'P52 scope')
Library,reduce_state=branch_grid._kernel(TRIPLES,ENDPOINTS)


def quantize(z):
    """Map observations onto the left endpoints of the specified threshold intervals."""
    require(z.dtype==np.float64 and np.isfinite(z).all()and z.min()>BINS[0],'risk bounds')
    v=BINS[np.searchsorted(THRESHOLDS,z,side='right')]
    for t in AXIS:
        require(np.array_equal(z<t,v<t),'exact decision at every retained threshold')
    return v


def choose(values,names,thresholds):
    require(len(GATES)==len(thresholds)and values.shape[1]==len(names)
            and np.isfinite(values).all()and np.isfinite(thresholds).all(),'gate columns')
    use=np.column_stack([values[:,names.index(k)]>=t if side=='ge' else values[:,names.index(k)]<t
                         for (k,q,side),t in zip(GATES,thresholds,strict=True)])
    require(np.array_equal(use[:,::2],~use[:,1::2]),'complementary directions')
    return use


@lru_cache(maxsize=1)
def policy():
    a=visual.load_features()
    names=list(a['feature_names'])
    ref=a['values'][a['phase']=='normal']
    require(len(ref)==876 and ref.dtype==np.float64 and np.isfinite(ref).all(),'P16 visual normals')
    thresholds=tuple(float(np.quantile(ref[:,names.index(k)],q,method='linear'))for k,q,_ in GATES)
    selected={}
    for ph,d in SPLITS:
        query=visual.subset(a,ph,d,base.cohort(d,ph)[1])
        selected[ph,d]=choose(query['values'],names,thresholds)
    return thresholds,selected


def labels():
    thresholds,selected=policy()
    rules={k:(*g,t)for k,g,t in zip(UPPER[2:],GATES,thresholds,strict=True)}
    earlier={j:i for i,j in HISTORY_LINES}
    out=[]
    for i,(lo,up,b)in enumerate(TRIPLES):
        name,q,op,t=rules.get(up,('fixed','','',''))
        counts={ph+'_'+d:int(mask[:,UPPER.index(up)-2].sum())if up in rules
                else len(mask)*int(up==UPPER[1]) for (ph,d),mask in selected.items()}
        out.append(dict(index=i,arm='CCD%03d'%(i+1),low=lo,upper=up,other=b,feature=name,q=q,
                        choose_fo=op,threshold=t,prior=earlier.get(i,''),**counts))
    return out


def mask_labels():
    return [dict(index=i,mask='CCM%02d'%(i+1),kind='CP31',a=v)for i,v in enumerate(CP31)]


def masks(cp31,cp30):
    return base.masks(cp31,cp30)[:,:WIDTH].copy()


@lru_cache(maxsize=1)
def score_source():
    earlier=base.score_source()
    _,selected=policy()
    scores,parts={},{}
    for key,values in earlier.scores.items():
        x=dict(zip(base.COLUMNS,values.T,strict=True))
        other=np.where(selected[key],x[UPPER[1]][:,None],x[UPPER[0]][:,None])
        x.update(dict(zip(UPPER[2:],other.T,strict=True)))
        v=np.column_stack([x[k] for k in COLUMNS])
        require(v.dtype==np.float64 and np.isfinite(v).all(),'unmodified signed answer')
        v.flags.writeable=False
        scores[key]=v
    cols=[COLUMNS.index(a)for a in ENDPOINTS]
    for d in DS:
        parts[d]={}
        for cat,old in earlier.parts[d].items():
            pair=tuple(scores[ph,d][ids][:,cols]for ph,ids in zip(('cal','test'),old['indices'],strict=True))
            for a,b in zip(pair,old['scores'],strict=True):
                require(mixture.same_bits(a[:,[ENDPOINTS.index(x)for x in base.ENDPOINTS]],b),
                        'P47 endpoint bit identity')
            parts[d][cat]=dict(old,scores=pair)
    return replace(earlier,scores=scores,parts=parts)


def read_scores(d,phase):
    return base.cohort(d,phase)[1],dict(zip(COLUMNS,score_source().scores[phase,d].T,strict=True))


@lru_cache(maxsize=1)
def histories():
    verify_archive()
    return previous.open_grid()


def prepare(prior):
    bank=score_source()
    axes=prior[2]
    require(bank.datasets==load(prior[0]/'inputs.json')['datasets'],'P47 image cohorts')
    risk,columns={},{}
    for ph,d in SPLITS:
        sfx='-'+ph+'-'+d
        risk[ph,d]=quantize(np.stack([axes[k+sfx]for k in RISK]))
        columns[ph,d]=masks(bank.cp[ph,d]['CP31'],bank.cp[ph,d]['CP30'])
        require(np.array_equal(columns[ph,d],axes['masks'+sfx][:,:WIDTH]),'historical CP31')
    for j in range(len(RISK)):
        require(np.array_equal(rd.grid(risk,j)[0],AXIS),'all 45 gates distinct in joint cohort')
    return Inputs(risk,bank.cp,columns,bank)


def profile(data):
    rows=[]
    for j,name in enumerate(RISK):
        shared,native,_=rd.grid(data.risk,j)
        rows.append(dict(index=j,arm=name,source='P47',shared=len(shared),
                         sha=digest([sha(data.risk[k][j].tobytes())for k in SPLITS]),
                         **{d:len(native[d])for d in DS}))
    return rows


_scope=dict(vars(base),**globals())
mask_cells=_scope['mask_cells']=bind(base.mask_cells,_scope)
tile=_scope['tile']=bind(base.tile,_scope)
