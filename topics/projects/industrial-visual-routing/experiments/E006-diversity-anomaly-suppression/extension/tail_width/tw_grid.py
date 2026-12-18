"""P50. Product-normalized tail width vs global evidence on the P47 action factorial."""
from itertools import product
from pathlib import Path
from fractions import Fraction
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
EXT=HERE.parent
sys.path.insert(0,str(EXT/'dual_scale'))
import du_grid as base
from du_grid import (ACTIONS,AUTH,BACKGROUNDS,COLUMNS,DS,ENDPOINTS,FIELDS,HISTORY_LINES,K,LINES,LOWER,
                     M,R,REF,SPLITS,STATE_COUNT,TRIPLES,UPPER,V,Inputs,allocate,axis_arrays,checked_csv,
                     digest,g,h,hashfile,histories,keyset,load,mixture,p,rd,read_masks,read_scores,
                     require,run_dir,s,score_source,sha,surface,verify_archive,weighted)
from ua_grid import bind
from tm_data import m,study

TAG='tail-width'
ROOT=R/'extension/tail_width'
OUT=ROOT/'results'
LOCK=ROOT/'protocol.json'
CP31=(.40,.42,.43,.435,.435696935861624,.44,.45,.46,.475)
LEVELS=CP31
WIDTH=len(LEVELS)
START=('two','mixture')
WIDTHS=(1,3,4,5,6,9,12,24,48,96,192,432)
ALPHAS=(-4.,-1.,-.25,-.0625,.0625,.25,.5,1.,2.)
GAIN=(-.5,-.0625,0.,.125,1.)
SETTINGS=tuple((b,0,0.,g)for b,g in product(START,GAIN))+tuple(product(START,WIDTHS,ALPHAS,GAIN))
RISK=tuple('TW%04d'%(i+1)for i in range(len(SETTINGS)))
RISKS_BY_ID={k:j for j,k in enumerate(RISK)}
DESIGN=dict(zip(RISK,SETTINGS,strict=True))
TOTAL=len(RISK)*WIDTH*len(TRIPLES)*STATE_COUNT


def prior_name(setting):
    b,k,alpha,gain=setting
    if alpha!=0 and k>3:
        return None
    a=Fraction(alpha)
    i=a*20 if k==1 else Fraction(0)
    j=(11 if b=='mixture'else 0)*(1-a)+(20*a if k==3 else 0)
    if i<0 or j<0 or i+j>20 or i!=int(i)or j!=int(j):
        return None
    return mixture.RISK[mixture.SETTINGS.index((int(i),int(j),gain))]


PRIOR={name:prior_name(cfg)for name,cfg in DESIGN.items()if prior_name(cfg)}
require(len(SETTINGS)==len(set(SETTINGS))==1090 and len(TRIPLES)==8 and TOTAL==1287072000
        and set(CP31)<=set(mixture.LEVELS),'P50 scope')


def labels():
    return [dict(r,arm='TWD%03d'%(i+1))for i,r in enumerate(base.labels())]


def mask_labels():
    return [dict(index=i,mask='TWM%03d'%(i+1),kind='CP31',a=v)for i,v in enumerate(CP31)]


def masks(cp31,cp30):
    require(cp31.shape==cp30.shape and cp31.dtype==np.float64,'P50 CP31')
    return cp31[:,None]>=np.asarray(CP31)


def features(query,normal,selected):
    n=len(normal)
    require(query.shape[1:]==normal.shape[1:]==(4,576)and n>=12,'P50 normal feature shape')
    x=m.risk.normalized(np.concatenate((normal,query)).astype(np.float64),n,(0,2))
    values=x[:,m.LAYERS['four']].mean(1)
    background=values.mean(1)
    ordered=np.sort(values,axis=1)
    means={k:ordered[:,-k:].mean(1)for k in (*WIDTHS,2)}
    peaks=tuple(means[k]for k in (1,2,3))
    anchors={'two':means[2],'mixture':mixture.mix(peaks,0,11)}
    out=np.empty((len(selected),len(query)),np.float64)
    for j,name in enumerate(selected):
        b,k,alpha,gain=DESIGN[name]
        if name in PRIOR:
            i,l,t=mixture.DESIGN[PRIOR[name]]
            require(t==gain,'P39 gain')
            term=mixture.mix(peaks,i,l)
        else:
            term=(1.-alpha)*anchors[b]+alpha*means[k]
        out[j]=m.robust(term-gain*background,n)[n:]
    require(np.isfinite(out).all(),'P50 finite robust standardization')
    return out


def prepare(prior,selected=RISK):
    original,tails=prior
    bank=score_source()
    require(bank.datasets==load(original[0]/'inputs.json')['datasets']==load(tails[0]/'inputs.json')['datasets'],
            'P50 cohort identity')
    stamp=study.check()
    risk,by_mask={},{}
    for ph,d in SPLITS:
        ref,query=study.cohort(d,ph)
        require(keyset(query)==bank.datasets[d][ph],'P50 original query order')
        data=study.open_column(d,ph,'input')
        values=np.empty((len(selected),len(query)),np.float64)
        valid=np.zeros(len(query),bool)
        for cat in sorted(ref):
            ids=[i for i,x in enumerate(query)if x['category']==cat]
            normal=study.reference(d,cat)
            require(len(normal)==len(ref[cat]) and not valid[ids].any() and
                   not {query[i]['group_id']for i in ids}&{x['group_id']for x in ref[cat]},'P50 support')
            values[:,ids]=features(data[ids,:4],normal,selected)
            valid[ids]=True
        cp31,cp30=[bank.cp[ph,d][k]for k in ('CP31','CP30')]
        require(valid.all()and mixture.same_bits(cp31,tails[2][f'CP31-{ph}-{d}']),'P50 CP31 source')
        for j,name in enumerate(selected):
            if name in PRIOR:
                require(mixture.same_bits(values[j],tails[2][f'{PRIOR[name]}-{ph}-{d}']),'P50 P39 signal')
        risk[ph,d]=values
        by_mask[ph,d]=masks(cp31,cp30)
        print('features',ph,d,values.shape,flush=True)
    require(study.check()==stamp,'P50 normal archive drift')
    for j,name in enumerate(selected):
        shared,_,_=rd.grid(risk,j)
        require(len(shared)==STATE_COUNT and np.isposinf(shared[-1]),'observed cuts '+name)
    return Inputs(risk,bank.cp,by_mask,bank)


def profile(data):
    seen={}
    result=[]
    for j,name in enumerate(RISK):
        z,k,a,background=DESIGN[name]
        signature=digest([sha(data.risk[key][j].tobytes())for key in SPLITS])
        ref=seen.setdefault(signature,j)
        require(all(mixture.same_bits(data.risk[key][j],data.risk[key][ref])for key in SPLITS),
                'P50 signal duplicate')
        shared,native,_=rd.grid(data.risk,j)
        result.append(dict(index=j,arm=name,base=z,k=k,alpha=a,g=background,prior=PRIOR.get(name,''),
                           first=RISK[ref],sha=signature,shared=len(shared),**{d:len(native[d])for d in DS}))
    return result


def masked(data,j,chosen=range(WIDTH),selected=RISK):
    scope=dict(vars(base),__name__=__name__,WIDTH=WIDTH,RISK=selected)
    yield from bind(base.mask_cells,scope)(data,j,chosen)


def tile(data,j,validate):
    scope=dict(vars(base),__name__=__name__,WIDTH=WIDTH,RISK=RISK,mask_cells=masked)
    return bind(base.tile,scope)(data,j,validate)
