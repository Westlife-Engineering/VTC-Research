"""Construct compensated and univariate signals from frozen visual evidence."""
from pathlib import Path
from types import FunctionType
import sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'concentration'))
import cp_run as original
import cp_data as cd
import rp_overlap as overlap
import rp_summary as summary
from cp_data import (rd,DS,V,M,K,R,p,s,ev,prev,hf,co,pr,hc,study,require,install,keyset,hashfile,
                     load,digest,checked_csv,csv_rows,TOL,REF,scan,run_dir,allocate,AUTH,cm,cohort)
from common6 import sha

TAG='risk-concentration-blend'
ROOT=R/'extension/risk_blend'
LOCK=ROOT/'protocol.json'
OUT=HERE/'results'
Z=tuple(dict.fromkeys([g for g,u in cd.GATES if g!='all']+['MS0566']))
CODES=('CP15','CP30','CP31','CP34','CP35','CP36','CP42','CP47','CP48')
E=(-12,-9,-6,-4,-2,-1,0,1,2,4,6,9,12)
ALPHA=tuple(t*2.**k for k in E for t in (1,-1))
LEVELS=(0.,.5,1.,1.5,2.,2.5,3.)
SIGNALS=(tuple(('risk',v,'',0.)for v in Z)+tuple((mode,'',c,0.) for mode in ('concentration','raw')for c in CODES)
       +tuple(('blend',v,c,k)for k in ALPHA for c in CODES for v in Z))
NAMES=tuple('RB%04d'%(i+1)for i in range(len(SIGNALS)))
DIRECTIONS=rd.DIRECTIONS+tuple(k for k in cd.DIRECTIONS if k not in rd.DIRECTIONS)
ARMS=hf.IDS[list(DIRECTIONS)]
SIZE=rd.BATCH
CHUNKS=rd.CHUNKS+tuple((a,min(a+SIZE,len(ARMS)))for a in range(len(rd.DIRECTIONS),len(ARMS),SIZE))
SPLITS=tuple((ph,d) for ph in ('cal','test') for d in DS)
# Reuse the P27 implementation in a local namespace with the enlarged endpoint set.
# The verifier runs in a fresh process. No shared reference function is modified.
source=overlap.core.block
block=FunctionType(source.__code__,dict(source.__globals__,ARMS=ARMS),source.__name__,source.__defaults__)
require(len(SIGNALS)==len(set(SIGNALS))==2838 and len(DIRECTIONS)==len(set(DIRECTIONS))==1274
        and set(DIRECTIONS)==set(cd.DIRECTIONS)and len(Z)==12 and
        [i for a,b in CHUNKS for i in range(a,b)]==list(range(1274)),'P30 design')


def roster():
    rows=csv_rows(cd.OUT/'directions.csv')
    back={int(v['index']):v for v in rows}
    require(len(rows)==len(back)==len(ARMS)and set(back)==set(DIRECTIONS),'P28 coverage')
    table=[]
    for j,k in enumerate(DIRECTIONS):
        r=dict(back[k])
        other=DIRECTIONS.index(int(r['reverse']))
        require(r['low']==hf.ARMS[ARMS[j][0]]and r['high']==hf.ARMS[ARMS[j][1]]
           and hf.PAIRS[k][::-1]==hf.PAIRS[DIRECTIONS[other]],'pair alignment')
        table.append(dict(row=j,opposite=other,p28=int(r.pop('row')),**{a:b for a,b in r.items()if a!='reverse_row'}))
    return table


def normalized(q,norm):
    loc=np.median(norm,axis=0)
    mad=np.median(np.abs(norm-loc),axis=0)
    v=(q-loc)/np.maximum(mad,1.e-8)/1.4826
    require(np.array_equal(v,rd.m.robust(np.vstack((norm,q)),len(norm))[len(norm):]),'P9 normalization')
    return v,loc,mad


def evidence():
    root=run_dir(cd.TAG)
    inp=load(root/'inputs.json')
    rec=load(root/'accepted.json')
    require(inp['stamp']==original.check()==rec['stamp'] and rec['inputs']==hashfile(root/'inputs.json')and
         inp['indicators']==hashfile(root/'inputs.npz')and all(hashfile(cd.OUT/(k+'.csv'))==v['sha256']
         for k,v in inp['tables'].items()),'P28 sources')
    data=rd.prepare()
    fields,raw,scaled,meta,fixed,ref,old,ctx=data
    ci=[cm.NAMES.index(k) for k in CODES]
    zi=[rd.RISKS.index(k)for k in Z]
    stats=[]
    blocks={}
    with np.load(root/'inputs.npz',allow_pickle=False)as f:
        for ph,d in SPLITS:
            key=ph+'-'+d
            refs,rows=cohort(d,ph)
            require(inp['order'][key]==keyset(rows)==meta[d][ph],'identity')
            risk=fields[ph,d][zi].T
            src=f[key+'-values'][:,ci]
            median=f[key+'-median'][:,ci]
            high=f[key+'-trigger']
            require(np.array_equal(high,np.stack([np.ones(len(rows),bool) if k=='all'else risk[:,Z.index(k)]>=t
                             for k,t in cd.GATES])),'P28 initial routing')
            scaled_c=np.full_like(src,np.nan)
            for product in sorted(refs):
                support=f[d+'-'+product+'-support'][:,ci]
                ix=np.flatnonzero([r['category']==product for r in rows])
                val,loc,mad=normalized(src[ix],support)
                require(np.all(median[ix]==loc)and len(support)==len(refs[product])
                    and not ({v['group_id']for v in refs[product]}&{rows[j]['group_id']for j in ix}),'normal reference')
                scaled_c[ix]=val
                if ph=='cal':
                    for j,c in enumerate(CODES):
                        stats.append(dict(dataset=d,product=product,signal=c,normal=len(support),median=loc[j],
                            mad=mad[j],floor=int(mad[j]<1.e-8)))
            require(np.all(np.isfinite(scaled_c))and np.isfinite(risk).all(),'features')
            blocks[ph,d]=tuple(np.ascontiguousarray(t.T)for t in (risk,src,scaled_c))
    require(len(stats)==28*len(CODES) and sum(len(v[0].T)for v in blocks.values())==16399,'scope')
    return (blocks,raw,scaled,meta,fixed,ref,old,ctx),stats


def signal(x,j):
    risk,orig,norm=x
    mode,g,c,t=SIGNALS[j]
    if mode=='risk':
        return risk[Z.index(g)]
    k=CODES.index(c)
    if mode=='raw':
        return orig[k]
    if mode=='concentration':
        return norm[k]
    return risk[Z.index(g)]+t*norm[k]


def project(data,j):
    blocks,raw,scaled,meta,fixed,ref,old,ctx=data
    values={k:signal(v,j) for k,v in blocks.items()}
    z,native,ix=rd.grid({k:v[None]for k,v in values.items()},0)
    name=NAMES[j]
    mode,g,c,a=SIGNALS[j]
    if mode=='risk'and g in rd.PREVIOUS:
        require(np.array_equal(z,old[rd.PREVIOUS[g]][0]),'P26 risk')
    pieces={}
    small={}
    for d in DS:
        pieces[d]={}
        small[d]={}
        for product,v in raw[d].items():
            select=[]
            for ph,pos in zip(('cal','test'),v[-2:],strict=True):
                q=values[ph,d][pos]
                select.append(np.column_stack((np.zeros_like(q),q)))
            pieces[d][product]=(*select,*v[2:])
            small[d][product]=(*select,*scaled[d][product][2:])
    gate=next(iter(pieces[K].values()))[1]
    exact=tuple((v[0],gate,*v[2:])for v in ctx)
    require(np.isfinite(z[:-1]).all()and (np.diff(z)>0).all(),'finite sorted signal')
    probes=np.asarray(LEVELS)*np.sqrt(1+a*a) if mode!='raw'else np.empty(0)
    extra=dict(name=name,index=j,kind=mode,risk=g,code=c,alpha=a,shared=len(z),states=len(z)*len(ARMS),
               **{d:len(native[d])for d in DS},score=digest([sha(values[k].tobytes())for k in SPLITS]))
    axis=dict(joint=z,**native,thresholds=probes,fixed=np.searchsorted(z,probes),**{
                ph+'-'+d:arr for (ph,d),arr in values.items()})
    return ((z,native,ix),1,pieces,small,fixed,ref,exact),axis,extra
