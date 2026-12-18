"""P31 conditional A5 use and exact sweep of the first visual threshold."""
from itertools import product
from pathlib import Path
from types import FunctionType
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'risk_blend'))
import rb_data as rb
import rb_compact as store
from rb_data import (rd,DS,V,M,K,R,p,s,ev,prev,hf,co,pr,hc,study,require,install,keyset,hashfile,
                         load,digest,checked_csv,csv_rows,TOL,REF,scan,run_dir,allocate,AUTH,cm,cd,cohort,sha)
from rb_compact import PANEL,FULL,RAW

TAG='conditional-standardization'
ROOT=R/'extension/risk_crossing'
LOCK=ROOT/'protocol.json'
OUT=HERE/'results'
PARENT='three-actions'
RISK=('MS0296','MS0297','MS0298','MS0060','MS0566','MS1339')
CODES=('CP31','CP30')
WITNESSES=(.435696935861624,.42678279344653824)
REAL=tuple(dict.fromkeys((*WITNESSES,.355,.36,.365,.37,.43,.435,.44,.445,*(i/40 for i in range(41)))))
QUANTILES=(.05,.25,.5,.75,.95)
SPLITS=rb.SPLITS
STATES=('ZO','FO','FR','LO','LR')
LOW=tuple('X_RO_2_'+k for k in STATES)
UPPER=tuple('X_'+d+'O_8_'+k for d in ('O','R')for k in STATES)
BKG=('ST','A5_side_1','A5_side_3','A5_side_5')
SIDES=('concentrated','diffuse')
ACTIONS=tuple(product(LOW,UPPER,BKG,SIDES))+tuple((a,b,a,y)for a,b,y in product(LOW,UPPER,SIDES))+tuple(
           (a,a,c,y)for a,c,y in product(LOW,BKG,SIDES))
STEPS=tuple([('absolute',u)for u in REAL]+[('normal',q)for q in QUANTILES])
SETTINGS=tuple((z,c,m,t)for z,c in product(RISK,CODES)for m,t in STEPS)
NAMES=tuple('RG%04d'%(j+1)for j in range(len(SETTINGS)))
LEVELS=(0.,.5,1.,1.25,1.32,1.4,1.5,1.95,2.,2.5,3.)
VIRTUAL=tuple(dict.fromkeys((u,b)if side==SIDES[0]else (b,u)for _,u,b,side in ACTIONS))
COLUMNS=(*LOW,*('inner_%03d'%i for i in range(len(VIRTUAL))),*REF)
CHOICES=np.asarray([(LOW.index(a),len(LOW)+VIRTUAL.index((b,c)if y==SIDES[0]else (c,b)))for a,b,c,y in ACTIONS],np.int32)
BATCH=60
CHUNKS=tuple((j,min(j+BATCH,len(ACTIONS)))for j in range(0,len(ACTIONS),BATCH))
TAGS=('W2','W2B','cross')
source=rb.source
block=FunctionType(source.__code__,dict(source.__globals__,ARMS=CHOICES),source.__name__,source.__defaults__)
require(len(ACTIONS)==len(set(ACTIONS))==540 and len(REAL)==51 and len(SETTINGS)==672 and
        len(VIRTUAL)==220 and len(COLUMNS)==len(set(COLUMNS)) and len(CHOICES)==540
        and all(len(np.unique(CHOICES[a:b]))<=len(scan.STATIC)for a,b in CHUNKS),'P31 layout')


def labels():
    return [dict(line=i,arm='RGD%03d'%(i+1),low=a,upper=b,other=c,side=y,
         type=TAGS[0 if a==c else 1 if a==b else 2],concentrated=VIRTUAL[w-len(LOW)][0],
         diffuse=VIRTUAL[w-len(LOW)][1],upper_slot=int(w),
         ST=ACTIONS.index((a,b,'ST',y))if c in BKG else -1,
         W2=ACTIONS.index((a,b,a,y))if a!=b else -1,
         W2B=ACTIONS.index((a,a,c,y))if c!=a else -1,
         reverse=ACTIONS.index((a,b,c,SIDES[1-SIDES.index(y)])))for i,((a,b,c,y),(l,w))in
         enumerate(zip(ACTIONS,CHOICES,strict=True))]


def support():
    folder=run_dir(cd.TAG)
    inputs=load(folder/'inputs.json')
    require(inputs['indicators']==hashfile(folder/'inputs.npz')and
        load(folder/'accepted.json')['inputs']==hashfile(folder/'inputs.json'),'CP inputs')
    raw_data,normal=rb.evidence()
    blocks,raw,_,meta,static,refs,_,ctx=raw_data
    cache,quant={},[]
    with np.load(folder/'inputs.npz',allow_pickle=False)as bank:
        for phase,d in SPLITS:
            cats,q=cohort(d,phase)
            require(inputs['order'][phase+'-'+d]==keyset(q)==meta[d][phase],'aligned inputs')
            names=meta[d]['columns']
            ci=[cm.NAMES.index(k)for k in CODES]
            x=blocks[phase,d][1][[rb.CODES.index(k)for k in CODES]]
            require(np.array_equal(x,bank[phase+'-'+d+'-values'][:,ci].T),'CP order')
            cut=np.full((len(QUANTILES),len(CODES),len(q)),np.nan)
            for key in sorted(cats):
                base=bank[d+'-'+key+'-support'][:,ci]
                b=np.quantile(base,QUANTILES,axis=0,method='linear')
                a=np.flatnonzero([r['category']==key for r in q])
                cut[:,:,a]=b[:,:,None]
                require(len(base)==len(cats[key]) and
                    np.array_equal(np.repeat(np.median(base,axis=0)[None,:],len(a),0),
                                       bank[phase+'-'+d+'-median'][a][:,ci]),'support medians')
                if phase=='cal':
                    for i,k in enumerate(QUANTILES):
                        for j,c in enumerate(CODES):
                            quant.append(dict(dataset=d,category=key,n=len(base),code=c,q=k,u=b[i,j]))
            require(np.isfinite(cut).all(),'quantiles')
            cache[phase,d]=(blocks[phase,d][0][[rb.Z.index(k)for k in RISK]],x,cut)
    require(len(quant)==280 and set((*LOW,*UPPER,*BKG,*REF))<=set(names),'support coverage')
    return (cache,raw,meta,static,refs,ctx),quant


def experiment(index,cache):
    z,c,method,cut=SETTINGS[index]
    i=RISK.index(z)
    j=CODES.index(c)
    risk,mask={},{}
    for split,(x,cp,q)in cache.items():
        risk[split]=x[i]
        u=cut if method=='absolute' else q[QUANTILES.index(cut),j]
        mask[split]=cp[j]>=u
    grid=rd.grid({k:v[None]for k,v in risk.items()},0)
    thresholds=np.array(LEVELS)
    axis=dict(joint=grid[0],**grid[1],thresholds=thresholds,fixed=np.searchsorted(grid[0],thresholds),
          **{ph+'-'+d:risk[ph,d]for ph,d in SPLITS},**{ph+'-'+d+'-concentrated':mask[ph,d]for ph,d in SPLITS})
    return risk,mask,grid,axis


def matrix(x,mask,lo,inner,refs):
    return np.column_stack((x[:,lo],np.where(mask[:,None],x[:,inner[:,0]],x[:,inner[:,1]]),x[:,refs]))


def project(data,index):
    cache,raw,meta,static,refs,ctx=data
    risk,mask,grid,axis=experiment(index,cache)
    items,merged,fixed={},{},{}
    for d in DS:
        names=meta[d]['columns']
        lo,ref=([names.index(k)for k in keys]for keys in (LOW,REF))
        cols=np.array([[names.index(u),names.index(b)]for u,b in VIRTUAL],np.int32)
        items[d]={}
        for cat,(_,_,y,a,b,_,j,k)in raw[d].items():
            parts=[]
            signals=[]
            for ph,r,x in [('cal',j,a),('test',k,b)]:
                q=risk[ph,d][r]
                signals.append(np.column_stack((np.zeros_like(q),q)))
                parts.append(matrix(x,mask[ph,d][r],lo,cols,ref))
            items[d][cat]=(*signals,y,*parts,None,j,k)
        merged[d]=hf.rounded(items[d])
        fixed[d],check=hf.static(d,items[d],COLUMNS)
        require(all(np.array_equal(v,refs[d][k]) for k,v in check.items()) and
                np.array_equal(fixed[d][:len(LOW)],static[d][lo]),'frozen controls '+d)
    exact=[]
    for j,pool in enumerate((items,merged)):
        _,signal,y,_,scores,_,_,ix=next(iter(pool[K].values()))
        require(np.array_equal(y>0,ctx[j][0])and np.array_equal(ix,np.arange(len(y))),'K order')
        exact.append((ctx[j][0],signal,scores,*ctx[j][3:]))
    z,c,method,u=SETTINGS[index]
    info=dict(index=index,name=NAMES[index],risk=z,code=c,rule=method,threshold=u,
        shared=len(grid[0]),states=len(grid[0])*len(ACTIONS),
        **{d:len(grid[1][d])for d in DS},concentrated=sum(int(v.sum())for v in mask.values()),
        bits=digest([sha(mask[k].tobytes())for k in SPLITS]))
    return (grid,1,items,merged,fixed,refs,tuple(exact)),axis,info
