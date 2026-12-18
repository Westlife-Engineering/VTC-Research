"""P32. Cross the suppression applied to the low and dispersed branches at fixed residual strength."""
from itertools import product
from pathlib import Path
from types import FunctionType
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'risk_crossing'))
import rg_data as rg
import rg_probe as prior
from rg_data import (DS,V,M,K,R,rb,p,s,ev,hf,pr,co,require,install,keyset,hashfile,load,digest,sha,scan,
     checked_csv,csv_rows,TOL,REF,run_dir,allocate,AUTH,cm,cd,cohort,PANEL,STATES,LEVELS,SPLITS,LOW,UPPER,SIDES)
ROOT=R/'extension/adaptive_coverage'
OUT=HERE/'results'
TAG='conditional-coverage'
LOCK=ROOT/'protocol.json'
RISK=('MS0296','MS0297','MS0298','MS0566')
CODES=('CP30','CP31','CP34','CP35','CP47','CP48')
BKG=(*LOW,'ST','A5_side_3','D3_high_count_144')
ACTIONS=tuple(product(LOW,UPPER,BKG,SIDES))
VIRTUAL=tuple(dict.fromkeys((u,b)if side==SIDES[0]else (b,u)for _,u,b,side in ACTIONS))
COLUMNS=(*LOW,*('inner_%03d'%i for i in range(len(VIRTUAL))),*REF)
CHOICES=np.asarray([(LOW.index(a),len(LOW)+VIRTUAL.index((u,b)if y==SIDES[0]else (b,u)))for a,u,b,y in ACTIONS],np.int32)
CHUNKS=tuple((j,j+64 if j+64<len(ACTIONS)else len(ACTIONS))for j in range(0,len(ACTIONS),64))
WITNESS=(('TF23755','H05',1.32),('TF25628','H04',1.25),('TF19007','H05',1.32),
         ('TF08071','H04',1.25),('TF19914','H06',1.25),('TF04723','H06',1.25))
HG={'H04':'MS0296','H05':'MS0297','H06':'MS0298'}
Q=(0.,.005,*(j/32 for j in range(1,32)),.995,1.)
require(len(ACTIONS)==800 and len(VIRTUAL)==160 and len(COLUMNS)==len(set(COLUMNS))and
    len(Q)==35 and sorted(Q)==list(Q)and all(len(np.unique(CHOICES[a:b]))<=len(scan.STATIC)
       for a,b in CHUNKS),'layout')


def bound(fn,**overrides):
    return FunctionType(fn.__code__,dict(fn.__globals__,**overrides),fn.__name__,fn.__defaults__)


def labels():
    def at(l,u,b,y):
        return ACTIONS.index((l,u,b,y))
    return [dict(line=i,arm=f'ACD{i+1:03}',low=l,upper=u,other=b,side=y,
            type=('same'if b==l else 'suppression' if b in LOW else b),low_bg=l[-2:],
            upper_D=u[2],upper_bg=u[-2:],other_bg=b[-2:]if b in LOW else '',
            concentrated=VIRTUAL[w-len(LOW)][0],diffuse=VIRTUAL[w-len(LOW)][1],
            W2=at(l,u,l,y),ST=at(l,u,'ST',y),A5=at(l,u,'A5_side_3',y),D3=at(l,u,BKG[-1],y),
            reverse=at(l,u,b,SIDES[1-SIDES.index(y)]))
         for i,((l,u,b,y),(_,w))in enumerate(zip(ACTIONS,CHOICES,strict=True))]


def anchors():
    rec=load(prior.BASE/'accepted.json')
    require(digest(rec['design'])==rec['stamp']==prior.PROFILE,'catalogue')
    rows=[]
    for tag,g,t in WITNESS:
        at=int(tag[2:])-1
        key='selections/part-%03d.csv'%(1+at//4000)
        path=HERE.parent/'tri_frontier/results'/key
        require(hashfile(path)==rec['design']['tables'][key]['sha256'],'catalogue section')
        row=csv_rows(path)[at%4000]
        gate,cp=row['cell'].split('-')
        require(row['case']==tag and gate==g and cp in CODES and
               (HG[g],t)in cd.GATES,'old gates')
        names=tuple(row[k]for k in ('low','upper','other','side'))
        require(names in ACTIONS,'prior choices')
        rows.append((tag,HG[g],cp,float(row['t']),ACTIONS.index(names)))
    return rows


def thresholds():
    source=run_dir(cd.TAG)
    rec=load(source/'inputs.json')
    require(hashfile(source/'inputs.json')==load(source/'accepted.json')['inputs']and
         hashfile(source/'inputs.npz')==rec['indicators'],'CP bank')
    with np.load(source/'inputs.npz',allow_pickle=False)as bank:
        keys=sorted(k for k in bank.files if k.endswith('-support'))
        x=np.vstack([bank[k]for k in keys])
    require(len(keys)==28 and x.shape==(876,len(cm.NAMES)) and np.isfinite(x).all(),'normal bank')
    rows=[]
    for case,_,c,t,_ in anchors():
        rows.append(dict(code=c,rule='prior',q='',threshold=t,source=case))
    for c in CODES:
        x0=x[:,cm.NAMES.index(c)]
        require(x0.min()>=0 and x0.max()<2.,'concentration range')
        cut=np.quantile(x0,Q,method='linear')
        rows.extend(dict(code=c,rule='pooled',q=x,threshold=float(t),source='')for x,t in zip(Q,cut,strict=True))
        rows.extend(dict(code=c,rule='endpoint',q='',threshold=u,source='')for u in (0.,2.))
    return rows


GRID=thresholds()
SETTINGS=tuple((z,k['code'],k['rule'],k['threshold'])for k in GRID for z in RISK)
NAMES=tuple(f'AC{i+1:04}'for i in range(len(SETTINGS)))
require(len(SETTINGS)==912 and len(set(SETTINGS))==912,'axes')


def support():
    data,_=rb.evidence()
    blocks,raw,_,meta,fixed,ref,_,ctx=data
    present=set((*LOW,*UPPER,*BKG,*REF))
    cache={}
    for split,(z,c,_)in blocks.items():
        cache[split]=(z[[rb.Z.index(a)for a in RISK]],c[[rb.CODES.index(k)for k in CODES]])
        require(present<=set(meta[split[1]]['columns']),'endpoints')
        require(np.isfinite(c).all()and np.min(c)>=0 and np.max(c)<2.,'constant gate support')
    require(GRID==thresholds(),'stable normal quantiles')
    return (cache,raw,meta,fixed,ref,ctx),GRID


def experiment(index,cache):
    z,cp,rule,u=SETTINGS[index]
    risk={sp:a[RISK.index(z)] for sp,(a,_)in cache.items()}
    mask={sp:b[CODES.index(cp)]>=u for sp,(_,b)in cache.items()}
    grid=rg.rd.grid({k:v[None]for k,v in risk.items()},0)
    t=np.array(LEVELS)
    axis=dict(joint=grid[0],**grid[1],thresholds=t,fixed=np.searchsorted(grid[0],t),
         **{ph+'-'+d:risk[ph,d]for ph,d in SPLITS},**{ph+'-'+d+'-concentrated':mask[ph,d]for ph,d in SPLITS})
    require(len(grid[0])==16400,'continuous z')
    return risk,mask,grid,axis


project=bound(rg.project,experiment=experiment,NAMES=NAMES,SETTINGS=SETTINGS,VIRTUAL=VIRTUAL,ACTIONS=ACTIONS,COLUMNS=COLUMNS)
block=bound(rb.source,ARMS=CHOICES)
