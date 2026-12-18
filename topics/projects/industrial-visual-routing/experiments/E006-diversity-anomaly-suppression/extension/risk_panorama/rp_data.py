"""P27. Authenticated frozen risk axes and P26 forward/reverse endpoints."""
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'host_frontier'))
import hf_report as prev
from hf_report import (hc,hf,co,install,hashfile,load,digest,run_dir,require,checked_csv,
                       s,p,pr,scan,R,REF,ev,DS,V,M,K,SIGNALS,TOL,DEN)
from hf_inputs import csv_rows,AUTH,allocate
from authority import END
sys.path.insert(0,str(HERE.parent/'map_shape'))
import measure as study
from measure import m
from common6 import keyset,sha

ROOT=R/'extension/risk_panorama'
LOCK=ROOT/'protocol.json'
OUT=HERE/'results'
TAG='risk-panorama'
RISKS=(*m.PATHS,'mean4')
PREVIOUS=dict(zip(('MS1339',*SIGNALS[1:]),SIGNALS,strict=True))
INDICES=tuple(RISKS.index(k)for k in scan.inp.MULTI)
P4=RISKS.index('MS1339')
GATE=hf.OUT/'successful_lines.csv'
ACCEPT=prev.BUNDLE/'accepted.json'
ORIGIN=sorted({int(v['index']) for v in csv_rows(GATE)})
DIRECTIONS=tuple(ORIGIN+[hf.NUM[b,a]for a,b in (hf.PAIRS[i]for i in ORIGIN)])
ARMS=hf.IDS[np.array(DIRECTIONS)]
BATCH=96
CHUNKS=tuple((a,min(a+BATCH,len(DIRECTIONS)))for a in range(0,len(DIRECTIONS),BATCH))
require(len(RISKS)==1414 and len(ORIGIN)==275 and len(set(DIRECTIONS))==550 and
        ARMS.dtype==np.int32,'P27 dimensions')


def parents():
    return [hc.name(k) for k in SIGNALS]+[study.tag(ph,d)for ph,d in study.SPLITS]


def roster():
    catalog=hf.catalog()
    rows=[]
    for j,h in enumerate(DIRECTIONS):
        values=catalog[h]
        rev=(j+275)%550
        require(values['index']==h and DIRECTIONS[rev]==values['reverse'],'reverse order')
        rows.append(dict(row=j,opposite=rev,origin='forward'if j<275 else 'reverse',**values))
    return rows


def validate():
    old=load(ACCEPT)
    require(old['stamp']==hc.check() and old['reference']==list(REF),'P26 summary')
    selected=set()
    for k in SIGNALS:
        path=prev.BUNDLE/(k+'.npz')
        require(hashfile(path)==old['tables'][k] and old['parents'][k]==
                hashfile(run_dir(hc.name(k))/'accepted.json'),'P26 panels')
        with np.load(path,allow_pickle=False)as f:
            rows=f['counts'][:,prev.PANEL.index('raw')]
            selected.update((k,i,int(rows[i]))for i in np.flatnonzero(rows))
    published={(x['signal'],int(x['index']),int(x['raw']))for x in csv_rows(GATE)}
    require(selected==published and len(selected)==615,'P26 successful lines')
    require(study.__file__==str(HERE.parent/'map_shape/measure.py'),'P9 import')


def fields(ph,d,stamp):
    x=study.fields(ph,d,stamp)
    require(x.shape[1]==1413 and x.dtype==np.float64 and np.isfinite(x).all(),'P9 axis')
    z=np.load(scan.g.RUN/'risk'/scan.p4.tag(ph,d)/'z.npy',allow_pickle=False)
    require(np.array_equal(z,x[:,P4]),'P4 coverage')
    a,b,c,e=INDICES
    mean=(x[:,a]+x[:,b]+x[:,c]+x[:,e])/4.
    return np.ascontiguousarray(np.column_stack((x,mean)).T)


def prepare():
    validate()
    stamp=study.check()
    blocks={(ph,d):fields(ph,d,stamp)for ph,d in study.SPLITS}
    original,scaled,meta,fixed,refs,grids,_,ctx=hf.evidence()
    for d,data in original.items():
        c,t=[blocks[ph,d] for ph in ('cal','test')]
        for a,b,y,cal,test,_,i,j in data.values():
            ix=np.array([RISKS.index(k)for k in PREVIOUS])
            require(np.array_equal(a,c[ix][:,i].T) and np.array_equal(b,t[ix][:,j].T),'P26 risk inputs')
            require(len(y)==len(test)==len(j)and len(cal)==len(i),'P26 alignment')
    return blocks,original,scaled,meta,fixed,refs,grids,ctx


def grid(blocks,j):
    native={d:np.r_[np.unique(np.r_[blocks['cal',d][j],blocks['test',d][j]]),np.inf]for d in DS}
    shared=np.unique(np.concatenate(list(native.values())))
    require(len(shared)<=16400 and np.isinf(shared[-1])and len(shared)>=2,'common axis')
    ix={d:np.searchsorted(native[d],shared)for d in DS}
    return shared,native,ix


def signals(blocks):
    groups={}
    dev={r['arm']:r for r in csv_rows(m.OUT/'development.csv')if r['arm']in m.PATHS}
    inv={r['arm']:r for r in csv_rows(m.OUT/'inventory.csv')}
    require(tuple(inv)==m.PATHS and len(dev)==1413,'P9 signal series')
    for key,expected in [('ap','MS0740'),('auroc','MS0739')]:
        require(max(dev,key=lambda k:float(dev[k][key]))==expected,'development')
    out=[]
    for j,name in enumerate(RISKS):
        code=digest([sha(x[j].tobytes())for x in blocks.values()])
        k=groups.setdefault(code,j)
        if k!=j:
            require(all(np.array_equal(x[j],x[k])for x in blocks.values()),'repeated signal')
        row=inv.get(name,dict(arm=name,family='mean4',field='four',level='',value='',threshold=''))
        a=dev.get(name,dict(auroc='',ap=''))
        shared,native,_=grid(blocks,j)
        out.append(dict(index=j,**row,previous=PREVIOUS.get(name,''),focus=int(name in m.FOCUS),
                   dev_auroc=a['auroc'],dev_ap=a['ap'],first=RISKS[k],key=code,
                   shared=len(shared),**{d:len(native[d])for d in DS}))
    require(sum(r['shared']for r in out)==20102875 and len(out)==1414,'joint state count')
    return out


def select(context,j):
    blocks,original,scaled,meta,fixed,ref,old,ctx=context
    name=RISKS[j]
    shared,native,ix=grid(blocks,j)
    if name in PREVIOUS:
        prior=old[PREVIOUS[name]]
        require(np.array_equal(shared,prior[0]) and all(np.array_equal(native[d],prior[1][d])
                for d in DS),'previous axes')
    signal=0 if j==P4 else 1
    # P26's first slot invokes the P4-at-2 calibration check. Slot 1 is an unconstrained gate.
    def project(x):
        return x[:,None]if signal==0 else np.column_stack((np.zeros_like(x),x))
    raw,small={},{}
    for d in DS:
        cal,test=[blocks[ph,d][j]for ph in ('cal','test')]
        raw[d]={}
        small[d]={}
        for cat,q in original[d].items():
            a,b=project(cal[q[-2]]),project(test[q[-1]])
            raw[d][cat]=(a,b,*q[2:])
            small[d][cat]=(a,b,*scaled[d][cat][2:])
    gate=next(iter(raw[K].values()))[1]
    exact=tuple((v[0],gate,*v[2:])for v in ctx)
    return (shared,native,ix),signal,raw,small,fixed,ref,exact


if __name__=='__main__':
    install()
    x=prepare()
    table=signals(x[0])
    print(len(table),sum(r['shared']for r in table),sum(r['arm']==r['first']for r in table),flush=True)
    for j in [*map(RISKS.index,PREVIOUS),193]:
        print(RISKS[j],len(select(x,j)[0][0]),flush=True)
