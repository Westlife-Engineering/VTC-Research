"""Load the P4 branches and authenticated P9 signals without learning from test scores."""
from pathlib import Path
import sys
import numpy as np
DIR=Path(__file__).resolve().parent
sys.path.insert(0,str(DIR.parent/'centering'))
import center as s
from center import R,DS,g,p4,load,require,hashfile,digest,checked_csv,run_dir,keyset,install
from statistics6 import read_calibration
from common6 import csv_rows

OUT=DIR/'results'
ROOT=R/'extension/gate_limits'
P22=DIR.parent/'pressure/results/grid'
MULTI=('MS1339','MS0025','MS0924','MS1266')
SIGNALS=('P4','MS0740','MS0165','MS0924','mean4')
PH=('cal','test')
KEYS=tuple(g.PROBES)
TOL=1.e-14


def source(phase,d):
    return 'shape-'+phase+'-'+d


def split(phase,d,stamp):
    q,u=p4.get(phase,d,stamp)
    h=p4.state(phase,d,stamp)
    z=np.load(g.RUN/'risk'/p4.tag(phase,d)/'z.npy',allow_pickle=False)
    require(np.array_equal(z>=2.,h[:,0]),'P4 gate')
    folder=run_dir(source(phase,d))
    rec=load(folder/'accepted.json')
    m=load(folder/'maps.json')
    require(rec['maps']==hashfile(folder/'maps.json') and rec['stamp']==m['stamp']
         and rec['order']==m['order']==keyset(q) and rec['run']==m['run']==folder.name and
         all(hashfile(folder/(k+'.npy'))==v for k,v in m['files'].items()) and
         all(hashfile(run_dir(k)/'accepted.json')==v for k,v in rec['scope']['inputs'].items()),'P9 sources')
    mtx=np.load(folder/'normalized.npy',mmap_mode='r',allow_pickle=False)
    v=mtx[:,[m['columns'].index(a) for a in (*MULTI,'MS0740','MS0165')]]
    risk=np.ascontiguousarray(np.column_stack((z,v[:,4],v[:,5],v[:,2],v[:,:4].mean(1))),dtype=np.float64)
    score=np.ascontiguousarray(u[:,[g.ARMS.index(a) for a in g.ALIAS]],dtype=np.float64)
    require(risk.shape==(len(q),5) and score.shape==(len(q),221)
          and np.isfinite(score).all() and np.isfinite(risk).all(),'split')
    for i in range(0,len(KEYS),128):
        sl=slice(i,i+128)
        raw=u[:,len(g.CONTROLS):][:,sl]
        require(np.array_equal(np.where(h[:,0,None],score[:,g.RIGHT[sl]],score[:,g.LEFT[sl]]),raw),'P4 replay')
    print('signed',d,phase,risk.shape,'peak disagreement',abs(v[:,0]-z).max(),
           'positive gate counts',(risk>=2.).sum(0),flush=True)
    return q,risk,score


def products(d,stamp):
    c,a,u=split('cal',d,stamp)
    q,b,x=split('test',d,stamp)
    ci={r['id'] for r in c}
    qi={r['id'] for r in q}
    require(len(ci)==len(c) and len(qi)==len(q) and not ci&qi
          and not {r['group_id'] for r in c}&{r['group_id'] for r in q}
          and not any(r['gold'] for r in c),'calibration isolation')
    labels=np.asarray([0 if not r['gold'] else (1 if r.get('micro') else 2) for r in q],dtype=np.int8)
    folder=run_dir(p4.tag('cal',d))
    require(hashfile(folder/'cuts.json')==load(folder/'accepted.json')['cuts'],'cuts integrity')
    cuts=read_calibration(folder/'cuts.json').cuts
    cats=sorted(set(r['category'] for r in c))
    require(cats==sorted(set(r['category'] for r in q))==sorted(cuts),'products')
    out={}
    for cat in cats:
        ix=np.array([i for i,r in enumerate(c) if r['category']==cat])
        iy=np.array([i for i,r in enumerate(q) if r['category']==cat])
        t=np.asarray([cuts[cat][k] for k in KEYS])
        out[cat]=(a[ix],b[iy],labels[iy],u[ix],x[iy],t,ix,iy)
    return out


if __name__=='__main__':
    install()
    stamp=p4.check()
    for d in DS:
        records=products(d,stamp)
        print(d, len(records),sum(len(x[0]) for x in records.values()),
             sum((np.bincount(x[2],minlength=3) for x in records.values())),flush=True)
