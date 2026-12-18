"""P29d. Complete fixed-gate replay for 15^3 assignments under each of the four P29b gates."""
from argparse import ArgumentParser
from itertools import product
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/k)for k in ('lambda_levels','tri_frontier')]
import ll_run as ll
import tf_replay as tf
from ll_run import (tri,ts,DS,V,M,K,REF,TOL,p,s,run_dir,require,load,digest,keyset,hashfile,install,prior,
         AUTH,allocate,RAW,METRICS,REPS,SEED,checked_csv,cd,R,csv_rows,cohort,CODES)
from common6 import sha
import design

ROOT=R/'extension/lambda_background'
OUT=HERE/'results'
BETA=('ZO','FO','FR','LO','LR')
LAM=(2,4,8)
GRID=tuple(product(LAM,BETA))
BG={design.B[b]+design.C[c]:(b,c)for b,c in design.STATES}
NAMES=tuple(design.CELLS[('res','base',k,*BG[e])]for k,e in GRID)
INDEX={a:i for i,a in enumerate(GRID)}
N=len(GRID)
ACTIONS=np.asarray(tuple(product(range(N),repeat=3)),np.int16)
FILES=('PLAN.md','lb_run.py','test_lb.py','../lambda_levels/ll_run.py','../tri_frontier/tf_replay.py',
       '../three_actions/tri_replay.py','../three_actions/tri_select.py','../concentration/cp_frequency.py',
       '../concentration/cp_replay.py','../draw_run.py','../route_statistics.py','../../statistics6.py',
       '../../stats_bootstrap6.py','../operations/control.py','../authority.py','../design.py')
ORDER=ts.ORDER


def pos(g,l,u,b):
    return ((g*N+l)*N+u)*N+b


def source(d):
    return 'lambda-background-raw-'+d


def tag(d):
    return 'lambda-background-paired-'+d


def config():
    return dict(previous=ll.check(),parents={k:hashfile(run_dir(k)/'accepted.json')for d in DS
          for k in (ll.tag(d),ll.source(d))},sweep=hashfile(run_dir(tri.TAG)/'inputs.json'),
          files={k:hashfile(HERE/k)for k in FILES},grid=list(NAMES),authorization=AUTH,arms=list(REF),
          draws=REPS,seed=SEED,metrics=list(METRICS),raw=list(RAW),cells=list(CODES),order=[list(x)for x in ORDER])


def grid_rows(centers,policies):
    old={(r['cell'],r['pattern']):int(r['column'])for r in policies}
    rows=[]
    for g,ref in enumerate(centers):
        for t in ACTIONS:
            l,u,b=map(int,t)
            require(pos(g,l,u,b)==len(rows),'grid order')
            letters=[GRID[k][1]for k in t]
            pattern=''.join(str(GRID[k][0])for k in t)
            source=old[ref['cell'],pattern]if set(letters)=={'FO'}else -1
            rows.append(dict(case=f'LB{1+len(rows):05}',cell=ref['cell'],t=ref['t'],previous=source,
                  pattern=pattern,background='-'.join(letters),common=int(len(set(letters))==1),
                  low=NAMES[l],upper=NAMES[u],other=NAMES[b],actions=len(set(t)),
                  levels=len(set(pattern)),U=BETA.index(letters[1]),all_B=pos(g,l,b,b),all_U=pos(g,l,u,u),
                  replace_U=pos(g,l,l,b),replace_B=pos(g,l,u,l),flip=pos(g,l,b,u)))
    require(len(rows)==13500 and len(old)==sum(r['previous']>=0 for r in rows)==108,'extent')
    return rows


def profile(verify):
    doc=config()
    rows=ll.inputs()[0]
    i=[j for j,r in enumerate(rows)if r['scope']=='inside'and r['center']=='1']
    ref=[rows[j]for j in i]
    require([r['cell']for r in ref]==['H05-'+k for k in CODES]and set(NAMES)<=set(ts.IDS),'gate anchors')
    with np.load(ll.ROOT/'paths.npz',allow_pickle=False)as a:
        path=a['branches'][i]
        stops=a['stops']
    meta=load(run_dir(tri.TAG)/'inputs.json')
    want,end=ts.routes([{**r,'U':int(r['U']),'B':int(r['B'])}for r in ref],meta)
    require(np.array_equal(want,path)and np.array_equal(end,stops)and
       all(set(np.unique(z))=={0,1,2}for z in path),'exact branches')
    cases=grid_rows(ref,csv_rows(ll.OUT/'policies.csv'))
    proof=p.compress(ROOT/'paths.npz',dict(branches=path,stops=stops),verify)
    tables={k:checked_csv(OUT/(k+'.csv'),q,verify)for k,q in (
              ('gates',ref),('cases',cases))}
    spec=dict(**doc,paths=proof,tables=tables)
    receipt=s.rs.fixed(ROOT/'accepted.json',dict(design=spec,stamp=digest(spec)),verify)
    require(config()==doc,'source stable')
    print('accepted profile',verify,receipt['stamp'],path.shape,len(cases),flush=True)


def check():
    rec=load(ROOT/'accepted.json')
    spec=rec['design']
    require(digest(spec)==rec['stamp']and config()=={k:v for k,v in spec.items()if k not in ('tables','paths')}
        and hashfile(ROOT/'paths.npz')==spec['paths']and
        all(hashfile(OUT/(k+'.csv'))==q['sha256']for k,q in spec['tables'].items()),'protocol')
    return rec['stamp']


def matrix(x,gate,actions):
    require(x.ndim==2 and x.shape[1]==len(gate)and actions.shape[1]==3,'geometry')
    dst=np.empty((len(actions),len(gate)),x.dtype)
    for i in range(3):
        m=np.flatnonzero(gate==i)
        dst[:,m]=x[:,m][actions[:,i]]
    return dst


def material(d,ph,bank):
    q,_,x=prior.read(d,ph)
    meta=load(run_dir(tri.TAG)/'inputs.json')
    start,end=np.r_[0,bank['stops']][ORDER.index((ph,d)):ORDER.index((ph,d))+2]
    require(end-start==len(q)and keyset(q)==meta['order'][ph+'-'+d],'aligned rows')
    y=np.stack([x[k]for k in NAMES])
    z=np.empty((len(REF)+len(CODES)*N**3,len(q)),np.float64)
    z[:len(REF)]=np.stack([x[k]for k in REF])
    for j,gate in enumerate(bank['branches'][:,start:end]):
        target=z[24+j*N**3:24+(j+1)*N**3]
        target[:]=matrix(y,gate,ACTIONS)
        for i in range(0,N**3,512):
            take=ACTIONS[i:i+512,:][:,gate]
            require(np.array_equal(target[i:i+512],y[take,np.arange(len(q))]),'independent score')
    return q,z


def infer(d):
    rows=csv_rows(OUT/'cases.csv')
    with np.load(ROOT/'paths.npz',allow_pickle=False)as a:
        c,allcal=material(d,'cal',a)
        t,alltest=material(d,'test',a)
    owners,slots,sign=tf.coalesce(allcal,alltest)
    picked=owners[24:]-24
    names=(*REF,*(rows[i]['case']for i in picked))
    cols=[dict(arm=name,mode='W')for name in names]
    cal=(c,np.ascontiguousarray(allcal[owners].T))
    test=(t,np.ascontiguousarray(alltest[owners].T))
    del allcal,alltest
    cuts,x=prior.metrics(d,names,cols,cal,test)
    tri.exact(d,x,test[1])
    matched=np.array([int(x['previous'])for x in rows])
    ids=np.flatnonzero(matched>=0)
    old=run_dir(ll.source(d))
    require(hashfile(old/'readout.npz')==load(old/'accepted.json')['archive'],'parent archive')
    with np.load(old/'readout.npz',allow_pickle=False)as v:
        a,b=np.r_[np.arange(24),slots[ids]],np.r_[np.arange(24),matched[ids]]
        for key,value in [('cal',cal[1]),('test',test[1]),('cuts',x['cuts'])]:
            require(np.array_equal(value[:,a],v[key][:,b]),'legacy '+key)
        require(np.allclose(x['quality'][a],v['quality'][b],rtol=0,atol=TOL)and
            np.array_equal(x['full'][a],v['full'][b]),'parent decisions')
    print('aligned',d,len(names),'full',x['full'][slots].sum(),'prior',len(ids),flush=True)
    return names,cal,test,cuts,dict(**x,cal=cal[1],test=test[1],slots=slots,old=b,now=a)


def validate(d,stamp,names,x):
    draws,product,cats=s.rs.read_draws(tag(d),d,names,stamp,[source(d)])
    past=load(run_dir(ll.tag(d))/'accepted.json')['config']
    old,_,oldcats=s.rs.read_draws(ll.tag(d),d,past['arms'],past['stamp'],[ll.source(d)])
    require(cats==oldcats and np.array_equal(np.stack([product[k]for k in RAW],1),x['products'])and
          np.allclose(np.stack([draws[k][0]for k in METRICS],1),x['quality'][:,[0,1,2,7,8,9]],rtol=0,atol=TOL),
          'products and points')
    for k in METRICS:
        require(np.array_equal(draws[k][:,x['now']],old[k][:,x['old']]),'legacy paired draws '+k)
    return draws,cats


def run(d,verify,workers,smoke):
    stamp=check()
    names,cal,test,cuts,x=infer(d)
    if smoke:
        return
    deps=[run_dir(k).name for k in (tri.TAG,cd.TAG,ll.source(d),ll.tag(d))]
    folder=run_dir(source(d))if verify else allocate(source(d),deps,stamp=stamp,dataset=d)
    proof=p.compress(folder/'readout.npz',x,verify)
    rec=dict(run=folder.name,stamp=stamp,config=hashfile(folder/'config.json'),dataset=d,
             columns=list(names),archive=proof,cal=keyset(cal[0]),test=keyset(test[0]),
             products=sorted(cuts.cuts),thresholds=cuts.digest)
    s.rs.fixed(folder/'accepted.json',rec,verify)
    prior.registered(tag(d),d,names,cal,test,cuts,stamp,[source(d)],workers,verify)
    validate(d,stamp,names,x)
    require(check()==stamp,'unchanged')
    print('accepted',d,verify,stamp,len(names),flush=True)


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('action',choices=('profile',*DS))
    cli.add_argument('--workers',type=int,default=4)
    parser=cli.add_mutually_exclusive_group()
    parser.add_argument('--verify',action='store_true')
    parser.add_argument('--smoke',action='store_true')
    a=cli.parse_args()
    install()
    if a.action=='profile':
        profile(a.verify)
    else:
        run(a.action,a.verify,a.workers,a.smoke)
