"""P29. Independently rebuild the real answers, score simplified variants and replay paired draws."""
from argparse import ArgumentParser
from pathlib import Path
import time
import numpy as np
import tri_select as ts
import cp_frequency as freq
from tri_select import (DS,V,M,K,REF,TOL,require,load,digest,keyset,hashfile,cd,cm,run_dir,OUT,ROOT,
                      TAG,HERE,TRIPLES,CHOICES,CHUNKS,p,s,install,checked_csv,NAMES,prior,ROLES,PARTS,
                      ORDER,PHASES,STEPS,run,IDS,UNION)
from tri_data import AUTH,allocate
from route_statistics import METRICS,RAW,REPS,SEED

FILES=('REPLAY.md','tri_select.py','tri_replay.py','test_tri_replay.py','../concentration/cp_frequency.py',
       '../concentration/cp_replay.py','../concentration/cp_choices.py','../gate_limits/rebuild.py',
       '../risk_panorama/rp_sample.py','../draw_run.py','../route_statistics.py','../conditional/resample.py',
       '../centering/center.py','../../statistics6.py','../../stats_bootstrap6.py','../operations/control.py',
       '../authority.py')


def source(stage,d):
    return 'three-'+stage+'-raw-'+d


def tag(stage,d):
    return 'three-'+stage+'-paired-'+d


def path(stage):
    return ROOT/('replay-'+stage)


def tables(stage):
    return OUT/'replay'/stage


def record(stage):
    return path(stage)/'accepted.json'


def spec(stage,stamp):
    base=run_dir(TAG)
    return dict(files={k:hashfile(HERE/k)for k in FILES},authorization=AUTH,stage=stage,protocol=stamp,
        input=hashfile(base/'inputs.json'),sweep=hashfile(base/'accepted.json') if stage=='complete'else '',
        replay=prior.check(),normal=hashfile(run_dir(s.NORMAL)/'accepted.json'),roles=list(ROLES),seed=SEED,
        replicates=REPS,metrics=list(METRICS),quality=list(freq.QUALITY),product=list(RAW),
        parents={prior.prior(d):hashfile(run_dir(prior.prior(d))/'accepted.json') for d in DS},
        endpoints=list(UNION),order=[list(z)for z in ORDER],panels=list(PARTS))


def profile(stage,verify):
    stamp=run.check()
    config=spec(stage,stamp)
    rows,expected,proofs,meta=ts.locations(stamp,stage)
    columns,aliases,bank=ts.assign(rows,meta)
    keys={k:checked_csv(tables(stage)/(k+'.csv'),q,verify)for k,q in
          [('cases',rows),('columns',columns),('aliases',aliases)]}
    arrays=p.compress(path(stage)/'paths.npz',dict(**bank,**expected),verify)
    design=dict(**config,parts=proofs,tables=keys,paths=arrays)
    receipt=s.rs.fixed(record(stage),dict(design=design,stamp=digest(design)),verify)
    require(spec(stage,stamp)==config,'candidate materials')
    print('profile',stage,verify,len(rows),len(columns),receipt['stamp'],flush=True)


def check(stage):
    receipt=load(record(stage))
    design=receipt['design']
    stamp=run.check()
    require(receipt['stamp']==digest(design) and spec(stage,stamp)==
          {k:v for k,v in design.items()if k not in ('parts','paths','tables')}, 'P29 replay signature')
    base=run_dir(TAG)
    require(all(v==hashfile(base/'cells'/(k.split('/')[0])/f'{int(k.split("/")[1]):05}.json')
           for k,v in design['parts'].items()),'P29 receipts')
    require(all(v['sha256']==hashfile(tables(stage)/(k+'.csv'))for k,v in design['tables'].items())
         and design['paths']==hashfile(path(stage)/'paths.npz'),'P29 assignments')
    return receipt['stamp']


def data(stage):
    rows,columns,alias=(ts.td.csv_rows(tables(stage)/(k+'.csv'))for k in ('cases','columns','aliases'))
    names=tuple(r['arm']for r in columns)
    require(names[:len(REF)]==REF and len(names)==len(set(names)) and [r['case']for r in rows]==
            [r['case']for r in alias],'column identity')
    ix={role:np.array([int(r[role]) for r in alias],np.int64) for role in ROLES}
    require(all((col>=0).all()for k,col in ix.items()if k!='Bm'),'missing arms')
    return rows,columns,names,ix


def means(d,rows,lib):
    cats=sorted({r['category']for r in rows})
    weights=np.stack([lib[d,key][0].mean(0)for key in cats])
    product=np.array([cats.index(r['category'])for r in rows])
    projected=weights[:,[s.STATIC.index(a)for a in CHOICES]]
    return product,projected


def assemble(d,ph,items,lib,bank,f):
    rows,cols,names,idx=items
    q,_,x=prior.read(d,ph)
    expected=load(run_dir(TAG)/'inputs.json')['order'][ph+'-'+d]
    require(expected==keyset(q)and set(UNION)<=set(x),'answer identity')
    product,mu=means(d,q,lib)
    h,z=[f[f'{ph}-{d}-{k}']for k in ('trigger','values')]
    u=ORDER.index((ph,d))
    start,end=np.r_[0,bank['stops']][u:u+2]
    require(end-start==len(q),'phase size')
    table=np.stack([x[k]for k in UNION])
    take=bank['instructions'][:,start:end]
    routes=bank['branches'][:,start:end]
    rowindex=np.arange(len(q))
    out=table[take,rowindex]
    for j,col in enumerate(cols):
        if col['mode']=='Bm':
            i=IDS[col['base']]
            out[j]=table[i]+(mu[product,take[j]]-mu[product,i])
    for j,r in enumerate(rows):
        name,code=r['cell'].split('-')
        low,high,other=[r[k]for k in ('low','upper','other')]
        h0=h[NAMES.index(name)]
        a=z[:,cm.NAMES.index(code)]>=float(r['t'])
        use=h0&(a if r['side']=='concentrated'else ~a)
        rest=h0&~use
        mask=routes[j]
        require(np.array_equal(mask==1,use)and np.array_equal(mask==2,rest),'independent routing')
        for k,tt in ts.roles(r).items():
            slot=idx[k][j]
            if slot<0:
                require(k=='Bm'and 'I_12'in(low,high,other),'normal support exclusion')
                continue
            require(np.array_equal(np.array(tt)[mask],take[slot]),'independent identity '+k)
            l,u,b=[UNION[r0]for r0 in tt]
            if k=='Bm':
                # No extra LLM call. Use only L and product-specific normal means.
                left=mu[product,IDS[l]]
                score=x[l]+np.where(use,mu[product,IDS[u]]-left,np.where(rest,mu[product,IDS[b]]-left,0.))
            else:
                score=np.where(use,x[u],np.where(rest,x[b],x[l]))
            require(np.array_equal(out[slot],score),'independent readout '+k)
    require(np.isfinite(out).all(),'support')
    return q,np.ascontiguousarray(out.T)


def wins(d,a,b):
    if d==K:
        return a[...,8]>b[...,8]+TOL
    return (a[...,0]>b[...,0])&(a[...,1]<=b[...,1])&(a[...,7]>=b[...,7]-TOL)


def exact(d,res,x):
    n=len(res['quality'])
    slots=np.arange(len(REF),n)[:,None]
    flags,legacy,bits,near=freq.decisions(d,res,x,slots)
    if d!=K:
        require(np.array_equal(flags,legacy),'strict masks')
    for i,k in enumerate(freq.FLAGS):
        res[k][len(REF):]=flags[:,0,i]
    res.update(bits=bits[:,0],near=near[:,0],first_flags=legacy[:,0])


def readout(stage,d,items,lib):
    rows,cols,names,idx=items
    with np.load(path(stage)/'paths.npz',allow_pickle=False)as a:
        bank={k:a[k]for k in ('branches','stops','instructions')}
        expected=a[d]
    with np.load(run_dir(cd.TAG)/'inputs.npz',allow_pickle=False)as f:
        cal,test=[assemble(d,ph,items,lib,bank,f)for ph in PHASES]
    cuts,values=prior.metrics(d,names,cols,cal,test)
    exact(d,values,test[1])
    quality=values['quality'][idx['W']]
    require(np.array_equal(quality[:,:7],expected[:,:7]) and
            np.allclose(quality[:,7:],expected[:,7:],atol=TOL,rtol=0),'exact count and rank '+d)
    print('checked',stage,d,'cases',len(rows),'scores',len(names),'full',int(values['full'][idx['W']].sum()),
           'ties',int(values['near'].sum()),flush=True)
    return cal,test,cuts,values


def reconcile(items,values):
    rows,cols,names,idx=items
    def all_lib(fn):
        return np.logical_and.reduce([fn(d,values[d]) for d in DS])
    current={}
    for name,flag in (('raw','raw'),('spare_iso_omit','full')):
        current[name]=all_lib(lambda d,v:v[flag][idx['W']])
    full=current['spare_iso_omit']
    for name,other in zip(('over_U','over_B','over_W2'),('GU','GB','W2'),strict=True):
        current[name]=all_lib(lambda d,v:wins(d,v['quality'][idx['W']],v['quality'][idx[other]]))
    current['full_U_W2']=full&current['over_U']&current['over_W2']
    current['full_all']=current['full_U_W2']&current['over_B']
    drop=full.copy()
    for d in (V,M):
        worst=values[d]['omissions'][idx['W']].min(1)
        drop&=(worst[:,0]>=2)&(worst[:,1]>=1)
    current['drop_both']=drop
    current['drop_U_W2']=drop&current['full_U_W2']
    current['drop_all']=drop&current['full_all']
    center=np.array([bool(int(r['interior']))for r in rows])
    for name,scope in (('inside','spare_iso_omit'),('inside_all','full_all'),
                       ('inside_drop_all','drop_all'),('inside_drop_U_W2','drop_U_W2')):
        current[name]=center&current[scope]
    require(set(current)==set(PARTS),'decision panel')
    for k,u in current.items():
        require(np.array_equal(u,[int(r[k])for r in rows]),'independent gates '+k)


def validate(stage,d,stamp,names,quality):
    draws,_,cats=s.rs.read_draws(tag(stage,d),d,names,stamp,[source(stage,d)])
    observed=np.stack([draws[k][0]for k in METRICS],axis=1)
    require(np.allclose(observed,quality[:,[0,1,2,7,8,9]],rtol=0,atol=TOL),'draw point')
    parent=prior.prior(d)
    ref=load(run_dir(parent)/'accepted.json')['config']
    old,_,cat=s.rs.read_draws(parent,d,ref['arms'],ref['stamp'],[prior.rep.source('complete',d)])
    require(cat==cats and all(np.array_equal(draws[k][:,:24],old[k][:,:24])for k in METRICS),
            'P27 draw alignment')


def process(stage,d,workers,verify):
    stamp=check(stage)
    items=data(stage)
    names=items[2]
    cal,test,cuts,values=readout(stage,d,items,s.library())
    parent=prior.prior(d)
    # The early archive records local P29 shard hashes in its signed inventory.
    parents=[run_dir(parent).name,run_dir(cd.TAG).name,run_dir(TAG).name]
    folder=run_dir(source(stage,d))if verify else allocate(source(stage,d),parents,
                                      dataset=d,stamp=stamp,stage=stage)
    arrays=p.compress(folder/'readout.npz',dict(**values,cal=cal[1],test=test[1]),verify)
    rec=dict(stamp=stamp,cal=keyset(cal[0]),test=keyset(test[0]),columns=list(names),dataset=d,
             config=hashfile(folder/'config.json'),archive=arrays,thresholds=cuts.digest,
             products=sorted(cuts.cuts),run=folder.name)
    s.rs.fixed(folder/'accepted.json',rec,verify)
    prior.registered(tag(stage,d),d,names,cal,test,cuts,stamp,[source(stage,d)],workers,verify)
    validate(stage,d,stamp,names,values['quality'])
    require(check(stage)==stamp,'frozen')
    print('accepted',stage,d,verify,stamp,flush=True)


def check_sources(stage,d,stamp,names):
    folder=run_dir(source(stage,d))
    rec=load(folder/'accepted.json')
    require(rec['stamp']==stamp and rec['run']==folder.name and rec['columns']==list(names)
            and rec['config']==hashfile(folder/'config.json') and rec['dataset']==d
            and rec['archive']==hashfile(folder/'readout.npz'),'readout receipt')
    return folder,rec


def recheck(stage):
    stamp=check(stage)
    items=data(stage)
    lib=s.library()
    results={d:readout(stage,d,items,lib)[-1]for d in DS}
    reconcile(items,results)
    print('reconstructed',stage,stamp,flush=True)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('stage',choices=STEPS)
    parser.add_argument('action',choices=('profile','recheck',*DS))
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    install()
    if args.action=='profile':
        profile(args.stage,args.verify)
    elif args.action=='recheck':
        recheck(args.stage)
    else:
        process(args.stage,args.action,args.workers,args.verify)
