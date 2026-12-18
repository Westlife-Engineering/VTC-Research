"""Exact crossover of P13 G and U endpoints, with a new calibration distribution per path."""
from collections import Counter
from itertools import product
from pathlib import Path
import argparse
import sys
import time
import unittest
import numpy as np
from common6 import DS,R,cohort,digest,hashfile,keyset,load,put,require,run_dir
from analysis6 import keyed,checked_csv
from statistics6 import read_calibration
from verification.archived import install

DIR=Path(__file__).resolve().parent
ROOT=R/'extension/paired_binary'
LOCK=ROOT/'protocol.json'
OUT=DIR/'results'
sys.path.insert(0,str(DIR.parent))
from authority import allocate,AUTH
sys.path.insert(0,str(DIR.parent/'transmission'))
import replay_channel as p13
from replay_channel import design as p,normal_response
import route_statistics as rs
import exact
from policy_run import fixed

KINDS=('actual','removed','only','restore')
PREFIX=('','REM_','ONLY_','')
METRICS=('micro_tp','fp','tp','auroc')
FILES=('PLAN.md','paired.py','exact.py','test_exact.py','../authority.py','../transmission/channel.py',
       '../transmission/replay_channel.py','../transmission/assess_channel.py')
MODES=('U','G')
LINE=tuple(product(p.SIGNALS,p.T,MODES))
CENTER=tuple(z for z in p.T if 1.<=z<=3.)


def parents(phase,ds):
    return (p13.tag(phase,ds),p13.prior.maps.tag(phase,ds),*(
        (tag('cal',ds),'channel-assess-'+ds) if phase=='test' else ()))


def tag(phase,ds):
    return f'paired-binary-{phase}-{ds}'


def spec():
    return dict(method={n:hashfile(DIR/n) for n in FILES},parent=p13.check(),modes=list(MODES),
                metrics=list(METRICS),signals=list(p.SIGNALS),t=list(p.T),sub=list(CENTER),
                keysets={tag(k,ds):keyset(cohort(ds,k)[1]) for k,ds in product(('cal','test'),DS)},
                inputs={n:hashfile(run_dir(n)/'accepted.json') for ds in DS for n in
                     (p13.tag('cal',ds),p13.tag('test',ds),'channel-assess-'+ds)},
                scope=AUTH)


def check():
    meta=load(LOCK)
    require(meta['spec']==spec() and meta['stamp']==digest(meta['spec']),'crossover drift')
    return meta['stamp']


def seal():
    before=spec()
    suite=unittest.defaultTestLoader.loadTestsFromName('test_exact')
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    require(not LOCK.exists() and result.wasSuccessful() and result.testsRun>=8 and not result.skipped
            and before==spec() and len(CENTER)==15,'incomplete tests')
    put(LOCK,dict(spec=before,stamp=digest(before),sealed=time.time(),tests=result.testsRun))
    print('seal',check())


def locations(phase,ds,stamp,verify):
    deps=parents(phase,ds)
    parents_sha={k:hashfile(run_dir(k)/'accepted.json') for k in deps}
    expected=dict(experiment=stamp,inputs=parents_sha,phase=phase,dataset=ds)
    name=tag(phase,ds)
    folder=run_dir(name) if verify else allocate(name,[run_dir(k).name for k in deps],**expected)
    conf=load(folder/'config.json')
    require(conf['scope']==expected and conf['created']>=load(LOCK)['sealed']
            and all(conf['created']>=load(run_dir(k)/'accepted.json')['sealed'] for k in deps),
            'parent chronology')
    return folder,expected


def panel(phase,ds,stamp,verify):
    begin=time.time()
    root,expected=locations(phase,ds,stamp,verify)
    test=phase=='test'
    if test:
        prior=run_dir(tag('cal',ds))
        cal=load(prior/'accepted.json')
        require(cal['experiment']==stamp and cal['dataset']==ds and cal['phase']=='cal','wrong normal law')
    records={}
    q,x,meta=p13.data(phase,ds,p13.check())
    choice=meta['choices']
    groups=Counter(t['group_id'] for t in q)
    z=p13.prior.maps.fields(phase,ds,p13.prior.maps.check())
    require(keyset(q)==load(LOCK)['spec']['keysets'][tag(phase,ds)],'split drift')
    if test:
        ref=keyed(rs.read('channel-assess-'+ds,'by_product',p13.check()),'category','arm')
    else:
        baseline=read_calibration(run_dir(p13.tag(phase,ds))/'cuts.json').cuts
        require(not any(t['gold'] for t in q),'invalid normal calibration')
    data=[]
    checks=[]
    for cat in sorted({s['category'] for s in q}):
        ix=np.flatnonzero([v['category']==cat for v in q])
        eligible=np.array([groups[q[i]['group_id']]==1 for i in ix])
        rules,means,sd,g,se,paired=p.endpoints(normal_response(ds,cat))
        changed=not np.array_equal(rules['U'],rules['G'])
        table={}
        if test and changed:
            require(eligible.all(),'test groups require blocked expectation')
            file='law-'+cat+'.json'
            require(hashfile(prior/file)==cal['records'][file],'wrong threshold distribution')
            table=load(prior/file)
            y=np.array([0 if not q[i]['gold'] else 1 if q[i].get('micro') else 2 for i in ix])
        raw=x[ix,:len(p.ALL)][:,p.HOST]
        decisions=[]
        worst=0.
        for u,t,m in LINE:
            arm=p.SEEN[u,m,t]
            assignment=choice[ix,p.PATHS.index(arm)]
            high=z[ix,p.m.PATHS.index(u)]>=t
            eps=rules[m]
            indices=np.arange(len(ix)),high.astype(int)
            require(np.array_equal(assignment,p.HOST[eps[indices[1]]]),'P13 route mismatch')
            decisions.append(assignment)
            if not changed:
                continue
            for k,values in enumerate(exact.shifts(raw,means,eps,p.ANCHOR,high)):
                code=arm+'/'+KINDS[k]
                original=PREFIX[k]+arm
                v=values[indices]
                require(np.array_equal(v,x[ix,p.ARMS.index(original)]),'replayed score '+code)
                if not test:
                    law=exact.cut_law(values,high,eligible)
                    step=(95*len(ix)+99)//100-1
                    thresholds=np.partition(values,step,axis=0)[step]
                    native=np.partition(v,step)[step]
                    require(native==baseline[cat][original],'original calibration')
                    table[code]=[native,thresholds.tolist(),int(high.sum()),law.tolist()]
                else:
                    native,frozen,mass,law=table[code]
                    base=exact.fixed(np.array([native,native]),np.column_stack((v,v)),y)[0]
                    target=np.array([float(ref[cat,original][a]) for a in METRICS])
                    worst=max(worst,float(np.abs(base-target).max()))
                    pair=exact.fixed(np.array(frozen),values,y)
                    shuffled=exact.expectation(np.asarray(law),values,y,int(high.sum()))
                    row=dict(dataset=ds,category=cat,arm=arm,mode=m,kind=KINDS[k],signal=u,t=t,
                             center=int(t in CENTER),normal_high=mass,test_high=int(high.sum()),n=len(y),
                             low=p.FORMULA[eps[0]],high=p.FORMULA[eps[1]],G=g[eps[1],eps[0]])
                    for j,key in enumerate(METRICS):
                        row.update({key+'_low':pair[0,j],key+'_high':pair[1,j],
                                    key+'_actual':base[j],key+'_random':shuffled[j],
                                    key+'_routing':base[j]-shuffled[j]})
                    data.append(row)
        if not changed:
            require(all(np.array_equal(a,b) for a,b in zip(decisions[::2],decisions[1::2],strict=True)),
                    'same endpoints should give same choices')
        require(worst<1.e-12,'replayed metrics')
        if changed and not test:
            file='law-'+cat+'.json'
            if not verify and not (root/file).exists():
                put(root/file,table)
            require(load(root/file)==table,'cutoff calibration drift')
            records[file]=hashfile(root/file)
        checks.append(dict(dataset=ds,phase=phase,category=cat,changed=int(changed),rows=len(ix),
            pinned=int((~eligible).sum()),cases=len(LINE),laws=len(table),max_error=worst,
            U_low=p.FORMULA[rules['U'][0]],U_high=p.FORMULA[rules['U'][1]],
            G_low=p.FORMULA[rules['G'][0]],G_high=p.FORMULA[rules['G'][1]]))
        print(phase,ds,cat,len(table),len(data),time.time()-begin,flush=True)
    records['audit.csv']=checked_csv(root/'audit.csv',checks,verify)['sha256']
    require(sum(r['changed'] for r in checks)==dict(VisA=2,MVTec=7,KSDD2=0)[ds],'products')
    if test and data:
        records['details.csv']=checked_csv(root/'details.csv',data,verify)['sha256']
    require(stamp==check(),'end verification')
    fixed(root/'accepted.json',dict(**expected,run=root.name,order=keyset(q),records=records),verify)
    print('accepted',tag(phase,ds),root.name,time.time()-begin,time.process_time(),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('action',choices=('seal','cal','test'))
    ap.add_argument('--verify',action='store_true')
    args=ap.parse_args()
    install()
    if args.action=='seal':
        seal()
    else:
        code=check()
        for ds in DS:
            panel(args.action,ds,code,args.verify)
