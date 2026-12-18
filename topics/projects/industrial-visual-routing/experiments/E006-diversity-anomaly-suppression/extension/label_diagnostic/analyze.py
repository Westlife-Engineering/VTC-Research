"""P14c. Off-line class diagnostics on the complete sealed binary crossover."""
from collections import Counter
from itertools import product
from pathlib import Path
import sys
import argparse
import time
import unittest
import numpy as np
from common6 import DS, R, csv_rows, digest, hashfile, keyset, load, put, require, run_dir
from analysis6 import checked_csv, keyed
from verification.archived import install
from partition import NAMES, GROUPS, PAIRS, OUTCOMES, evaluate, decompose

DIR=Path(__file__).resolve().parent
ROOT=R/'extension/label_diagnostic'
LOCK=ROOT/'protocol.json'
OUT=DIR/'results'
sys.path.insert(0,str(DIR.parent/'paired_binary'))
import paired as pb
from paired import exact, p, p13, fixed, KINDS, PREFIX, CENTER, MODES, LINE, normal_response
from authority import AUTH,allocate

TAGS=('cal','test')
FILES=('PLAN.md','partition.py','test_partition.py','analyze.py','../authority.py',
       '../paired_binary/paired.py','../paired_binary/exact.py')
EFFECTS=('calibration','class','subtype','within')
ORDER=('first','last','mean')
CALS=('native','random')
EPS=1.e-10


def tag(ds):
    return 'label-diagnostic-'+ds


def parents(ds):
    return (pb.tag('cal',ds),pb.tag('test',ds),p13.tag('test',ds),p13.prior.maps.tag('test',ds))


def spec():
    return dict(files={k:hashfile(DIR/k) for k in FILES},prior=pb.check(),auth=AUTH,
                kinds=list(KINDS),methods=list(MODES),grid=[list(row) for row in LINE],
                outputs=list(OUTCOMES),effects=list(EFFECTS),order=list(ORDER),groups=list(GROUPS),
                breakdown=list(PAIRS),test=list(NAMES),cal=list(CALS),
                inputs={t:hashfile(run_dir(t)/'accepted.json') for ds in DS for t in parents(ds)})


def check():
    rec=load(LOCK)
    require(rec['spec']==spec() and rec['stamp']==digest(rec['spec']),'protocol mismatch')
    return rec['stamp']


def seal():
    before=spec()
    tests=unittest.defaultTestLoader.loadTestsFromName('test_partition')
    result=unittest.TextTestRunner(verbosity=2).run(tests)
    require(result.wasSuccessful() and result.testsRun>=8 and not result.skipped and before==spec()
            and not LOCK.exists(),'test or protocol failure')
    put(LOCK,dict(spec=before,stamp=digest(before),sealed=time.time(),tests=result.testsRun))
    print('sealed',check(),flush=True)


def prior(ds,phase):
    root=run_dir(pb.tag(phase,ds))
    meta=load(root/'accepted.json')
    require(meta['experiment']==pb.check() and meta['phase']==phase and meta['dataset']==ds
            and meta['run']==root.name and all(hashfile(root/k)==r for k,r in meta['records'].items()),
            'missing prior evidence')
    return root,meta


def open_run(ds,stamp,verify):
    deps=parents(ds)
    scope=dict(stamp=stamp,ds=ds,dependencies={k:hashfile(run_dir(k)/'accepted.json') for k in deps})
    folder=run_dir(tag(ds)) if verify else allocate(tag(ds),[run_dir(k).name for k in deps],**scope)
    rec=load(folder/'config.json')
    require(rec['scope']==scope and rec['created']>=load(LOCK)['sealed'] and
            all(rec['created']>=load(run_dir(k)/'accepted.json')['sealed'] for k in deps),
            'unsigned predecessor or stale config')
    return folder,scope


def run(ds,stamp,verify):
    start=time.time()
    root,scope=open_run(ds,stamp,verify)
    cal,_=prior(ds,'cal')
    test,src=prior(ds,'test')
    records=csv_rows(test/'audit.csv')
    old=keyed(csv_rows(test/'details.csv'),'category','arm','kind') if ds!='KSDD2' else {}
    q,x,meta=p13.data('test',ds,p13.check())
    require(src['order']==keyset(q),'changed image order')
    groups=Counter(r['group_id'] for r in q)
    z=p13.prior.maps.fields('test',ds,p13.prior.maps.check())
    traces=[]
    counts=[]
    log=[]
    for rec in records:
        cat=rec['category']
        ix=np.flatnonzero([s['category']==cat for s in q])
        rules,mu,*_=p.endpoints(normal_response(ds,cat))
        change=not np.array_equal(rules['U'],rules['G'])
        require(len(ix)==int(rec['rows']) and change==bool(int(rec['changed'])) and
                all(p.FORMULA[rules[m][i]]==rec[m+'_'+side] for m in MODES for i,side in enumerate(('low','high'))),
                'different static controls')
        if change:
            require(all(groups[q[i]['group_id']]==1 for i in ix),'dependent samples')
            y=np.asarray([0 if not q[i]['gold'] else 1 if q[i].get('micro') else 2 for i in ix])
            table=load(cal/('law-'+cat+'.json'))
            raw=x[ix,:len(p.ALL)][:,p.HOST]
        worst=0.
        n=0
        for signal,t,m in LINE:
            arm=p.SEEN[signal,m,t]
            gates=z[ix,p.m.PATHS.index(signal)]>=t
            ep=rules[m]
            require(np.array_equal(p.HOST[ep[gates.astype(int)]],meta['choices'][ix,p.PATHS.index(arm)]),
                    'wrong endpoint')
            if not change:
                continue
            if m=='U':
                count=dict(dataset=ds,category=cat,signal=signal,t=t,center=int(t in CENTER))
                for j,g in enumerate(GROUPS):
                    count[g]=int((y==j).sum())
                    count[g+'_high']=int(gates[y==j].sum())
                counts.append(count)
            for h,(kind,v) in enumerate(zip(KINDS,exact.shifts(raw,mu,ep,p.ANCHOR,gates),strict=True)):
                a=old[cat,arm,kind]
                at=v[np.arange(len(ix)),gates.astype(int)]
                require(np.array_equal(at,x[ix,p.ARMS.index(PREFIX[h]+arm)]) and int(a['test_high'])==int(gates.sum()),
                        'native allocation drift')
                cut,_,_,law=table[arm+'/'+kind]
                alarms=np.stack((v>cut,exact.alarm(np.asarray(law),v)))
                states,mass,wins=evaluate(v,y,gates,alarms)
                pieces=decompose(states)
                row=dict(dataset=ds,category=cat,arm=arm,mode=m,signal=signal,t=t,
                         center=int(t in CENTER),kind=kind)
                for j,k in enumerate(OUTCOMES):
                    target=np.asarray([float(a[k+'_'+u]) for u in ('actual','random','routing')])
                    observed,shuffled=states[0,-1,j],states[1,0,j]
                    worst=max(worst,float(np.max(np.abs(target-[observed,shuffled,observed-shuffled]))))
                    for c,i in product(range(2),range(4)):
                        row[f'{k}_{CALS[c]}_{NAMES[i]}']=states[c,i,j]
                    for o,u in enumerate(ORDER):
                        for b,part in enumerate(EFFECTS):
                            row[f'{k}_{u}_{part}']=pieces[o][b,j]
                for j,b in product(range(4),range(4)):
                    for name,arr in (('mass',mass),('win',wins)):
                        row[f'{name}_{NAMES[j]}_{PAIRS[b]}']=arr[j,b]
                traces.append(row)
                n+=1
        log.append(dict(dataset=ds,category=cat,changed=int(change),paths=len(LINE),rows=n,
                        n=len(ix),max_error=worst))
        require(worst<EPS and n==int(change)*len(LINE)*len(KINDS),'crossover drift')
        if n:
            print(ds,cat,n,worst,time.time()-start,flush=True)
    tables={'checks':log}
    if traces:
        tables.update(diagnostics=traces,counts=counts)
    require(len(traces)==len(old)==len(counts)*8 and stamp==check(),'wrong number of cases')
    cert={k:checked_csv(root/(k+'.csv'),data,verify) for k,data in tables.items()}
    fixed(root/'accepted.json',dict(**scope,run=root.name,order=keyset(q),outputs=cert),verify)
    print('accepted',tag(ds),root.name,len(traces),time.time()-start,time.process_time(),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('action',choices=('seal','run'))
    ap.add_argument('--verify',action='store_true')
    q=ap.parse_args()
    install()
    if q.action=='seal':
        seal()
    else:
        stamp=check()
        for ds in DS:
            run(ds,stamp,q.verify)
