"""Class-only oracle, constant choices, and a risk switch. No selections for deployment."""
import argparse
from collections import defaultdict
import sys
import time
import numpy as np
import analyze as a
from limit import DIR,OUT
from binary_limit import report

from common6 import (ALL, DS, HERE, allocate, csv_rows, hashfile, keyset, load, require, run_dir)
from analysis6 import checked_csv
from policy_run import fixed
from verification.archived import install
sys.path.insert(0,str(DIR.parent/'conditional'))
import prepare


def run(mode,verify):
    start=time.time()
    archive=install()
    seal=a.check()
    prior=prepare.check()
    if mode=='full':
        sys.path.insert(0,str(DIR.parent/'challengers'))
        from challenger_plan import tag as ctag
    parents=[]
    for d in DS:
        for s in ('cal','test'):
            parents.append(a.original(s,d))
            if mode!='original':
                parents.append(a.extra(s,d))
            if mode=='full':
                parents.append(ctag(s,d))
    sets=a.menus(mode)
    spec=dict(archive=archive,seal=seal,condition=prior,
              gates=hashfile(prepare.g.RUN/'risk/complete.json'),scope=mode,
              sources={k:hashfile(DIR/k) for k in ('binary_limit.py','binary_assess.py',
                       'test_binary.py','limit.py','analyze.py')},
              archives={k:hashfile(run_dir(k)/'accepted.json') for k in parents},
              menus={k:list(v) for k,v in sets.items()})
    tag='binary-limits-'+mode
    folder=run_dir(tag) if verify else allocate(tag,[run_dir(k).name for k in parents],diagnostic=spec)
    require(load(folder/'config.json')['scope']['diagnostic']==spec,'protocol mismatch')
    summary=[]
    products=[]
    for ds in DS:
        cq,c,arms=a.data(mode,'cal',ds,archive,seal)
        tq,t,order=a.data(mode,'test',ds,archive,seal)
        require(arms==order,'mismatched endpoints')
        anchor={s['arm']:s for s in csv_rows(HERE/'results/quality.csv') if s['dataset']==ds}
        cap=int(anchor['AP192']['fp'])
        data={'labels':(np.zeros(len(c),bool),np.array([bool(s['gold']) for s in tq])),
              'fixed_gate':tuple(prepare.state(s,ds,prior)[:,0].astype(bool) for s in ('cal','test')),
              'constant':(np.zeros(len(c),bool),np.zeros(len(t),bool))}
        for name,choices in sets.items():
            idx=[arms.index(b) for b in choices]
            for key,(cg,tg) in data.items():
                info,rows=report(ds,name,choices,c[:,idx],t[:,idx],cq,tq,cap,key,cg,tg)
                if name in anchor:
                    v=anchor[name]
                    for r in info:
                        if not r['possible']:
                            require(int(v['fp'])>cap and r['objective']!='auroc','feasible singleton')
                        else:
                            require(all(r[k]==int(v[k]) for k in ('fp','micro_tp','tp')) and
                                    abs(r['auroc']-float(v['auroc']))<1.e-12,'singleton')
                summary.extend(info)
                products.extend(rows)
        print('checked',mode,ds,time.time()-start,flush=True)
    tables={k:checked_csv(OUT/f'{mode}_binary_{k}.csv',v,verify)
             for k,v in [('summary',summary),('products',products)]}
    fixed(folder/'accepted.json',dict(spec=spec,tables=tables),verify)
    print('verified',folder.name,tables,'wall',time.time()-start,'cpu',time.process_time(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('original','factor','full'))
    p.add_argument('--verify',action='store_true')
    args=p.parse_args()
    run(args.mode,args.verify)
