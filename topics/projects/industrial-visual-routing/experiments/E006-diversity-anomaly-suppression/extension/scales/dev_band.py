"""Post hoc breadth and relative sensitivity on the 631 development examples."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import time

import numpy as np
from common6 import (allocate, csv_rows, hashfile, load, require, run_dir)
from analysis6 import checked_csv
from verification.archived import install
import axes as a
import scale_run as sr
from assess import max_range
from policy_run import fixed
from normal_support import stable_array
from dev_contrasts import draws

DATA=None
NAME='scales-dev-bands'


def chunk(bounds):
    i,j=bounds
    start=time.process_time()
    q,x=DATA
    result=draws(q,x[:,i:j])
    return result,time.process_time()-start


def summarize(est):
    levels=[]
    bands=[]
    results=[]
    group={k:[i for i,label in enumerate(a.PATHS) if a.SWITCHES[label]['axis']==k]
           for k in a.PRIMARY}
    for metric,mat in est.items():
        # All static columns, and the two references of each switch, remain paired.
        active=mat[:,len(a.ext.COMBINED):]
        left=active-mat[:,a.LO]
        right=active-mat[:,a.HI]
        error=np.maximum(np.abs(left[1:]-left[0]),np.abs(right[1:]-right[0]))
        radius=np.quantile(error.max(1),.95)
        for j,k in enumerate(a.PATHS):
            lo,hi=left[0,j],right[0,j]
            results.append(dict(metric=metric,arm=k,score=active[0,j],vs_low=lo,vs_high=hi,
                vs_better=min(lo,hi),joint_min=min(lo,hi)-radius,joint_max=min(lo,hi)+radius,
                family=len(a.PATHS)*2,radius=radius))
        for axis,opts in a.AXES.items():
            values=tuple(opts)
            sel=[a.ARMS.index(arm) for arm in opts.values()]
            x=mat[:,sel]
            width=max_range(x)
            best=x[0].max()
            regret=best-x[0]
            row=dict(metric=metric,axis=axis,component=a.PART[axis],n=len(sel),best_level=values[int(x[0].argmax())],
                    peak=best,spread=np.ptp(x[0]),radius=width,within_005=int((regret<=.005+1.e-14).sum()),
                    within_01=int((regret<=.01+1.e-14).sum()),low_005=int(regret[0]<=.005+1.e-14),
                    high_005=int(regret[-1]<=.005+1.e-14))
            levels.extend(dict(metric=metric,axis=axis,component=a.PART[axis],index=i,value=k,arm=opts[k],
                       score=x[0,i],regret=regret[i],joint_min=regret[i]-width,joint_max=regret[i]+width,
                       draw_best_all_ties=np.mean(x[1:,i]==x[1:].max(1)))
                       for i,k in enumerate(values))
            if axis in group:
                for g in a.GATES:
                    ids=[i for i in group[axis] if a.SWITCHES[a.PATHS[i]]['gate']==g]
                    j=max(ids,key=lambda i:active[0,i])
                    key=a.PATHS[j]
                    v=a.SWITCHES[key]
                    row.update({g+'_arm':key,g+'_low':v['low_value'],g+'_high':v['high_value'],
                           g+'_best':active[0,j],g+'_delta':active[0,j]-best,
                           g+'_better_than_both':int(((left[0,ids]>0)&(right[0,ids]>0)).sum())})
            bands.append(row)
    return dict(dev_levels=levels,dev_ranges=bands,dev_switches=results)


def run(workers,verify):
    global DATA
    start=time.time()
    install()
    stamp=sr.check()
    tag=sr.tag('dev','KSDD2')
    DATA=sr.data('dev','KSDD2',stamp)
    config=dict(protocol=stamp,parent=hashfile(run_dir(tag)/'accepted.json'),code=hashfile(__file__),
                bootstrap=hashfile(a.DIR.parent/'dev_contrasts.py'))
    folder=run_dir(NAME) if verify else allocate(NAME,[run_dir(tag).name],design=config)
    require(load(folder/'config.json')['scope']['design']==config,'changed run')
    pieces=[(i,min(i+128,len(a.ARMS))) for i in range(0,len(a.ARMS),128)]
    with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('fork')) as pool:
        parts=list(pool.map(chunk,pieces,chunksize=1))
    estimates={k:np.hstack([x[k] for x,_ in parts]) for k in ('auroc','ap')}
    dev=csv_rows(a.OUT/'development.csv')
    require(tuple(r['arm'] for r in dev)==a.ARMS,'column drift')
    for k,x in estimates.items():
        np.testing.assert_allclose(x[0],[float(v[k]) for v in dev],atol=2.e-14,rtol=0.)
    hashes={k:stable_array(folder/(k+'.npy'),v,verify) for k,v in estimates.items()}
    tables={k:checked_csv(a.OUT/(k+'.csv'),v,verify) for k,v in summarize(estimates).items()}
    fixed(folder/'accepted.json',dict(design=config,files=hashes,tables=tables),verify)
    print('verified',folder.name,tables,'wall',time.time()-start,'cpu',sum(z for _,z in parts),
            'parent',time.process_time(),flush=True)


if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('--workers',type=int,default=8)
    arg.add_argument('--verify',action='store_true')
    opts=arg.parse_args()
    run(opts.workers,opts.verify)
