"""Compare only sealed development and excluded-normal responses before formal scoring."""
import argparse
from collections import defaultdict
import time

import numpy as np

from common6 import ALL, DS, HERE, cohort, csv_rows, hashfile, keyset, load, require, run_dir
from analysis6 import checked_csv
from challenger_plan import ARMS, DIR, NORMAL, OMNI, SCORED, check, install, tag
from confirm import scores, index
from challenger_session import reference_key
from contract6 import read_row
from development import collection
from novel_routes import DP

OUT=DIR/'results'


def tables(phase,ds,stamp):
    q,x=scores(phase,ds,stamp)
    if phase=='dev':
        result=list(collection(q,x,SCORED))
        original={r['arm']:r for r in csv_rows(HERE/'results/development.csv')}
        require(set(original)==set(ALL),'old development incomplete')
        for v in result[:len(ALL)]:
            for k in ('auroc','ap'):
                require(abs(v[k]-float(original[v['arm']][k]))<1.e-12,'different ranks')
        yield 'development',result
    elif phase=='normal':
        ids=load(run_dir(NORMAL)/'accepted.json')
        stat=[]
        pos=0
        for d in DS:
            for cat,refs in sorted(cohort(d,'cal')[0].items()):
                n=len(refs)
                rows=x[pos:pos+n]
                require(keyset(q[pos:pos+n])==keyset(refs),'normal order mismatch')
                path=run_dir(NORMAL)/'slices'/f'{d}-{cat}.npy'
                require(ids['products'][f'{d}/{cat}']['sha256']==hashfile(path),'normal P1 reference')
                old=np.load(path,allow_pickle=False)
                ap=old[:,ids['arms'].index('AP192')]
                for j,a in enumerate(ARMS):
                    y=rows[:,j]
                    delta=y-ap
                    stat.append(dict(dataset=d,category=cat,arm=a,n=n,mean=y.mean(),sd=y.std(),
                         mean_plus_half_sd=y.mean()+.5*y.std(),median=np.median(y),q95=np.quantile(y,.95),
                         delta_mean=delta.mean(),delta_sd=delta.std(),above=int((delta>0).sum()),
                         equal=int((delta==0).sum()),below=int((delta<0).sum())))
                pos+=n
        require(pos==len(q)==876,'normal count')
        yield 'profiles',stat
    else:
        raise ValueError(phase)
    registry=index(phase,ds,stamp)
    by=defaultdict(list)
    for ref in registry.values():
        record=read_row(ref)
        by[record['source'],record['category']].append(record)
    diagnostics=[]
    for (d,cat),rows in sorted(by.items()):
        branch=[r['diagnostics'] for r in rows]
        vals=[p['patch'] for p in branch]
        avg=lambda k:float(np.mean([r['timings'][k] for r in rows]))
        diagnostics.append(dict(dataset=d,category=cat,images=len(rows),
            closest_differs=sum(p['nearest_image_index']!=0 for p in vals),
            soft_floor=sum(p['soft_tau_floored'] for p in vals),
            median_tau=np.median([p['soft_tau_squared_l2'] for p in vals]),
            boundary_repairs=sum(p['top5_boundary_repairs'] for p in vals),
            **{a+'_fallback':sum(p['dpp'][a]['fallback_steps'] for p in branch) for a in DP},
            mean_facility=np.mean([p['facility']['objective'] for p in branch]),
            max_mass_error=max(p['cell']['CA_rank']['max_step_candidate_mass_error'] for p in branch),
            input_s=avg('input'),routing_s=avg('routing'),lm_s=avg('lm')))
    yield phase+'_checks',diagnostics


def run(phase,verify):
    install()
    stamp=check()
    start,cpu=time.time(),time.process_time()
    ds='KSDD2' if phase=='dev' else OMNI
    for k,table in tables(phase,ds,stamp):
        print(k,checked_csv(OUT/(k+'.csv'),table,verify),flush=True)
        if k=='development':
            print('AP',[(r['arm'],round(r['ap']*100,3)) for r in sorted(
                table[len(ALL):],key=lambda r:-r['ap'])],flush=True)
    require(check()==stamp,'drift')
    print('wall',time.time()-start,'cpu',time.process_time()-cpu,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('phase',choices=('dev','normal'))
    ap.add_argument('--verify',action='store_true')
    opts=ap.parse_args()
    run(opts.phase,opts.verify)
