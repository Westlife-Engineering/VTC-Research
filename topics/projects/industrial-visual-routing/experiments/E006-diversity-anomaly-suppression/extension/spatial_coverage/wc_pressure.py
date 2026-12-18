"""P19. Recheck static gains against each E006 control on identical draws."""
from argparse import ArgumentParser
import os
from pathlib import Path
import numpy as np
import wc_assess as a
from analysis6 import checked_csv
from common6 import load, csv_rows, run_dir, hashfile, require
from verification.archived import install

BASE = Path(__file__).resolve().parent
DEST = BASE/'results'/'pressure'
CONTROL = BASE.parent/'pressure'/'results'/'grid'/'controls.csv'
COLUMNS = tuple(r['arm']for r in csv_rows(CONTROL) if r['dataset']=='VisA')
CORE = tuple(v for v in COLUMNS if v not in ('DINO192','PC_MAP_1','PC_MAP_5'))
SETS = dict(dual=('ST','AN'), AP192=('AP192',), all12=COLUMNS[:12], host21=CORE, all24=COLUMNS)


def compare(u,b,ksdd):
    if ksdd:
        return u['ap'] > u['ap'][:,b].max(1,keepdims=True)
    return ((u['micro_tp']>u['micro_tp'][:,b].max(1,keepdims=True)) &
            (u['fp']<=u['fp'][:,b].min(1,keepdims=True)) &
            (u['auroc']>=u['auroc'][:,b].max(1,keepdims=True)-1.e-14))


def compute(ds, stamp):
    u,_,_ = a.rs.read_draws(a.NAME+ds,ds,a.ARMS,stamp,a.parents(ds))
    w = [r for r in csv_rows(CONTROL) if r['dataset']==ds]
    require(tuple(r['arm']for r in w)==COLUMNS and len(set(COLUMNS))==24 and len(CORE)==21, 'control set')
    for row in w:
        j = a.ARMS.index(row['arm'])
        require(all(abs(u[k][0,j]-float(row[k]))<1.e-14 for k in ('micro_tp','fp','tp','auroc','ap')),
                'P22 metric identity')
    def gate(cols):
        return compare(u,[a.ARMS.index(v)for v in cols],ds=='KSDD2')
    prior = {key:gate([key]) for key in tuple(dict.fromkeys(('ST','AN',*COLUMNS)))}
    groups = {key:gate(members)for key,members in SETS.items()}
    for key,members in SETS.items():
        require(np.array_equal(groups[key],np.logical_and.reduce([prior[k] for k in members])),
                'simultaneous comparison')
    for arm in a.NEW:
        j = a.ARMS.index(arm)
        counts = {k:int(v[1:,j].sum()) for k,v in prior.items()}
        weakest = min(COLUMNS,key=lambda k:counts[k])
        yield dict(dataset=ds, arm=arm, **{k:float(v[0,j]) for k,v in u.items()},
                   **{k+'_pass':int(v[0,j])for k,v in groups.items()},
                   **{k+'_wins':int(v[1:,j].sum())for k,v in groups.items()},
                   weakest=weakest, weakest_wins=counts[weakest],
                   **{'win_'+k:v for k,v in counts.items()},
                   **{'pass_'+k:int(v[0,j])for k,v in prior.items()})


def run(verify):
    install()
    stamp = a.check()
    rows = [r for d in a.DS for r in compute(d,stamp)]
    require(len(rows)==3*60 and stamp==a.check(),'full matrix')
    merged=[]
    for arm in a.NEW:
        group=[r for r in rows if r['arm']==arm]
        require([r['dataset']for r in group]==list(a.DS),'aligned datasets')
        merged.append(dict(arm=arm,**{k+'_pass':min(v[k+'_pass'] for v in group)for k in SETS},
                      **{k+'_min':min(v[k+'_wins'] for v in group)for k in SETS},
                      weakest_single=min(v['weakest_wins'] for v in group)))
    tables={'comparisons':rows,'joint':merged}
    records={k:checked_csv(DEST/(k+'.csv'),v,verify)for k,v in tables.items()}
    receipt=dict(analysis=stamp,code=hashfile(__file__),controls=hashfile(CONTROL),
                 assessments={d:hashfile(run_dir(a.NAME+d)/'accepted.json')for d in a.DS},tables=records)
    a.rs.fixed(a.plan.ROOT/'pressure.json', receipt, verify)
    print('accepted',verify,records,flush=True)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    require(os.environ['CUDA_VISIBLE_DEVICES']=='','CPU only')
    run(parser.parse_args().verify)
