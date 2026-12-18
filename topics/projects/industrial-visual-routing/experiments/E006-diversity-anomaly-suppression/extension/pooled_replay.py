"""Post-hoc multiplicity audit. Count exact seven-partition aliases only once.

Recompute all intervals with the same paired group draws and recalibration.
For simultaneous directional screens, apply a one-sided maximum centered
deviation across rules within each metric and Bonferroni over the three metrics.
"""
import argparse
import os
import time

import numpy as np
from common6 import ALL, DS, csv_rows, digest, hashfile, load, put, require, run_dir
from analysis6 import checked_csv, keyed
from repeat_check import HERE, STUDIES, install
from paired_subset import values
from statistics6 import calibrate, read_calibration
from stats_bootstrap6 import REPS, SEED

COMPARE=('micro_tp','fp','auroc')
FIELDS=(*COMPARE,'ap','tp','micro_at_05')
CHECK=('AP192','AnomalyDINO672')
UNIQUE=tuple(v for v in csv_rows(HERE/'results/equivalence.csv') if v['scope']=='all' and v['distinct']=='1')
KEYS=CHECK+tuple(v['stage']+'_'+v['arm'] for v in UNIQUE)
require(len(KEYS)==2044 and len(set(KEYS))==len(KEYS),'replay study')
ROLES=np.asarray(['reference','reference']+[v['kind'] for v in UNIQUE])


def prepared(ds,phase):
    arrays=[]
    q=None
    for study,lib,_,_,arms in STUDIES:
        items,matrix,*_=lib.data(phase,ds)
        if q is None:
            q=items
            arrays.append(matrix[:,[arms.index(a) for a in CHECK]])
        group=[v for v in UNIQUE if v['stage']==study]
        arrays.append(matrix[:,[arms.index(v['arm']) for v in group]])
        require(q==items,'sample correspondence')
    return q,np.column_stack(arrays)


def audit(ds,verify):
    install()
    start=time.time()
    cpu=time.process_time()
    cq,cs=prepared(ds,'cal')
    tq,ts=prepared(ds,'test')
    cal=calibrate(ds,cq,cs,arm_ids=KEYS)
    for study,lib,*_ in STUDIES:
        orig=read_calibration(run_dir(lib.tag('cal',ds))/'cuts.json')
        group=[v for v in UNIQUE if v['stage']==study]
        for c,entry in orig.cuts.items():
            require(all(cal.cuts[c][k]==entry[k] for k in CHECK),'anchor cut')
            require(all(cal.cuts[c][study+'_'+v['arm']]==entry[v['arm']] for v in group),'pooled threshold')
    print(ds,'cuts matched',time.time(),flush=True)
    table=values(ds,KEYS,cq,cs,tq,ts,cal)
    output=[]
    summary=[]
    for role,anchor in [('selector','AP192'),('selector','AnomalyDINO672'),('visual','AnomalyDINO672')]:
        sel=np.flatnonzero(ROLES==role)
        ref=KEYS.index(anchor)
        rows=[dict(dataset=ds,role=role,reference=anchor,rule=KEYS[i]) for i in sel]
        stats=dict(dataset=ds,role=role,reference=anchor,rules=len(rows))
        for k in FIELDS:
            delta=table[k][:,sel]-table[k][:,[ref]]
            require(np.isfinite(delta).all(),'incomplete pooled statistic')
            point=delta[0]
            err=delta[1:]-point
            radius=float(np.quantile(np.abs(err).max(1),.95))
            stats[k+'_radius']=radius
            stats[k+'_positive']=int((point-radius>0).sum())
            if k in COMPARE:
                oriented=err*(-1 if k=='fp' else 1)
                limit=float(np.quantile(oriented.max(1),1.-.05/len(COMPARE)))
                stats[k+'_bound']=limit
            for j,x in enumerate(point):
                row=rows[j]
                row[k+'_difference']=x
                row[k+'_joint_low']=x-radius
                row[k+'_joint_high']=x+radius
                if k in COMPARE:
                    row[k+'_simultaneous']=x+limit if k=='fp' else x-limit
        for field in ('difference','simultaneous'):
            def condition(row):
                return (row['micro_tp_'+field]>0 and row['fp_'+field]<=0 and row['auroc_'+field]>=0)
            stats['passes_'+field]=sum(int(condition(row)) for row in rows)
        output.extend(rows)
        summary.append(stats)
        print(ds,role,anchor,len(rows),stats['passes_difference'],stats['passes_simultaneous'],flush=True)
    dest=HERE/'results'
    files={k:checked_csv(dest/(f'pooled_{k}_{ds}.csv'),v,verify) for k,v in
           (('intervals',output),('families',summary))}
    print('verified pooled',digest(files),'wall',time.time()-start,'cpu',time.process_time()-cpu)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('dataset',choices=DS)
    ap.add_argument('--verify',action='store_true')
    args=ap.parse_args()
    require(os.environ['CUDA_VISIBLE_DEVICES']=='','CPU only')
    audit(args.dataset,args.verify)
