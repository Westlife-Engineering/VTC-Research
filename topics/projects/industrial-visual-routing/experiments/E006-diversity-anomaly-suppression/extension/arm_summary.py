"""Tabulate the same robustness checks for each family of deterministic replays."""
from collections import defaultdict
import sys
from pathlib import Path

import numpy as np

from analysis6 import keyed
from common6 import ALL, require, sha

sys.path.insert(0,str(Path(__file__).resolve().parent/'adaptive'))
from public_tables import screen, stable
from policy_statistics import BASELINES, METRICS


def summarize(ds,read,design,decisions,labels,*,anchor='AP192'):
    require(anchor=='AP192','primary reference')
    family=tuple(design)
    quality=keyed(read('quality'),'arm')
    paired=keyed(read('intervals'),'arm','metric')
    sensitivity=keyed([row for row in read('threshold_sensitivity') if row['phase']=='test'
                       and row['category']=='ALL'],'arm','subset')
    sensitivity[anchor,'auroc']=quality[anchor]['auroc']
    transitions=keyed(read('transfers'),'arm')
    leave=defaultdict(dict)
    if ds!='KSDD2':
        for row in read('leave_one_product'):
            leave[row['omitted']][row['arm']]=row
    unique={}
    require(decisions.ndim==2 and decisions.shape[1]==len(family) and
            set(quality)==set(labels) and set(family)<=set(labels),'study inventory')
    rows=[]
    bucket=defaultdict(list)
    for a,x in quality.items():
        group=labels[a]
        y={k:x[k] for k in ('dataset','arm','normal','positive','micro','high_texture_fp',
                           'micro_tp','fp','tp','auroc','ap','micro_tp_at_05','tp_at_05',
                           'micro_recall','fpr','micro_at_05','AP192_gain','AP192_strict',
                           'AP192_passes','ST_passes','AN_passes','AnomalyDINO672_strict')}
        if a in transitions:
            t=transitions[a]
            for b in BASELINES:
                for k,v in (('micro','micro_tp'),('normal','fp'),('all_tp','tp')):
                    require(int(t[f'{b}_{k}_plus'])-int(t[f'{b}_{k}_minus'])==
                            int(x[v])-int(quality[b][v]),'transition balance')
            y.update({k:v for k,v in t.items() if k.startswith('AP192_')})
        y.update(role=group,**stable(x,a,sensitivity))
        y['omitted_trials']=len(leave)
        if leave:
            delta=[int(float(v[a]['micro_tp'])-float(v[anchor]['micro_tp'])) for v in leave.values()]
            y.update(omitted_strict=sum(screen(v[a],v[anchor]) for v in leave.values()),
                     omitted_micro_gain_min=min(delta),omitted_micro_gain_max=max(delta))
        if a in design:
            h=sha(decisions[:,family.index(a)].astype('<i4').tobytes())
            y['first_equal_assignment']=unique.setdefault(h,a)
            y.update({k+'_joint_low':paired[a,k]['joint_low'] for k in METRICS})
            require(int(x['AP192_strict'])==screen(x,quality[anchor]) and
                    int(x['AP192_passes'])==screen(x,quality[anchor],True),'screen')
            bucket[group].append(y)
            bucket['all'].append(y)
        rows.append(y)
    summary=[]
    for group,items in bucket.items():
        def vals(k):
            return np.asarray([float(v[k]) for v in items])
        row=dict(dataset=ds,group=group,n=len(items),
                 assignments=len({v['first_equal_assignment'] for v in items}),
                 strict=int(vals('AP192_strict').sum()),passes=int(vals('AP192_passes').sum()),
                 both=int((vals('ST_passes')*vals('AN_passes')).sum()),
                 stable=int((vals('same_epsilon_strict')==3).sum()),
                 higher_interpolated=int((vals('micro_at_05')>float(quality[anchor]['micro_at_05'])).sum()))
        if leave:
            row['omitted_all']=int((vals('omitted_strict')==len(leave)).sum())
        for k in METRICS:
            values=vals(k)
            row.update({k+'_min':min(values),k+'_max':max(values),k+'_median':np.median(values),
                        k+'_joint_above':int((vals(k+'_joint_low')>0).sum())})
        summary.append(row)
    return rows,summary


def decompose(ds,query,arms,scores,decisions,active,*,variants=None,anchor='AP192'):
    """All-pair AUROC difference within/across the endpoints chosen on each query.

    Original scores remain on their original floating grid. Both the actual and
    diagnostic readings use identical masks to define each side of the partition.
    """
    group=np.array([s['category'] for s in query])
    y=np.array([bool(s['gold']) for s in query])
    i0=arms.index(anchor)
    def credit(a,b):
        return (a>b).astype(np.float64)+.5*(a==b)
    if variants is None:
        variants={'actual':active}
    require(all(len(v)==len(active) for v in variants.values()),'variant order')
    selected={k:np.array([arms.index(a) for a in v]) for k,v in variants.items()}
    totals=defaultdict(lambda: np.zeros(len(active)))
    labels=np.unique(group)
    for c in labels:
        m=group==c
        lhs,rhs=np.flatnonzero(y&m),np.flatnonzero(~y&m)
        require(len(lhs)*len(rhs)>0,'empty class')
        for i in range(0,len(lhs),16):
            u=lhs[i:i+16]
            pu=np.repeat(u,len(rhs))
            nv=np.tile(rhs,len(u))
            same=decisions[pu]==decisions[nv]
            weights=1./(len(lhs)*len(rhs)*len(labels))
            original=credit(scores[pu,i0],scores[nv,i0])[:,None]
            totals['within_mass']+=same.sum(0)*weights
            for k,cols in selected.items():
                d=credit(scores[pu[:,None],cols],scores[nv[:,None],cols])-original
                intra=(d*same).sum(0)
                totals[k+'_within']+=intra*weights
                totals[k+'_across']+=(d.sum(0)-intra)*weights
    return [dict(dataset=ds,arm=a,**{k:v[j] for k,v in totals.items()}) for j,a in enumerate(active)]
