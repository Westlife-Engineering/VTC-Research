"""Compact public results and discriminating checks without touching the frozen replay."""
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import product
import os
import sys

import numpy as np

from analysis6 import checked_csv, keyed
from common6 import ALL, DS, HERE, csv_rows, hashfile, load, require, run_dir, sha
from cache_maps import open_column
from normal_support import AR, reference
from policy_run import OUT, check, data, install, tag
from policy_statistics import BASELINES, METRICS
from response_audit import responses
import policy as rules

# This set is for reporting only. It includes all named comparisons, the two
# product constants and ALL prespecified gate sweeps, irrespective of the scores.
FAMILY=tuple(rules.ROUTES)
FOCUS=tuple('SW_'+a+'_to_'+b for a,b in rules.PAIRS)
DETAIL=(*BASELINES,*FOCUS,*(a for a in FAMILY if '__' in a or
          rules.ROUTES[a][0]==rules.ROUTES[a][1]),*rules.DIAGNOSTICS)
require(len(set(DETAIL))==len(DETAIL),'duplicate detail column')


@lru_cache(None)
def receipt(ds):
    rec=load(AR/'statistics'/ds/'accepted.json')
    require(rec['stamp']==check() and rec['seed']==42 and rec['repetitions']==2000 and
            rec['parents']=={tag(p,ds):hashfile(run_dir(tag(p,ds))/'accepted.json') for p in ('cal','test')},
            'wrong statistical receipt')
    return rec


def read_table(ds,k):
    path=AR/'statistics'/ds/(k+'.csv')
    spec=receipt(ds)['files'][k]
    require(path.stat().st_size==spec['bytes'] and hashfile(path)==spec['sha256'],'CSV digest '+str(path))
    rows=list(csv_rows(path))
    require(len(rows)==spec['rows'] and all(r['dataset']==ds for r in rows),'table size')
    return rows


def corrected(row):
    if row['scope']!='one_selector':
        return ''
    a,b=row['lower'],row['higher']
    if not all(k in rules.COMPONENTS for k in (a,b)):
        return 'constant_by_product' if a==b else 'product_specific'
    def terms(x):
        d,v,w,t,c=rules.COMPONENTS[x]
        if x=='AN16':
            v='raw16'
        if x=='A2_block_16':
            v='rank16'
        return d,v,w,t,c
    return '+'.join(k for k,x,y in zip(('D','A','lambda','beta','C'),terms(a),terms(b),strict=True)
                    if x!=y) or 'constant'


def ties(ds,phase,maps):
    # Exact raw-only control at D=0 contrasted with the scale assigned to A2.
    a0=maps[:,0]
    raw=maps[:,2]
    ranked=np.empty_like(raw)
    np.put_along_axis(ranked,np.argsort(raw,kind='stable'),np.sort(a0,kind='stable'),axis=1)
    flat=np.ptp(raw,axis=1)==0
    ranked[flat]=a0[flat]
    u,v=[np.argsort(-x,kind='stable')[:,:192] for x in (raw,ranked)]
    altered=np.any(u!=v,axis=1)
    swaps=np.any(np.sort(u,axis=1)!=np.sort(v,axis=1),axis=1)
    return dict(dataset=ds,phase=phase,n=len(maps),constant_raw=int(flat.sum()),order_changes=int(altered.sum()),
                set_changes=int(swaps.sum()),ties_raw=int((np.diff(np.sort(raw),axis=1)==0).any(axis=1).sum()),
                ties_scale=int((np.diff(np.sort(a0),axis=1)==0).any(axis=1).sum()))


def gate_tables(ds,phase,q,chosen,result):
    maps=open_column(ds,phase,'input')
    result['mid_scale'].append(ties(ds,phase,maps))
    group=np.array([s['category'] for s in q])
    y=np.array([s['gold'] for s in q],bool)
    micro=np.array([bool(s.get('micro')) for s in q])
    source=load(run_dir(tag(phase,ds))/'routing.json')
    names=keyed(source['names'],'category')
    totals=keyed(source['gates'],'category','signal','q_milli')
    for cat in sorted(names):
        i=np.where(group==cat)[0]
        means=responses(ds,cat).mean(axis=0)
        ranks={a:float(means[rules.ARMS.index(a)]) for a in rules.FORMULA}
        lo,hi=min(ranks,key=ranks.get),max(ranks,key=ranks.get)
        require((lo,hi)==(names[cat]['low'],names[cat]['high']),'wrong set of 20')
        if phase=='test':
            result['endpoints'].append(dict(dataset=ds,category=cat,low=lo,high=hi,
                    mean_low=ranks[lo],mean_high=ranks[hi],spread=ranks[hi]-ranks[lo],
                    low_all_22=rules.ARMS[means.argmin()],high_all_22=rules.ARMS[means.argmax()]))
        b=reference(ds,cat)
        actual,_,gates,_=rules.dispatch(maps[i,:4],b,means,[q[j]['sha256'] for j in i])
        require(np.array_equal(chosen[i],actual),'gate reconstruction')
        for (signal,quant),mark in gates.items():
            require(len(i)==totals[cat,signal,quant]['n'] and
                    sum(mark)==totals[cat,signal,quant]['higher_branch'],'gate totals')
            row=dict(dataset=ds,phase=phase,category=cat,signal=signal,q_milli=quant,n=len(i),
                     higher_branch=int(sum(mark)))
            for k,label in (('normal',~y),('positive',y),('micro',micro)):
                row[k]=int(label[i].sum())
                row['higher_'+k]=int(sum(mark&label[i]))
            result['triggers'].append(row)


def screen(r,base,relaxed=False):
    return int(float(r['micro_tp'])>float(base['micro_tp']) and
        float(r['fp'])<=float(base['fp'])+9*relaxed and
        float(r['auroc'])>=float(base['auroc'])-.005*relaxed)


def stable(r,a,sens):
    levels=('alarms_lower','alarms_exact','alarms_upper')
    def check(i,j):
        return int(int(sens[a,'micro'][i])>int(sens['AP192','micro'][j])
               and int(sens[a,'normal'][i])<=int(sens['AP192','normal'][j]) and
               float(r['auroc'])>=float(sens['AP192','auroc']))
    return dict(same_epsilon_strict=sum(check(k,k) for k in levels),
                all_epsilon_strict=sum(check(i,j) for i,j in product(levels,repeat=2)),
                **{k+'_'+v:sens[a,k]['alarms_'+v] for k in ('micro','normal') for v in ('lower','upper')})


def dataset(ds,result):
    quality=keyed(read_table(ds,'quality'),'arm')
    require(tuple(quality)==rules.ALL_IDS,'quality order')
    intervals=read_table(ds,'intervals')
    paired=keyed(intervals,'arm','metric')
    result['intervals'].extend(intervals)
    result['priority_pairs'].extend(read_table(ds,'paired_intervals'))
    result['coverage'].extend(read_table(ds,'coverage'))
    transfers=keyed(read_table(ds,'transfers'),'arm')
    result['transfers'].extend(transfers.values())
    for name in ('by_product','thresholds','interpolation'):
        result[name].extend(r for r in read_table(ds,name) if r['arm'] in DETAIL)
    sensitivity=keyed([r for r in read_table(ds,'threshold_sensitivity')
                      if r['phase']=='test' and r['category']=='ALL'],'arm','subset')
    sensitivity['AP192','auroc']=quality['AP192']['auroc']
    leave=defaultdict(dict)
    if 'leave_one_product' in receipt(ds)['files']:
        for r in read_table(ds,'leave_one_product'):
            leave[r['omitted']][r['arm']]=r
    paths=[]
    for phase in ('cal','test'):
        query,scores,chosen=data(phase,ds)
        gate_tables(ds,phase,query,chosen,result)
        paths.append(chosen)
    decisions=np.vstack(paths)
    unique={}
    inventory=keyed(result['inventory'],'arm')
    for arm,r in quality.items():
        record=dict(r)
        if arm in FAMILY:
            role=inventory[arm]
            h=sha(decisions[:,FAMILY.index(arm)].astype('<i2').tobytes())
            record.update(role=role['role'],changes=role['effective_changes'],focus=role['focus'],
                          first_equal_assignment=unique.setdefault(h,arm))
        else:
            record.update(role=inventory[arm]['role'] if arm in inventory else 'archive')
        if arm in transfers:
            t=transfers[arm]
            for ref in BASELINES:
                for k,v in (('micro','micro_tp'),('normal','fp'),('all_tp','tp')):
                    require(int(t[f'{ref}_{k}_plus'])-int(t[f'{ref}_{k}_minus'])==
                        int(r[v])-int(quality[ref][v]),'transition balance')
            record.update({k:v for k,v in t.items() if k.startswith('AP192_')})
        record.update(stable(r,arm,sensitivity))
        record['omitted_trials']=len(leave)
        if leave:
            delta=[float(v[arm]['micro_tp'])-float(v['AP192']['micro_tp']) for v in leave.values()]
            record.update(omitted_strict=sum(screen(v[arm],v['AP192']) for v in leave.values()),
                          omitted_micro_gain_min=min(delta),omitted_micro_gain_max=max(delta))
        if arm in FAMILY:
            record.update({k+'_joint_low':paired[arm,k]['joint_low'] for k in METRICS})
            require(int(record['AP192_strict'])==screen(r,quality['AP192']) and
                    int(record['AP192_passes'])==screen(r,quality['AP192'],True),'screen')
        result['comparison'].append(record)
    mine=[r for r in result['comparison'] if r['dataset']==ds and r['arm'] in FAMILY]
    groups=defaultdict(list)
    for r in mine:
        groups['all'].append(r)
        groups['role_'+r['role']].append(r)
        if r['role']=='grid':
            groups['grid_'+r['changes']].append(r)
    for label,rows in groups.items():
        def stats(k):
            return [float(r[k]) for r in rows]
        summary=dict(dataset=ds,label=label,policies=len(rows),
            unique_assignments=len(set(r['first_equal_assignment'] for r in rows)),
            vs_AP192_strict=sum(map(int,stats('AP192_strict'))),vs_AP192_passes=sum(map(int,stats('AP192_passes'))),
            vs_ST_AN=sum(int(r['ST_passes'])*int(r['AN_passes']) for r in rows),
            same_epsilon_all=sum(int(x)==3 for x in stats('same_epsilon_strict')),
            interpolated_higher=sum(x>float(quality['AP192']['micro_at_05']) for x in stats('micro_at_05')))
        for k in METRICS:
            v=stats(k)
            summary.update({k+'_min':min(v),k+'_max':max(v),k+'_median':np.median(v),
                            k+'_positive_band':sum(float(r[k+'_joint_low'])>0 for r in rows)})
        result['families'].append(summary)
    print(ds,len(mine),len(unique),flush=True)


def run(verify):
    require(os.environ['CUDA_VISIBLE_DEVICES']=='','CPU only')
    install()
    stamp=check()
    results=defaultdict(list)
    results['inventory']=[dict(row,effective_changes=corrected(row)) for row in rules.inventory()]
    for ds in DS:
        dataset(ds,results)
    require(check()==stamp,'policy changed')
    for name,items in results.items():
        print(name,checked_csv(OUT/(name+'.csv'),items,verify),flush=True)


if __name__=='__main__':
    require(sys.argv[1:] in ([],['--verify']),'usage [--verify]')
    run(bool(sys.argv[1:]))
