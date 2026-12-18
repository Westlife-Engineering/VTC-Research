"""Reusable table checks for the remaining single-response studies."""
from collections import defaultdict
from itertools import product
from types import SimpleNamespace
import hashlib
import numpy as np

from analysis6 import checked_csv, keyed
from common6 import ALL, DS, csv_rows, hashfile, require, run_dir
from decision_tables import columns, shortlist, DIR
from policy_run import SPLITS
import route_statistics as rs

PAST=('local_reference','response_model','elastic','matched','moments')


def identity(study,stamp,stage,folders=PAST):
    p=study.design
    seen={r['signature']:(r['first_stage'],r['first_arm']) for r in csv_rows(DIR/'results/equivalence.csv')
          if r['scope']=='all' and r['kind']=='selector'}
    known={}
    for folder in folders:
        for row in csv_rows(DIR/folder/'results/assignments.csv'):
            key=row['signature']
            require(seen.setdefault(key,(row['first_stage'],row['first_arm']))==(row['first_stage'],row['first_arm'])
                    and known.setdefault(key,row['scores'])==row['scores'],'old paths')
    initial=len(seen)
    require(initial>=12898,'missing history')
    codes=[]
    answers=[]
    for phase,ds in SPLITS:
        q,x,meta=study.data(phase,ds,stamp)
        picks=meta['choices']
        raw=x[:,len(ALL):len(ALL)+len(p.PATHS)]
        require(np.array_equal(raw,np.take_along_axis(x[:,:len(ALL)],picks,axis=1)),'answers')
        codes.append(columns(picks,'<i2'))
        answers.append(columns(raw,'<f8'))
    items=[]
    for a,c,y in zip(p.PATHS,zip(*codes),zip(*answers),strict=True):
        key,val=[hashlib.sha256(b''.join(parts)).hexdigest() for parts in (c,y)]
        old,arm=seen.setdefault(key,(stage,a))
        require(known.setdefault(key,val)==val,'same-choice mismatch')
        items.append(dict(stage=stage,arm=a,first_stage=old,first_arm=arm,new=int(old==stage and a==arm),
                          signature=key,scores=val))
    print('assignments',len(items),initial,len(seen)-initial,len(seen),flush=True)
    return items


def standard(report,stamp,rows,focus,extras):
    p=report.p
    cache={}
    tabs=defaultdict(list)
    tabs['assignments']=rows
    ids=keyed(rows,'arm')
    selected=set(focus)|{p.P3}
    for ds in DS:
        q=keyed(rs.read(report.NAME+ds,'quality',stamp),'arm')
        require(tuple(q)==p.ARMS,'quality order')
        cache[ds]=q
        selected.update(shortlist(ds,q,SimpleNamespace(PATHS=p.PATHS[1:]),tabs['selection']))
    for a in p.PATHS:
        scores=[cache[d][a] for d in DS]
        tabs['cross'].append(dict(arm=a,new=ids[a]['new'],
               **{d:int(v['AP192_strict']) for d,v in zip(DS,scores,strict=True)},
               all_strict=int(all(int(r['AP192_strict']) for r in scores)),
               both=int(all(int(r['AP192_strict']) for r in scores[:2])),
               both_independent=int(all(int(r['cross_epsilon'])==9 for r in scores[:2]))))
    use=set(rs.STANDARD)|{prefix+a for a in selected for prefix in ('','ONLY_','REM_')}
    declared={**report.families(),**report.contrasts()}
    for ds in DS:
        name=report.NAME+ds
        where=run_dir(name)
        tabs['receipts'].append(dict(dataset=ds,run=where.name,protocol=stamp,
              tables=hashfile(where/'report/accepted.json'),estimates=hashfile(where/'accepted.json')))
        for a,row in cache[ds].items():
            if a in p.DESIGN or a in ALL:
                tabs['comparison'].append(dict(role='archive' if a in ALL else 'witness' if a==p.P3 else 'route',
                   **{k.replace(p.P3+'_','P3_'):v for k,v in row.items()}))
            else:
                tabs['offsets'].append({k:row[k] for k in ('dataset','arm','micro_tp','tp','fp','auroc','ap',
                                'micro_at_05','AP192_strict','same_epsilon','cross_epsilon')})
        for k in ('by_product','thresholds'):
            tabs[k].extend(v for v in rs.read(name,k,stamp) if v['arm'] in use)
        packs=defaultdict(list)
        for k in ('partition','coverage',*extras,*report.contrasts()):
            data=rs.read(name,k,stamp)
            tabs[k].extend(data)
            if k in report.contrasts():
                for r in data:
                    packs[r['group'],r['metric']].append(r)
        for r in rs.read(name,'intervals',stamp):
            if r['arm'] in use:
                tabs['intervals'].append(r)
            packs[r['group'],r['metric']].append(r)
        require(set(packs)==set(product(declared,rs.METRICS)),'interval coverage')
        for (label,metric),v in packs.items():
            require(len(v)==len(declared[label])==int(v[0]['family']) and len({a['radius'] for a in v})==1,
                    'joint interval size')
            tabs['radii'].append(dict(dataset=ds,group=label,metric=metric,n=len(v),radius=v[0]['radius'],
                    valid=v[0].get('joint_valid',min(int(r['valid']) for r in v)),
                    positive=sum(float(r['joint_low'])>1.e-12 for r in v),
                    negative=sum(float(r['joint_high'])< -1.e-12 for r in v)))
        print('read',ds,len(cache[ds]),len(selected),flush=True)
    return tabs,cache


def save(tabs,out,verify):
    for k,v in tabs.items():
        print(k,checked_csv(out/(k+'.csv'),v,verify),flush=True)
