"""Every member of the matched comparisons, with analytical and five-hash diagnostics."""
from collections import defaultdict
from types import SimpleNamespace
from itertools import product
import argparse
import hashlib
import numpy as np

from analysis6 import checked_csv, keyed
from common6 import ALL, DS, csv_rows, hashfile, require, run_dir
from verification.archived import install
from assess_moments import p,study,NAME,contrasts,families
from decision_tables import columns,shortlist
from policy_run import SPLITS
import route_statistics as rs

OUT=study.OUT
HOME=study.DIR.parent


def identity(stamp):
    seen={r['signature']:(r['first_stage'],r['first_arm']) for r in csv_rows(HOME/'results/equivalence.csv')
          if r['scope']=='all' and r['kind']=='selector'}
    known={}
    for folder in ('local_reference','response_model','elastic','matched'):
        for row in csv_rows(HOME/folder/'results/assignments.csv'):
            key=row['signature']
            require(seen.setdefault(key,(row['first_stage'],row['first_arm']))==(row['first_stage'],row['first_arm'])
                    and known.setdefault(key,row['scores'])==row['scores'],'old paths')
    require(len(seen)==10378,'old population')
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
        stage,arm=seen.setdefault(key,('P12',a))
        require(known.setdefault(key,val)==val,'same-choice mismatch')
        items.append(dict(stage='P12',arm=a,first_stage=stage,first_arm=arm,new=int(stage=='P12' and a==arm),
                          signature=key,scores=val))
    print('assignments',len(items),len({r['signature'] for r in items}),len(seen)-10378,len(seen),flush=True)
    return items


def pair_rows(ds,q,tables):
    expected=keyed(tables['expectation'],'arm')
    matched=keyed(tables['checks'],'arm')
    radii=keyed(tables['mean_direction'],'contrast','metric')
    coverage=keyed(tables['coverage'],'arm')
    same=keyed(tables['same_input'],'arm')
    out=[]
    for g,u,b in p.PAIRS:
        sides=[[p.arm(g,u,d,b,s) for s in p.SEEDS] for d in (True,False)]
        a,r=[arms[0] for arms in sides]
        spec=p.DESIGN[a]
        item=dict(dataset=ds,group=g,utility=u,condition='risk' if b else 'always',high=a,low=r,
                  active=matched[a]['active_mean'],cdf_max=matched[a]['cdf_error_max'],
                  full_cdf=matched[a]['full_cdf_error_mean'])
        for label,names in zip(('high','low'),sides,strict=True):
            head=names[0]
            for key in rs.METRICS:
                value=[float(q[name][key]) for name in names]
                item[label+'_'+key]=np.mean(value)
                item[label+'_min_'+key]=np.min(value)
                item[label+'_max_'+key]=np.max(value)
            for key in ('area_192','all_cells_192','retained_but_missed','offset_micro','offset_normal'):
                item[label+'_'+key]=np.mean([float(coverage[n][key]) for n in names])
            item[label+'_same_micro']=np.mean([float(same[n]['same_micro']) for n in names])
            for key in ('auroc','area','full','hit','same','same_micro','proxy'):
                item[label+'_expected_'+key]=float(expected[head][key])
        for key in rs.METRICS:
            record=radii[a,key]
            item[key+'_delta']=item['high_'+key]-item['low_'+key]
            require(abs(item[key+'_delta']-float(record['delta']))<1.e-9,'aggregate delta')
            for term in ('joint_low','joint_high'):
                item[key+'_'+term]=record[term]
        for key in ('auroc','area','full','hit','same','same_micro','proxy'):
            item[key+'_expected_delta']=item['high_expected_'+key]-item['low_expected_'+key]
        require(abs(item['proxy_expected_delta']-float(matched[a]['utility_gain_mean']))<1.e-10 and
                spec['seed']==p.SEEDS[0],'proxy delta')
        out.append(item)
    return out


def summary(ds,q,pairs):
    for g in p.GROUP:
        items=[v for v in pairs if v['condition']=='always' and v['group']==g]
        require(len(items)==59,'proxy support')
        arms=[a for a,v in p.DESIGN.items() if v['group']==g and v['direction'] in ('high','low')]
        block=dict(dataset=ds,group=g,contrasts=len(items),arms=len(arms))
        for k in ('AP192_strict',p.P3+'_strict','AnomalyDINO672_strict'):
            block[k.replace(p.P3,'P3')]=sum(int(q[a][k]) for a in arms)
        for k in ('active','full_cdf','high_same_micro','low_same_micro','high_offset_micro','low_offset_micro',
                  'high_area_192','low_area_192','high_expected_area','low_expected_area',
                  'high_expected_full','low_expected_full','area_expected_delta','auroc_expected_delta',
                  'high_expected_auroc','low_expected_auroc'):
            block[k]=np.mean([float(v[k]) for v in items])
        for k in rs.METRICS:
            for suffix in ('high_'+k,'low_'+k,k+'_delta'):
                block[suffix]=np.mean([v[suffix] for v in items])
            block[k+'_better']=sum(v[k+'_delta']>1.e-10 for v in items)
            block[k+'_positive']=sum(float(v[k+'_joint_low'])>1.e-10 for v in items)
            block[k+'_negative']=sum(float(v[k+'_joint_high'])< -1.e-10 for v in items)
        yield block


def publish(verify):
    install()
    stamp=study.check()
    tabs=defaultdict(list)
    tabs['assignments']=identity(stamp)
    ids=keyed(tabs['assignments'],'arm')
    cache={}
    selected={p.P3}
    for g,u in product(p.GROUP,p.FOCUS):
        selected.update(p.arm(g,u,d) for d in (True,False))
    for ds in DS:
        q=keyed(rs.read(NAME+ds,'quality',stamp),'arm')
        require(tuple(q)==p.ARMS,'quality order')
        cache[ds]=q
        selected.update(shortlist(ds,q,SimpleNamespace(PATHS=p.PATHS[1:]),tabs['selection']))
    for a in p.PATHS:
        rows=[cache[d][a] for d in DS]
        tabs['cross'].append(dict(arm=a,new=ids[a]['new'],
               **{d:int(v['AP192_strict']) for d,v in zip(DS,rows,strict=True)},
               all_strict=int(all(int(r['AP192_strict']) for r in rows)),
               both=int(all(int(r['AP192_strict']) for r in rows[:2])),
               both_independent=int(all(int(r['cross_epsilon'])==9 for r in rows[:2]))))
    use=set(rs.STANDARD)|{prefix+a for a in selected for prefix in ('','ONLY_','REM_')}
    declared={**families(),**contrasts()}
    for ds in DS:
        name=NAME+ds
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
        part={}
        for k in ('checks','expectation','same_input','partition','coverage',*contrasts()):
            part[k]=rs.read(name,k,stamp)
            tabs[k].extend(part[k])
        pairs=pair_rows(ds,cache[ds],part)
        tabs['pairs'].extend(pairs)
        tabs['families'].extend(summary(ds,cache[ds],pairs))
        packs=defaultdict(list)
        for k in ('intervals',*contrasts()):
            for r in rs.read(name,k,stamp) if k=='intervals' else part[k]:
                if k=='intervals' and r['arm'] in use:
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
    require(stamp==study.check(),'changed design')
    for k,v in tabs.items():
        print(k,checked_csv(OUT/(k+'.csv'),v,verify),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--verify',action='store_true')
    publish(ap.parse_args().verify)
