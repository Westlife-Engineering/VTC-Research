"""Compact all P14 treatment effects while retaining a signed path to each local tensor."""
import argparse
from collections import defaultdict
from itertools import product
import numpy as np
from analysis6 import keyed, checked_csv
from common6 import DS, csv_rows, hashfile, load, require, run_dir
from verification.archived import install
import assess_reassign as a
from assess_reassign import ARMS, B, KINDS, MEASURES, MODES, NAME, SUBSET, p, study, tag, rs

EPS=1.e-10


def bindings(ds,stamp,tables):
    parent={}
    for phase in ('cal','test'):
        name=tag(phase,ds)
        folder=run_dir(name)
        q,x,r=study.data(phase,ds,stamp)
        rt=load(folder/'routing.json')
        strata=csv_rows(folder/'strata.csv')
        require(hashfile(folder/'strata.csv')==rt['strata']['sha256']
                and rt['sealed']<=r['sealed'] and r['stamp']==rt['stamp']==stamp
                and tuple(r['measures'])==study.RESULT and
                all(hashfile(folder/(k+'.npy'))==v for k,v in {**r['certificates'],**rt['routes']}.items()),
                'bad raw record')
        by=defaultdict(list)
        for row in strata:
            by[row['arm'],row['mode']].append(row)
        require(set(by)==set(product(p.PATHS,MODES)),'strata')
        for (arm,mode),group in by.items():
            totals={key:sum(int(s[key]) for s in group) for key in
                   ('n','groups_pinned','cells','fixed_eligible','movable')}
            require(totals['n']==len(q)==totals['groups_pinned']+totals['fixed_eligible']+totals['movable'],
                    'lost samples')
            parent[phase,arm,mode]=totals
        tables['strata'].extend(strata)
        tables['receipts'].append(dict(dataset=ds,phase=phase,run=folder.name,stamp=stamp,
              accepted=hashfile(folder/'accepted.json'),route=r['routes'],scores=r['scores'],cuts=r['cuts']))
    return parent


def cross(ds,src,totals,tabs):
    by=keyed(src['conditional'],'arm','mode','kind','metric')
    local=keyed(src['local'],'category','arm','mode','kind','metric')
    mov=keyed(src['movement'],'category','arm','mode')
    cats=sorted({r['category'] for r in src['movement']} - {'ALL'})
    ci=keyed([r for k in (*KINDS,'beyond_only') for r in src[k]],'contrast','group','metric')
    for arm,m in product(p.PATHS,MODES):
        item=mov['ALL',arm,m]
        record=dict(dataset=ds,arm=arm,mode=m)
        for phase in ('cal','test'):
            t=totals[phase,arm,m]
            record[phase+'_movable']=t['movable']
            record[phase+'_n']=t['n']
            record[phase+'_fraction']=t['movable']/t['n']
        require(0<=float(item['changed'])<=record['test_movable'] and
                (int(item['nontrivial'])==0)==(record['test_movable']==0),'mobility')
        record.update({k:item[k] for k in ('changed_fraction','micro_changed','cross_gate',
                              'risk_difference','offset_difference','alarms_changed')})
        tabs['support'].append(record)
        for kind,k in product(KINDS,MEASURES):
            h=by[arm,m,kind,k]
            row=ci[arm+'_'+m,kind,k]
            denom=len(cats) if k in ('auroc','ap') else int(item['micro']) if k=='micro_at_05' else 1
            values=np.asarray([float(local[c,arm,m,kind,k]['delta']) for c in cats])
            require(abs(values.sum()/denom-float(h['delta']))<EPS and
                    int(h['total'])==p.REPEATS and int(row['family'])==len(p.SUB),'pooled identity')
            tabs['effects'].append(dict(**h,local_higher=int((values>EPS).sum()),
                 local_ties=int((abs(values)<=EPS).sum()),local_lower=int((values< -EPS).sum()),
                 min_product=cats[values.argmin()],max_product=cats[values.argmax()],
                 **{'paired_'+key:row[key] for key in ('delta','low','high','joint_low','joint_high','valid')}))
        for k in MEASURES:
            a,b=[float(by[arm,m,v,k]['delta']) for v in ('actual','only')]
            parent=ci[arm+'_'+m,'beyond_only',k]
            tabs['difference'].append(dict(**parent,delta_all=a-b))
    for t in src['direction']:
        high,low=t['contrast'].split('-')
        low,m,kind=low.split('_')
        effect=float(by[high,m,kind,t['metric']]['delta'])-float(by[low,m,kind,t['metric']]['delta'])
        tabs['direction'].append(dict(**t,delta_all=effect))
    for (label,k) in product((*KINDS,'beyond_only'),MEASURES):
        for m in MODES:
            rows=[ci[arm+'_'+m,label,k] for arm in p.PATHS]
            mv=np.array([float(mov['ALL',arm,m]['changed_fraction']) for arm in p.PATHS])
            no=[arm for arm in p.PATHS if totals['test',arm,m]['movable']==0]
            tabs['overview'].append(dict(dataset=ds,kind=label,metric=k,mode=m,
                       higher=sum(float(r['joint_low'])>EPS for r in rows),
                       lower=sum(float(r['joint_high'])< -EPS for r in rows),n=len(rows),
                       median_moved=np.median(mv),unmoved=len(no),zero='|'.join(no),
                       pair_radius=rows[0]['radius'],family=rows[0]['family']))


def main(verify):
    install()
    stamp=study.check()
    tables=defaultdict(list)
    for ds in DS:
        totals=bindings(ds,stamp,tables)
        src={k:rs.read(NAME+ds,k,stamp) for k in (*a.comparisons(),'conditional','local','movement','quality',
              'by_product','checks','thresholds')}
        folder=run_dir(NAME+ds)
        report=folder/'report/accepted.json'
        tables['receipts'].append(dict(dataset=ds,phase='assess',run=folder.name,stamp=stamp,
                       accepted=hashfile(folder/'accepted.json'),report=hashfile(report)))
        require(len(src['quality'])==len(ARMS) and len(src['conditional'])==len(p.SUB)*4*len(MEASURES)
                and max(float(v['error']) for v in src['checks'])<EPS,'verification')
        for key in ('checks','movement'):
            tables[key].extend(src[key])
        for key in ('quality','by_product','thresholds'):
            tables[key].extend(v for v in src[key] if v['arm'] in ARMS[:B])
        cross(ds,src,totals,tables)
    for name,table in tables.items():
        print(name,checked_csv(p.OUT/(name+'.csv'),table,verify),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    main(parser.parse_args().verify)
