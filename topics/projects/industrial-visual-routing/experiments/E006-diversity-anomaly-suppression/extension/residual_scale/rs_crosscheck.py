"""Check P25 released counts, all intervals and witnesses using the exported tables."""
from argparse import ArgumentParser
from collections import defaultdict,Counter
import csv
import json
from math import isclose
from pathlib import Path
from rs_digest import SOURCE,HERE,DATASETS,LEVELS,signed,publish

RESULTS=HERE/'results'
COLS=('raw','all12','omit27','spare_iso_omit')
AXES=('P4','MS0740','MS0165','MS0924','mean4')


def readback():
    src=json.loads((SOURCE/'switch/summary.json').read_text())['tables']
    tables={k:list(signed(RESULTS/'switch'/(k+'.csv'),v))for k,v in src.items()}
    others=json.loads((RESULTS/'witness/accepted.json').read_text())['tables']
    w={k[:-4]:list(signed(RESULTS/'witness'/k,v))for k,v in others.items()}
    return tables,w


def totals(tables):
    desc={r['pair']:r for r in tables['directions']}
    assert len(desc)==86*85
    order=[(k,v)for k in LEVELS for v in LEVELS if k or v]
    stats=defaultdict(Counter)
    success=defaultdict(set)
    grand=Counter()
    original={r['condition']:r for r in tables['totals']}
    for signal in AXES:
        arms=tables['lines_'+signal]
        assert {r['pair']for r in arms}==set(desc)
        passed=Counter()
        intervals=Counter()
        end={}
        for key,rows in tables.items():
            if not key.startswith('intervals_'+signal+'_'):continue
            for r in rows:
                assert r['signal']==signal
                start,stop=int(r['first']),int(r['last'])
                assert 0<=start<=int(r['state'])<=stop<16400
                assert float(r['left_open'])<float(r['t'])<=float(r['right_closed'])
                assert stop-start+1==int(r['states'])
                assert 0<=int(r['min_products'])<=int(r['pass_products'])<=int(r['max_products'])<=27
                group=r['pair'],r['condition']
                assert end.get(group,-2)+1<start
                end[group]=stop
                passed[group]+=stop-start+1
                intervals[group]+=1
        for r in arms:
            p=r['pair']
            d=desc[p]
            group=float(d['lam_low']),float(d['lam_high'])
            out=stats[group]
            out['lines']+=1
            assert d['low']==desc[d['reverse']]['high'] and d['high']==desc[d['reverse']]['low']
            assert int(r['raw_reverse'])==int(arms[int(d['reverse'])]['raw'])
            for name in original:
                n=int(r[name])
                assert 0<=n<=16400
                if name not in ('AP192','previous'):
                    assert n==passed[p,name] and int(r[name+'_segments'])==intervals[p,name]
                if n:
                    success[name].add(p)
                    grand[name]+=n
                    grand[name+'_lines']+=1
                    grand[name+'_segments']+=int(r[name+'_segments'])
                    out[name]+=n
                    out[name+'_lines']+=1
                    out[name+'_segments']+=int(r[name+'_segments'])
                    if d['family']=='lambda':out[name+'_lambda_lines']+=1
                    if int(d['old'])>=0:out[name+'_old_lines']+=1
    for name,u in original.items():
        assert len(success[name])==int(u['pairs'])
        assert grand[name]==int(u['positions']) and grand[name+'_lines']==int(u['lines'])
        assert grand[name+'_segments']==int(u['segments'])
    assert set(stats)==set(order)
    fields=['lines']+[c+b for c in COLS for b in ('','_lines','_segments','_lambda_lines','_old_lines')]
    return [dict(low=k,high=v,**{name:stats[k,v][name]for name in fields})for k,v in order]


def verify_midpoints(tables,w):
    cases=tables['representatives']
    assert len(cases)==len(w['representatives'])
    quality={(r['dataset'],r['arm']):r for r in w['quality']}
    summaries={r['code']:r for r in w['minimum_passes'] if r['group']=='all24'}
    data=[]
    for b,r in zip(cases,w['representatives'],strict=True):
        assert all(b[k]==r[k]for k in ('code','signal','low','high','t'))
        name=r['code']
        for d in DATASETS:
            q=quality[d,name]
            for origin,actual in [('micro','micro_tp'),('fp','fp'),('tp','tp'),('auroc','auroc'),
                                  ('ap','ap'),('micro05','micro_at_05')]:
                assert isclose(float(b[d+'_'+origin]),float(q[actual]),rel_tol=0,abs_tol=1e-12),(name,d,origin)
        rec=summaries[name]
        assert rec['observed_all_datasets']=='1'
        data.append(dict(**b,**{c:v for c,v in rec.items()if c!='code'}))
    return data


def main():
    p=ArgumentParser()
    p.add_argument('--verify',action='store_true')
    args=p.parse_args()
    tables,w=readback()
    publish(RESULTS/'support/dose_pairs.csv',totals(tables),args.verify)
    publish(RESULTS/'support/midpoints.csv',verify_midpoints(tables,w),args.verify)

if __name__=='__main__':
    main()
