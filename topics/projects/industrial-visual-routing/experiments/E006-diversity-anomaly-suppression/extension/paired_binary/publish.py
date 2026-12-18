"""Regenerate every P14b crossover and verify the static endpoints against the raw P13 controls."""
from collections import defaultdict
from itertools import product
import argparse
import statistics
import numpy as np
from common6 import csv_rows, DS, require, hashfile, run_dir, load
from analysis6 import checked_csv, keyed
from paired import check, tag, KINDS, METRICS, MODES, LINE, CENTER, OUT, install, parents, rs, p13, p

PHASES=('cal','test')
TERMS=('low','high','actual','random','routing')
EPS=1.e-12


def read(ds,phase,stamp,tables):
    target=run_dir(tag(phase,ds))
    a=load(target/'accepted.json')
    require(a['experiment']==stamp and a['dataset']==ds and a['phase']==phase and a['run']==target.name
        and a['inputs']=={k:hashfile(run_dir(k)/'accepted.json') for k in parents(phase,ds)}
        and all(hashfile(target/k)==v for k,v in a['records'].items()),'invalid evidence')
    tables['receipts'].append(dict(dataset=ds,phase=phase,run=target.name,protocol=stamp,
        sha256=hashfile(target/'accepted.json'),files=len(a['records'])))
    audit=keyed(csv_rows(target/'audit.csv'),'category')
    for item in audit.values():
        tables['audit'].append(dict(**item,eligible=int(item['rows'])-int(item['pinned'])))
    if phase=='test' and ds!='KSDD2':
        return audit,csv_rows(target/'details.csv')
    return audit,[]


def checks(d,cat,rows,base,cal):
    n=int(cal['rows'])
    paths=set()
    for r in rows:
        path=(r['signal'],float(r['t']),r['mode'])
        paths.add(path)
        require(r['arm']==p.SEEN[path[0],path[2],path[1]] and int(r['center'])==int(path[1] in CENTER)
                and r['category']==cat and r['dataset']==d and r['kind'] in KINDS,'route key')
        require(0<=int(r['normal_high'])<=n and 0<=int(r['test_high'])<=int(r['n']),'invalid count')
        for k in METRICS:
            lo,hi,observed,shuffle,routing=[float(r[k+'_'+v]) for v in TERMS]
            require(abs(observed-shuffle-routing)<EPS,'decomposition')
            if r['kind']=='actual':
                require(abs(lo-float(base[cat,r['low']][k]))<EPS and
                        abs(hi-float(base[cat,r['high']][k]))<EPS,'static reference')
            if r['kind']=='only':
                require(abs(lo-hi)<EPS and abs(hi-float(base[cat,'AP192'][k]))<EPS,'static offset')
            elif r['kind']=='removed':
                require(abs(lo-float(base[cat,r['low']][k]))<EPS and
                        abs(hi-float(base[cat,r['high']][k]))<EPS,'offset at fixed endpoint')
            elif r['kind']=='restore':
                require(abs(observed-float(base[cat,r['arm']][k]))<EPS,'restore reference')
    require(paths==set(LINE) and len(rows)==len(LINE)*len(KINDS),'path completeness')


def summary(dataset,cat,items,tables):
    data=keyed(items,'mode','kind','signal','t')
    for k,window,metric in product(KINDS,('center','full'),METRICS):
        target=CENTER if window=='center' else p.T
        a,b=[[data[m,k,u,str(t)] for u,t in product(p.SIGNALS,target)] for m in MODES]
        require(all(i['normal_high']==j['normal_high'] and i['test_high']==j['test_high']
                    for i,j in zip(a,b,strict=True)),'mismatched risk distribution')
        row=dict(dataset=dataset,category=cat,kind=k,window=window,metric=metric,points=len(a))
        for suffix in TERMS:
            x,y=[np.asarray([float(r[metric+'_'+suffix]) for r in v]) for v in (a,b)]
            z=y-x
            row.update({'U_'+suffix:x.mean(),'G_'+suffix:y.mean(),'diff_'+suffix:z.mean(),
                'lower_'+suffix:int((z< -EPS).sum()),'ties_'+suffix:int((abs(z)<=EPS).sum()),
                'higher_'+suffix:int((z>EPS).sum())})
        require(abs(row['diff_actual']-row['diff_random']-row['diff_routing'])<EPS,'summary')
        tables['crossover'].append(row)
        if k=='actual':
            for t in target if window=='full' else ():
                s=dict(dataset=dataset,category=cat,metric=metric,t=t)
                for suffix in ('actual','random','routing'):
                    v=[float(data['G',k,u,str(t)][metric+'_'+suffix])-
                       float(data['U',k,u,str(t)][metric+'_'+suffix]) for u in p.SIGNALS]
                    s.update({suffix:statistics.fmean(v),suffix+'_min':min(v),suffix+'_max':max(v)})
                tables['thresholds'].append(s)


def run(verify):
    install()
    stamp=check()
    tables=defaultdict(list)
    for ds in DS:
        cal,_=read(ds,'cal',stamp,tables)
        test,details=read(ds,'test',stamp,tables)
        base=keyed(rs.read('channel-assess-'+ds,'by_product',p13.check()),'category','arm')
        require(set(cal)==set(test),'stage scope')
        tables['details'].extend(details)
        for cat,item in test.items():
            rows=[r for r in details if r['category']==cat]
            require(item['changed']==cal[cat]['changed'] and bool(rows)==bool(int(item['changed'])),'changed set')
            if not rows:
                continue
            checks(ds,cat,rows,base,cal[cat])
            summary(ds,cat,rows,tables)
            for m in MODES:
                s=[v for v in rows if v['mode']==m and v['kind']=='actual']
                r=s[0]
                out=dict(dataset=ds,category=cat,mode=m,low=r['low'],high=r['high'],G=r['G'],
                         cal_n=cal[cat]['rows'],test_n=item['rows'])
                for level in ('high','low'):
                    out.update({k+'_'+level:r[k+'_'+level] for k in METRICS})
                for target in ('center','full'):
                    f=[v for v in s if target=='full' or v['center']=='1']
                    out.update({a+'_'+target:statistics.fmean(int(v[a+'_high']) for v in f)/int(n) for a,n in
                              [('normal',cal[cat]['rows']),('test',item['rows'])]})
                tables['endpoints'].append(out)
    require(len(tables['details'])==19008 and len(tables['audit'])==56 and len(tables['crossover'])==288 and
            len(tables['thresholds'])==1188 and len(tables['endpoints'])==18,'coverage')
    for ds,window,kind,metric in product(DS,('center','full'),KINDS,METRICS):
        affected=[r for r in tables['crossover'] if (r['dataset'],r['window'],r['kind'],r['metric'])==
                  (ds,window,kind,metric)]
        count=sum(r['dataset']==ds and r['phase']=='test' for r in tables['audit'])
        row=dict(dataset=ds,window=window,kind=kind,metric=metric,changed=len(affected),total=count)
        for effect in ('actual','random','routing'):
            row[effect]=sum(r['diff_'+effect] for r in affected)/(count if metric=='auroc' else 1)
        require(abs(row['actual']-row['random']-row['routing'])<EPS,'pooled comparison')
        tables['pooled'].append(row)
    for k,rows in tables.items():
        print(k,checked_csv(OUT/(k+'.csv'),rows,verify))


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--verify',action='store_true')
    run(a.parse_args().verify)
