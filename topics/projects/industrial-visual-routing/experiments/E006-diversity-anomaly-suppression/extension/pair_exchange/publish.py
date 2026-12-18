"""Validate and gather the signed paired experiments, their draws and raw paths."""
from collections import defaultdict
import argparse
import time
import numpy as np
from common6 import csv_rows, load, keyset, cohort, hashfile, run_dir, require
from analysis6 import checked_csv, keyed
from examine import DS, KEEP, NAME, OUT, EPS, REPS, KINDS, check, group, install, p, parents, prev, swap, ROOT
import rank_boot as rb


def collect(folder,info,tabs):
    for key,meta in info['files'].items():
        path=folder/(key+'.csv')
        require(path.stat().st_size==meta['bytes'] and hashfile(path)==meta['sha256'],'bad '+key)
        rows=csv_rows(path)
        require(len(rows)==meta['rows'],'bad row count')
        tabs[key].extend(rows)


def inspect(ds,stamp,tabs,bootstrap=False):
    label=rb.TAG if bootstrap else NAME+ds
    deps=(NAME+ds,prev.NAME+ds) if bootstrap else parents(ds)
    folder,scope=group(label,ds,stamp,True,deps)
    r=load(folder/'accepted.json')
    q=cohort(ds,'test')[1]
    created=load(folder/'config.json')['created']
    require(r['run']==folder.name and r['order']==keyset(q) and r['sealed']>=created and
            all(r[k]==v for k,v in scope.items()),'inconsistent acceptance')
    tabs['receipts'].append(dict(dataset=ds,tag=label,run=folder.name,stamp=stamp,
         accepted=hashfile(folder/'accepted.json'),routing=r.get('routing',''),created=created,sealed=r['sealed']))
    collect(folder,r,tabs)
    if bootstrap:
        draws=prev.study.from_file(folder,'draws',r['arrays'])
        require(draws.shape==(2,2001,932) and len(r['arms'])==932 and np.isfinite(draws).all(),'bootstrap')
        return
    require(hashfile(folder/'routing.json')==r['routing'],'routing receipt')
    c=load(folder/'routing.json')
    require(c['run']==folder.name and c['order']==r['order'] and created<=c['sealed']<=r['sealed']
            and c['stamp']==stamp,'routing identity')
    collect(folder,c,tabs)
    curve=keyed([t for t in tabs['curve'] if t['dataset']==ds],
                'category','design','k','target','direction','kind','metric')
    expected=0
    for row in tabs['match']:
        if row['dataset']!=ds:
            continue
        k=int(row['k'])
        prefix=(row['category'],row['design'],row['k'])
        key='-'.join((*prefix[:2],f'{k:02}'))
        selection=prev.study.from_file(folder,key,c['orders'])
        raw=prev.study.from_file(folder,'metrics-'+key,r['metrics'])
        n=1+int(row['paired'])
        require(selection.shape==(REPS,3,k) and raw.shape==(n,3,4,REPS,2)
                and np.isfinite(raw).all() and raw.min()>=-EPS and raw.max()<=1.+EPS,'raw arrays')
        for i,t in enumerate(swap.TARGETS[:n]):
            for j,way in enumerate(swap.DIRECTIONS):
                for h,kind in enumerate(KINDS):
                    for m,metric in enumerate(swap.STAT):
                        item=curve[(*prefix,t,way,kind,metric)]
                        v=raw[i,j,h,:,m]
                        require(abs(v.mean()-float(item['mean']))<EPS and int(item['reps'])==REPS,
                                'array mean')
                        expected+=1
    require(expected==len(curve) and len(c['orders'])==len(r['metrics'])==
            sum(t['dataset']==ds for t in tabs['match']),'metric coverage')
    if ds==rb.DS:
        data=prev.study.from_file(folder,'scores',r['arrays'])
        require(data.shape==(29,4,KEEP,len(q)) and len(r['bootstrap'])==29,'resampled inputs')


def publish(verify):
    install()
    stamp=check()
    tabs=defaultdict(list)
    for ds in DS:
        inspect(ds,stamp,tabs)
    inspect(rb.DS,stamp,tabs,True)
    require({k:len(v) for k,v in tabs.items()}==dict(receipts=4,support=28,match=101,
          curve=4680,contrast=2256,contribution=3510,intervals=344,checks=8),'population')
    require(sum(int(row['capacity'])>0 for row in tabs['support'])==6,'supported products')
    out={k:checked_csv(OUT/(k+'.csv'),v,verify) for k,v in tabs.items()}
    require(check()==stamp,'digest changed')
    p.fixed(ROOT/'summary.json',dict(stamp=stamp,outputs=out,
            inputs={r['tag']:r['accepted'] for r in tabs['receipts']}),verify)
    print('verified' if verify else 'written', {k:v['rows'] for k,v in out.items()})


if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('--verify',action='store_true')
    publish(arg.parse_args().verify)
