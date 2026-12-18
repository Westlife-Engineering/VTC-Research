"""Read-only validation of the added cross-card replays and normal support counts."""
from collections import defaultdict
import argparse
import os
import time

import numpy as np

from analysis6 import checked_csv
from cal_support import ANCHORS
from common6 import (DS, cohort, digest, hashfile, keyset, load, put, require, run_dir)
from contract6 import QWEN_NEW, read_row, unpack
from design import DIR, OUT, RUN
from fleet6 import is_free
from freeze import check, install, LOCK
from ledger6 import utc
from stage6 import read_index


def process(tag, stamp, verify):
    probe=tag=='support'
    arms=ANCHORS if probe else QWEN_NEW
    phase='cal' if probe else 'dev'
    source='cal_support.py' if probe else 'replay.py'
    root=RUN/tag
    rows=[]
    lanes=[]
    stats=defaultdict(lambda:np.zeros(4,dtype=np.int64))
    details=defaultdict(list)
    receipts={}
    for g in range(8):
        folder=root/str(g)
        begin=load(folder/'start.json')
        binding=load(folder/'binding.json')
        end=load(folder/'end.json')
        require(begin['start']<=binding['time']<end['end'] and end['code']==0 and
                begin['physical']==binding['physical']==g and begin['pid']==binding['pid'] and
                begin['uuid']==binding['state']['uuid'] and is_free(binding['state']) and
                binding['script']==begin['version']==hashfile(DIR/source) and
                binding['stamp']==stamp,'binding or version')
        if probe:
            require(tuple(binding['anchors'])==arms and binding['launcher']==hashfile(DIR/'replay.py'),
                    'anchor or launcher mismatch')
        else:
            require(binding['scope']==keyset(cohort('KSDD2','dev')[1][g::8]) and
                    binding['parent']==run_dir('dev').name,'dev partition')
        lanes.append(dict(stage=tag,physical=g,uuid=begin['uuid'],pid=begin['pid'],
                          start_utc=utc(begin['start']),end_utc=utc(end['end']),rc=end['code'],
                          gpu_hours=(end['end']-begin['start'])/3600,binding=hashfile(folder/'binding.json'),
                          source_sha256=binding['script'],log_sha256=hashfile(folder/'process.log')))
    for ds in DS if probe else ('KSDD2',):
        normal,query=cohort(ds,phase)
        previous='cal-'+ds if probe else 'dev'
        old=read_index(previous,stamp)
        if probe:
            for g in range(8):
                require(load(root/str(g)/(ds+'.json'))==
                        dict(parent=run_dir(previous).name,rows=keyset(query[g::8])),'cal partition')
        for i,s in enumerate(query):
            g=i%8
            name=f'{ds}-{i:05d}.json' if probe else f'{i:04d}.json'
            path=root/str(g)/name
            receipts[str(path.relative_to(root))]=hashfile(path)
            item=load(path)
            parent=old[s['id']]
            record=read_row(parent)
            start=item['start' if probe else 'time']
            require(item['index']==i and item['id']==s['id']==record['id'] and
                    item['original' if probe else 'id_hash']==parent['sha'] and
                    item['end']>start and set(item['verified'])==set(arms),'index alignment')
            if probe:
                require(item['category']==s['category'] and item['source']==ds and
                        item['bank']==record['library'] and len(item['top1024'])==64 and
                        np.max(np.abs(unpack(item['reference16'])))<=1,'signal or split')
                kref=len(normal[s['category']])
                last=0
                for k in (1,3,5,10,20,32,64,128,256,512,1024):
                    total,single,full=item['support'][str(k)]
                    require(max(576,last)<=total<=576*min(kref,k) and
                            0<=single<=576 and 0<=full<=576-single and
                            (not full or k>=kref) and (not single or k<=576) and
                            (k!=1 or single==total==576),'normal source counts')
                    last=total
                    for c in (s['category'],'ALL'):
                        stats[ds,c,k]+=np.array([576,total,single,full])
            else:
                require(digest(record['signals'])==item['signals'],'base map')
            for a in arms:
                out=record['outputs'][a]
                want=dict(sha=digest(out),value=out['s']) if probe else digest(out)
                require(want==item['verified'][a],'changed generation, selection or score')
            details[g].append(item)
            if (i+1)%1000==0:
                print('checked',tag,ds,i+1,flush=True)
        rows.append(dict(stage=tag,dataset=ds,split=phase,images=len(query),arms=len(arms),
                         replayed=len(query)*len(arms),keyset=keyset(query),parent=run_dir(previous).name))
    for entry in lanes:
        g=entry['physical']
        values=details[g]
        require(len(values)==len(list((root/str(g)).glob('*-*.json' if probe else '[0-9]*.json'))),
                'extra or missing inputs')
        entry.update(images=len(values),forwards=len(values)*len(arms),
                     max_allocated=max(v['peak_allocated'] for v in values),
                     max_reserved=max(v['peak_reserved'] for v in values))
    require(sum(x['images'] for x in rows)==(11508 if probe else 631),'population')
    dist=[]
    for (ds,cat,k),(cells,n,one,all_) in sorted(stats.items()):
        dist.append(dict(dataset=ds,category=cat,k=k,cells=cells,mean_distinct=n/cells,
                         one_reference=one,all_references=all_,one_share=one/cells,all_share=all_/cells))
    dest=RUN/(tag+'-verified.json')
    acceptance=dict(rows=rows,lanes=lanes,source=source,observations=hashfile(root/'observations.jsonl'),
                    digest=digest(receipts),parent=stamp,extension=load(LOCK)['stamp'])
    if not verify and not dest.exists():
        put(dest,acceptance,pretty=True)
    require(load(dest)==acceptance,'changed preparation data')
    print('verified',tag,digest(receipts),len(receipts),sum(r['replayed'] for r in rows),flush=True)
    return rows,lanes,dist


def audit(verify):
    require(os.environ['CUDA_VISIBLE_DEVICES']=='','CPU only')
    parent=install()
    check()
    rows,lanes,dist=[],[],[]
    for stage in ('replay','support'):
        r,l,d=process(stage,parent,verify)
        rows+=r
        lanes+=l
        dist+=d
    for name,table in (('preparation',rows),('preparation_sessions',lanes),('neighbor_sources',dist)):
        print(name,checked_csv(OUT/(name+'.csv'),table,verify))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    audit(parser.parse_args().verify)
