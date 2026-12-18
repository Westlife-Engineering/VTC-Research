"""Descriptive bounds. No estimates here are sent to calibration, selection or inference."""
import argparse
from collections import defaultdict
import os
import sys
import time

import numpy as np
import limit

from analysis6 import checked_csv
from common6 import (ALL, DS, HERE, allocate, csv_rows, digest, hashfile, load,
                     require, run_dir, keyset)
from policy import FORMULA
from response_audit import responses
from response_plan import ARMS as PROFILE, TAG
from policy_run import fixed
from design import ADDED, COMBINED, CELLS
from freeze import check, install, original, tag as extra
from stage6 import load_scores
import stages

ALL_HOST=ALL[1:59]
PURE=('AN','AN16','AP192','SETS_VLM','ADORE_SINGLE','ADORE_RANK')
SUPPRESSION=('ST','B1','B_progress_linear_max_0p2','B_progress_linear_max_1','B_local_count_scale_2','DY')
MIXED=('ST','A2_block_8','A2_block_16','A2_block_24','A3_mid_weight_0p75')
DIVERSITY=('ST','D1_neighbors_5','D1_neighbors_10','D2_slope_1p5')


def menus(mode):
    if mode=='original':
        return {'AP192':('AP192',),'ST':('ST',),'AN':('AN',),'V':('V',),
                'single_D':DIVERSITY,'single_A':MIXED,'single_weight':('V','ST'),
                'deduction':SUPPRESSION,'pure_A':PURE,
                'no_pure_A':tuple(a for a in FORMULA if a not in PURE),
                'twenty':FORMULA,'formula58':ALL_HOST}
    if mode=='factor':
        result={'host213':ALL_HOST+ADDED,'grid90':tuple(CELLS.values())}
        for i,base in enumerate(('D','A','lambda','beta','C')):
            for value in sorted({key[i] for key in CELLS}):
                result[f'grid_fixed_{base}_{value}']=tuple(a for key,a in CELLS.items()
                                if key[i]==value and (i!=4 or key[3]!='off'))
        for key in ('off','fixed','linear'):
            result['D_A_weight_'+key]=tuple(a for spec,a in CELLS.items() if spec[3]==key and spec[4]=='base')
        return result
    from challenger_plan import ARMS as NEW
    return {'host225':ALL_HOST+ADDED+NEW,'P5':NEW,'profile32':FORMULA+NEW,
            'patch':('AP192','AN16',*NEW[:5]),'conditional_DPP':tuple(NEW[5:8]),
            'DPP_FL_V':('V',*NEW[5:9]),'cell':tuple(NEW[9:])}


def data(mode,phase,d,base,stamp):
    if mode=='original':
        q,x=load_scores(original(phase,d),base)
        return q,x,ALL
    q,x=stages.load_scores(phase,d,stamp)
    if mode=='factor':
        return q,x,COMBINED
    from challenger_plan import ARMS as NEW, check as challenge
    from confirm import scores
    q5,z=scores(phase,d,challenge())
    require(keyset(q)==keyset(q5) and np.array_equal(x[:,:len(ALL)],z[:,:len(ALL)]),'P5 join')
    return q,np.column_stack([x,z[:,len(ALL):]]),COMBINED+NEW


def cases(mode,phase,ds,base,stamp):
    q,x,order=data(mode,phase,ds,base,stamp)
    for label,arms in menus(mode).items():
        require(len(arms)==len(set(arms)) and set(arms)<=set(order),'unknown physical arm')
        yield label,q,x[:,[order.index(a) for a in arms]]
    if mode!='original':
        return
    delta=np.zeros((len(x),len(FORMULA)))
    cat=np.array([s['category'] for s in q])
    for k in set(cat):
        stats=responses(ds,k)
        mu=stats.mean(0)
        delta[cat==k]=mu[[PROFILE.index(a) for a in FORMULA]]-mu[PROFILE.index('AP192')]
    actual=x[:,[order.index(a) for a in FORMULA]]
    yield 'means_only',q,x[:,[order.index('AP192')]]+delta
    yield 'means_removed',q,actual-delta


def run(mode,verify):
    base=install()
    stamp=check()
    start,cpu=time.time(),time.process_time()
    parents=[TAG]
    if mode=='full':
        sys.path.insert(0,str(limit.DIR.parent/'challengers'))
        from challenger_plan import tag as ctag
    for ds in DS:
        for phase in ('cal','test'):
            parents.append(original(phase,ds))
            if mode!='original':
                parents.append(extra(phase,ds))
            if mode=='full':
                parents.append(ctag(phase,ds))
    protocol=dict(archive=base,extension=stamp,scope=mode,
        receipts={k:hashfile(run_dir(k)/'accepted.json') for k in parents},
        sources={k:hashfile(limit.DIR/k) for k in ('analyze.py','limit.py','test_limit.py')},
        sets={k:list(v) for k,v in menus(mode).items()})
    name='selection-limits-'+mode
    folder=run_dir(name) if verify else allocate(name,[run_dir(n).name for n in parents],bounds=protocol)
    require(load(folder/'config.json')['scope']['bounds']==protocol,'changed limits')
    tables=defaultdict(list)
    for ds in DS:
        anchor={v['arm']:v for v in csv_rows(HERE/'results/quality.csv') if v['dataset']==ds}
        caps={a:int(float(anchor[a]['fp'])) for a in ('AP192','AnomalyDINO672','ST')}
        caps['AP192_plus9']=caps['AP192']+9
        cal,test=(cases(mode,p,ds,base,stamp) for p in ('cal','test'))
        for (label,cq,c),(other,tq,t) in zip(cal,test,strict=True):
            require(label==other,'same path set')
            summary,products,witness=limit.report(ds,label,c,t,cq,tq,caps)
            if label in anchor:
                for r in summary:
                    base_row=anchor[label]
                    require(abs(r['auroc_ceiling']-float(base_row['auroc']))<1.e-12
                            and bool(r['possible'])==(int(base_row['fp'])<=r['fp_cap']),
                            'singleton rank or threshold mismatch')
                    if r['possible']:
                        require(all(r[k]==int(base_row[k]) for k in ('fp','micro_tp','tp')),
                                'singleton count mismatch')
            for key,v in zip(('bounds','products','allocations'),(summary,products,witness)):
                tables[key].extend(v)
        print('measured',mode,ds,time.time(),flush=True)
    saved={k:checked_csv(limit.OUT/f'{mode}_{k}.csv',v,verify) for k,v in tables.items()}
    fixed(folder/'accepted.json',dict(protocol=protocol,tables=saved),verify)
    print('verified limits',name,folder.name,'wall',time.time()-start,'cpu',time.process_time()-cpu)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=('original','factor','full'))
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    require(os.environ['CUDA_VISIBLE_DEVICES']=='','CPU only')
    run(args.mode,args.verify)
