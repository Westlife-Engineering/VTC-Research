"""Assemble P3 tables. Flag exploratory peaks as post-selection examples."""
from collections import defaultdict
import os
import sys

import numpy as np
from analysis6 import checked_csv, keyed
from common6 import ALL, DS, require

import risk as r
from analysis import check, data, install, planned, read
from arm_summary import decompose, summarize
from policy_statistics import BASELINES
from cache_maps import open_column, ORDERS

EXAMPLES=('Z4_post_three_1_0_above','Z4_post_three_1_0_avg','Z5_post_three_1_0_above',
          'Z5_post_three_3_0_above','Z6_post_three_1_0_avg','Q26_raw_three_6_1_avg',
          'Z4_support6_minus','Z8_support6_avg')
ALT=('DET_cell_four_3_0','DET_cell_three_3_0','DET_cell_four_12_0','DET_cell_three_12_0',
     'DET_cell_three_6_0','DET_support6')
TRACED=r.PRIMARY+r.PRIOR+EXAMPLES
DETAILED=BASELINES+TRACED+tuple(p+a for p in ('ONLY_','REM_') for a in TRACED)+r.DIAG+ALT
LABELS={**dict.fromkeys(ALL,'archive'),**{a:v['group'] for a,v in r.ACTIVE.items()},
        **dict.fromkeys(r.DETECTORS,'visual_only'),**dict.fromkeys(r.ONLY,'offset_only'),
        **dict.fromkeys(r.REMOVED,'offset_removed')}
require(len(DETAILED)==len(set(DETAILED)) and set(DETAILED)<=set(LABELS),'detail list')


def retention(ds,q,ts,choices):
    from experiment import tag, run_dir, read_calibration
    cal=read_calibration(run_dir(tag('cal',ds))/'cuts.json')
    inp=open_column(ds,'test','order')
    ids=np.array([ORDERS.index(k) if k in ORDERS else -1 for k in ALL])
    base=ALL.index('AP192')
    chosen=ids[choices]
    require(chosen.min()>=0,'invalid selection')
    result=defaultdict(list)
    for i,row in enumerate(q):
        if not row.get('micro'):
            continue
        truth=np.zeros(576,dtype=np.float64)
        nn,w=row['target']
        truth[nn]=w
        mass=truth[inp[i]]
        discrete=(mass>0).sum(1)
        total=mass.sum(1)
        cuts=cal.cuts[row['category']]
        alarm=ts[i,len(ALL):len(ALL)+len(r.PATHS)]>np.array([cuts[a] for a in r.PATHS])
        reference=ts[i,base]>cuts['AP192']
        gain=alarm&(not reference)
        loss=(~alarm)&reference
        diff=total[chosen[i]]-total[ids[base]]
        full=discrete[chosen[i]]==len(nn)
        for k,v in dict(area=total[chosen[i]]/sum(w),gain=gain,loss=loss,hit=total[chosen[i]]>0,
                        all_cells=full,all_cells_missed=full&~alarm,gain_more=gain&(diff>0),
                        gain_less=gain&(diff<0),loss_more=loss&(diff>0),loss_less=loss&(diff<0)).items():
            result[k].append(v)
    aggregated={k:np.sum(v,axis=0) for k,v in result.items()}
    n=len(result['area'])
    return [dict(dataset=ds,arm=a,micro=n,**{k:(float(v[j]/n) if k=='area' else int(v[j]))
             for k,v in aggregated.items()}) for j,a in enumerate(r.PATHS)]


def dataset(ds,out):
    _,_,cc=data('cal',ds)
    tq,ts,tc=data('test',ds)
    rows,groups=summarize(ds,lambda k:read(ds,k),r.ACTIVE,np.vstack((cc,tc)),LABELS)
    require(tuple(x['arm'] for x in rows)==r.ARM_IDS,'quality order')
    q=keyed(rows,'arm')
    out['comparison'].extend(rows)
    out['families'].extend(groups)
    out['intervals'].extend(read(ds,'intervals'))
    out['planned'].extend(planned(ds))
    for key in ('by_product','thresholds','interpolation','transfers','gaps'):
        out[key].extend(row for row in read(ds,key) if row['arm'] in DETAILED)
    cov=retention(ds,tq,ts,tc)
    for row in cov:
        require(row['gain']==int(q[row['arm']]['AP192_micro_plus']) and
                row['loss']==int(q[row['arm']]['AP192_micro_minus']),'retention mismatch')
    out['coverage'].extend(cov)
    variants=dict(actual=r.PATHS,only=r.ONLY,removed=r.REMOVED)
    part=decompose(ds,tq,r.ARM_IDS,ts,tc,r.PATHS,variants=variants)
    for j,x in enumerate(part):
        for k,seq in variants.items():
            diff=float(q[seq[j]]['auroc'])-float(q['AP192']['auroc'])
            require(abs(x[k+'_within']+x[k+'_across']-diff)<1.e-12,'partition mismatch')
    out['partition'].extend(part)
    cat=np.array([row['category'] for row in tq])
    micro=np.array([bool(row.get('micro')) for row in tq])
    normal=np.array([not row['gold'] for row in tq])
    for name in TRACED:
        sel=tc[:,r.PATHS.index(name)]
        for c in np.unique(cat):
            for i in np.unique(sel[cat==c]):
                on=(sel==i)&(cat==c)
                out['choices'].append(dict(dataset=ds,category=c,arm=name,chosen=ALL[i],
                      test=int(on.sum()),micro=int((micro&on).sum()),normal=int((normal&on).sum())))
    print(ds,len(cov),len(rows),flush=True)


def publish(trial,verify):
    require(os.environ['CUDA_VISIBLE_DEVICES']=='','CPU only')
    install()
    stamp=check()
    out=defaultdict(list)
    out['inventory']=[dict(**v,focus=int(k in r.PRIMARY),prior=int(
        v['group']=='Q' and v['signal'] in ('align1','support6') and not v['scale']))
        for k,v in r.ACTIVE.items()]
    out['signals']=[dict(v,arm='DET_'+k,gate=int(k in r.SIGNALS),focus=int('DET_'+k in r.DIAG))
                    for k,v in r.DIRECT.items()]
    for ds in (('KSDD2',) if trial else DS):
        dataset(ds,out)
    require(check()==stamp,'protocol consistency')
    if not trial:
        for k,rows in out.items():
            print(k,checked_csv(r.OUT/(k+'.csv'),rows,verify),flush=True)


if __name__=='__main__':
    publish('--trial' in sys.argv,'--verify' in sys.argv)
