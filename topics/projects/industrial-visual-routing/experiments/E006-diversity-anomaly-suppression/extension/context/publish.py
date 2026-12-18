"""Generate compact comparisons and audit the role of between-selector effects."""
from collections import defaultdict
import os
import sys

import numpy as np

from analysis6 import checked_csv, keyed
from common6 import (ALL, DS, csv_rows, hashfile, load, require, run_dir)
import routing as r
from context_stats import check, data, install, path, read, tag
from arm_summary import decompose, summarize
from policy_statistics import BASELINES

EXAMPLES=('S_align1_29_nearest','H_align1_29_extremes','H_support6_29_extremes',
          'S_align6_26_nearest','H_16x6_28_extremes','S_align1_30_nearest')
TRACED=tuple(dict.fromkeys((*r.PRIMARY,*(a for v in r.NEGATIVES for a in v),*EXAMPLES)))
DETAILED=BASELINES+TRACED+tuple(x+s for x in ('ONLY_','REM_') for s in TRACED)+r.DET
LABELS={**dict.fromkeys(ALL,'archive'),**{a:p['group'] for a,p in r.PROBES.items()},
        **dict.fromkeys(r.DET,'visual_only'),**dict.fromkeys(r.ONLY,'offset_only'),
        **dict.fromkeys(r.REMOVED,'offset_removed')}


def profile(ds,q,c,phase,out):
    meta=load(run_dir(tag(phase,ds))/'routing.json')
    key=np.array([x['category'] for x in q])
    y=np.array([bool(x['gold']) for x in q])
    m=np.array([bool(x.get('micro')) for x in q])
    for cat,row in ((x['product'],x) for x in meta['normal']):
        use=key==cat
        require(use.sum()==row['n'],'product sizes')
        if phase=='test':
            for rank,j in enumerate(np.argsort(row['w1'],kind='stable')):
                out['profiles'].append(dict(dataset=ds,category=cat,rank=rank+1,arm=row['candidates'][j],
                                        w1=row['w1'][j],mean=row['means'][j]))
        for a in TRACED:
            selected=c[:,r.ACTIVE.index(a)]
            for j in np.unique(selected[use]):
                used=use&(selected==j)
                out['choices'].append(dict(dataset=ds,category=cat,phase=phase,arm=a,selected=ALL[j],
                                       n=int(used.sum()),normal=int((used&~y).sum()),
                                       positive=int((used&y).sum()),micro=int((used&m).sum())))


def dataset(ds,out):
    rec=load(path(ds)/'accepted.json')
    require(rec['stamp']==check() and rec['seed']==42 and rec['repetitions']==2000 and
            rec['parents']=={tag(p,ds):hashfile(run_dir(tag(p,ds))/'accepted.json')
                             for p in ('cal','test')},'statistics receipt')
    def get(k):
        return read(ds,k)
    cq,_,cs,_=data('cal',ds)
    tq,ts,choices,_=data('test',ds)
    profile(ds,cq,cs,'cal',out)
    profile(ds,tq,choices,'test',out)
    rows,groups=summarize(ds,get,r.PROBES,np.vstack((cs,choices)),LABELS)
    require(tuple(x['arm'] for x in rows)==r.ARM_IDS,'column order')
    out['comparison'].extend(rows)
    out['families'].extend(groups)
    for key in ('intervals','planned','coverage'):
        out[key].extend(get(key))
    for key in ('by_product','thresholds','interpolation','transfers'):
        out[key].extend(x for x in get(key) if x['arm'] in DETAILED)
    out['pairs'].extend(x for x in get('gaps') if x['arm'] in DETAILED)
    options={'actual':r.ACTIVE,'only':r.ONLY,'removed':r.REMOVED}
    parts=decompose(ds,tq,r.ARM_IDS,ts,choices,r.ACTIVE,variants=options)
    metric=keyed(rows,'arm')
    auc=lambda a:float(metric[a]['auroc'])
    for i,row in enumerate(parts):
        for k,v in options.items():
            require(abs(row[k+'_within']+row[k+'_across']-auc(v[i])+auc('AP192'))<1.e-12,
                    'AUROC attribution')
    out['partition'].extend(parts)
    duplicates={x['arm']:x for x in csv_rows(r.DIR.parent/'adaptive/results/comparison.csv') if x['dataset']==ds}
    for a in ('8x6','16x6','24x6','joint6'):
        require(all(duplicates['DIRECT_'+a][k]==metric['VIS_'+a][k] for k in
                ('micro_tp','fp','tp','auroc','ap')),'repeated measurements')
    print(ds,groups[-1],flush=True)


def run(verify,trial=False):
    require(os.environ['CUDA_VISIBLE_DEVICES']=='','CPU only')
    install()
    stamp=check()
    out=defaultdict(list)
    out['inventory']=[dict(**row,focus=int(a in r.PRIMARY),duplicate_p1=int(
        row['group']=='hard' and row['trigger']=='16x6' and row['level32'] in (24,28,32)))
        for a,row in r.PROBES.items()]
    for ds in (('KSDD2',) if trial else DS):
        dataset(ds,out)
    require(stamp==check(),'protocol drift')
    if not trial:
        for k,v in out.items():
            print(k,checked_csv(r.OUT/(k+'.csv'),v,verify),flush=True)


if __name__=='__main__':
    run('--verify' in sys.argv,'--trial' in sys.argv)
