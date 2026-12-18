"""Compare the whole already published population before choosing any extra axes."""
from collections import defaultdict
from itertools import combinations, groupby
import argparse
from pathlib import Path
import numpy as np
from verification.archived import install
from common6 import ALL, DS, HISTORY, STUDY, DIRECT, EXTERNAL, HERE, csv_rows, require, run_dir
from analysis6 import tabulate
from stage6 import load_scores
from statistics6 import read_calibration

LOCAL = Path(__file__).resolve().parent
ROOT = HERE/'results'
INDEX = {a:i for i,a in enumerate(ALL)}
METHODS = {r['id']:r['family'] if r['family'] != 'control' else r['id'] for r in STUDY}
METHODS.update({a:a for a in DIRECT+EXTERNAL})
POOLS = {
    'single_host_192':tuple(ALL[1:59]), 'parameter_46':tuple(ALL[13:59]),
    'single_host_including_full':tuple(ALL[:59]),
    'map_to_qwen':EXTERNAL, 'expert_scores':DIRECT, 'all':ALL,
}
REFS = ('ST','AN','AP192','D1_neighbors_10','D','AnomalyDINO672')


def source(name):
    return csv_rows(ROOT/(name+'.csv'))


def emit(name, rows, verify):
    data=tabulate(rows)
    dst=LOCAL/'results'/('initial_'+name+'.csv')
    if not verify and not dst.exists():
        with dst.open('xb') as out:
            out.write(data)
    require(dst.read_bytes()==data, 'unresolved differences in '+name)
    print('checked',name,len(rows))


def read(ds,stamp):
    samples,scores=load_scores('test-'+ds, stamp)
    config=read_calibration(run_dir('cal-'+ds)/'cuts.json')
    flags = scores > np.array([[config.cuts[s['category']][a] for a in ALL] for s in samples])
    cat=np.array([s['category'] for s in samples])
    micro=np.array([bool(s.get('micro',False)) for s in samples])
    positive=np.array([bool(s['gold']) for s in samples])
    by={x:flags[mask].astype(np.int64) for x,mask in
        [('micro',micro),('normal',~positive),('positive',positive)]}
    return by, {k:flags[micro & (cat==k)].sum(axis=0) for k in sorted(set(cat)) if (micro & (cat==k)).any()}


def group(pool):
    if pool in POOLS:
        return POOLS[pool]
    return tuple(a for a in ALL if METHODS[a]==pool)


def collect(ds,stamp):
    by,products=read(ds,stamp)
    counts={k:v.sum(axis=0) for k,v in by.items()}
    overlap={k:v.T@v for k,v in by.items()}
    q={r['arm']:r for r in source('quality') if r['dataset']==ds}
    robust={r['arm']:r for r in source('mechanisms/readout_stability') if r['dataset']==ds}
    cover={r['arm']:r for r in source('mechanisms/coverage') if r['dataset']==ds
           and r['subset']=='micro' and int(r['prefix']) in (192,576)}
    signal={r['arm']:r for r in source('mechanisms/localization_to_alarm') if r['dataset']==ds
            and r['subset']=='micro'}
    quality=np.array([[float(q[a][s]) for s in ('micro_tp','fp','auroc','ap','tp','micro_tp_at_05')]
                      for a in ALL])
    quality[:,1]*=-1
    hosts=np.array([INDEX[a] for a in POOLS['single_host_192']])
    per_arm=[]
    for i,a in enumerate(ALL):
        data=q[a]
        for subset,field in [('micro','micro_tp'),('normal','fp'),('positive','tp')]:
            require(int(data[field])==counts[subset][i],'bad reconstruction')
        row=dict(dataset=ds,arm=a,family=METHODS[a],scope=('direct' if a in DIRECT else 'external_map'
            if a in EXTERNAL else 'full' if a=='D' else 'single_host_192'))
        row.update({k:data[k] for k in ('micro_tp','fp','tp','auroc','ap','micro_tp_at_05','high_texture_fp')})
        if a in POOLS['single_host_192']:
            for width in (3,5):
                d=quality[hosts,:width]-quality[i,:width]
                dominators=hosts[(d>=0).all(1)&(d>0).any(1)]
                row['dominators_'+str(width)]=len(dominators)
                row['dominated_by_'+str(width)]='|'.join(ALL[j] for j in dominators)
        if a in cover:
            row.update({k:cover[a][k] for k in ('area','any_hit','all_cells','full_but_missed')})
        if a in signal:
            row['cell_auc']=signal[a]['cell_auroc']
        if a in robust:
            row.update({k:robust[a][k] for k in ('frozen_status','omit_pass','independent_pass')})
        for ref in REFS:
            j=INDEX[ref]
            deltas=[int(v[i]-v[j]) for v in products.values()]
            row[ref+'_product_pos']=sum(x>0 for x in deltas)
            row[ref+'_product_neg']=sum(x<0 for x in deltas)
            row[ref+'_omit_worst']=sum(deltas)-max(deltas)
            row[ref+'_gain']=int(counts['micro'][i]-overlap['micro'][i,j])
            row[ref+'_loss']=int(counts['micro'][j]-overlap['micro'][i,j])
            row[ref+'_removed_fp']=int(counts['normal'][j]-overlap['normal'][i,j])
            row[ref+'_added_fp']=int(counts['normal'][i]-overlap['normal'][i,j])
        per_arm.append(row)
    pairs=[]
    for (i,a),(j,b) in combinations(enumerate(ALL),2):
        row=dict(dataset=ds,left=a,right=b)
        for part in by:
            same=overlap[part][i,j]
            row.update({part+'_both':int(same),part+'_left':int(counts[part][i]-same),
                        part+'_right':int(counts[part][j]-same),
                        part+'_neither':int(len(by[part])-counts[part][i]-counts[part][j]+same)})
        pairs.append(row)
    families=[]
    for label in (*POOLS,*dict.fromkeys(METHODS.values())):
        arms=group(label)
        ids=[INDEX[x] for x in arms]
        row=dict(dataset=ds,group=label,arms='|'.join(arms),n=len(arms))
        for part,values in by.items():
            n=values[:,ids].sum(1)
            row.update({part+'_none':int((n==0).sum()),part+'_some':int(((n>0)&(n<len(arms))).sum()),
                        part+'_all':int((n==len(arms)).sum())})
        for field in ('micro_tp','fp','tp','auroc','ap','micro_tp_at_05'):
            values=[float(q[a][field]) for a in arms]
            row.update({field+'_min':min(values),field+'_median':float(np.median(values)),field+'_max':max(values)})
        for field in ('area','any_hit','all_cells','full_but_missed'):
            if set(arms)<=set(cover):
                values=[float(cover[a][field]) for a in arms]
                row.update({field+'_min':min(values),field+'_max':max(values)})
        for ref in REFS:
            j=INDEX[ref]
            new=by['micro'][:,ids]>by['micro'][:,j:j+1]
            lost=by['micro'][:,ids]<by['micro'][:,j:j+1]
            row[ref+'_rescued_by_any']=int(new.any(1).sum())
            row[ref+'_lost_by_any']=int(lost.any(1).sum())
            row[ref+'_rescued_by_all']=int(new.all(1).sum())
            row[ref+'_lost_by_all']=int(lost.all(1).sum())
        families.append(row)
    return per_arm,pairs,families


def main(verify):
    stamps=install()
    data=[collect(ds,stamps) for ds in DS]
    for key,items in zip(('landscape','pairs','families'),zip(*data),strict=True):
        emit(key,sum(items,[]),verify)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--verify', action='store_true')
    main(parser.parse_args().verify)
