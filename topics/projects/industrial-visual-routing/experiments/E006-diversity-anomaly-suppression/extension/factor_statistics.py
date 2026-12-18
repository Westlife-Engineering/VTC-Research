"""Separate statistics and raw-evidence passes for the 155 added E006 endpoints.

cal and test must have their own accepted receipts. This module creates only
derived records. Run one job per dataset and analysis kind, then --verify.
"""
import argparse
import os
from pathlib import Path
import sys
import time

import numpy as np

from analysis6 import checked_csv, keyed, tabulate
from common6 import (ALL, DS, HERE, allocate, csv_rows, digest, hashfile, keyset, load, put,
                     require, run_dir)
from contract6 import read_row
import contrasts
from design import ADDED, CELLS, COMBINED, DIR, NEW, PAIRS, REFS, RUN
import dev_contrasts
import extra_stats
from factor_maps import Localization
import factor_mechanism
from freeze import LOCK, check, install, original, tag
import readout6
import statistics6
from stages import load_scores, parent_index, parent_scores, read_index

KINDS=('statistics','mechanisms')
SOURCES=('factor_statistics.py','factor_maps.py','factor_mechanism.py','dev_contrasts.py',
         'adaptive/cache_maps.py','adaptive/normal_support.py')


def identity():
    return {k:hashfile(DIR/k) for k in SOURCES}


def name(ds,kind):
    require(kind in KINDS and ds in DS,'analysis scope')
    return 'factor-'+kind+'-'+ds


def provenance(ds):
    src={tag(p,ds):hashfile(run_dir(tag(p,ds))/'accepted.json') for p in ('cal','test')}
    c,t=(load(run_dir(k)/'accepted.json') for k in src)
    path=run_dir(tag('cal',ds))/'cuts.json'
    require(not path.stat().st_mode & 0o222 and hashfile(path)==c['cuts_sha256'] and
            t['first_job_created']>=c['sealed'] and c['calibration_sha256']==t['calibration_sha256'],
            'calibration/test ordering')
    return src


def read_table(ds,k,kind='statistics'):
    path=run_dir(name(ds,kind))
    meta=load(path/'accepted.json')
    item=meta['files'][k]
    target=path/(k+'.csv')
    require(meta['sources']==identity() and meta['parents']==provenance(ds) and
            meta['dataset']==ds and meta['kind']==kind and meta['run']==path.name and
            meta['experiment']==load(LOCK)['stamp'] and
            hashfile(target)==item['sha256'] and item['bytes']==target.stat().st_size,'evidence drift')
    rows=csv_rows(target)
    require(len(rows)==item['rows'] and all(r['dataset']==ds for r in rows),'length or dataset drift')
    return rows


def diagnostics(ds,q,scores,cuts):
    """Exact decomposition of changes in fixed-threshold alarms against three references."""
    cut=np.asarray([[cuts[s['category']][a] for a in COMBINED] for s in q])
    affected=(scores>cut-1e-6)!=(scores>cut+1e-6)
    pos=np.array([r['gold'] for r in q],bool)
    small=np.array([bool(r.get('micro')) for r in q])
    for subset,inc in (('micro',small),('positive',pos),('normal',~pos)):
        s,c,m=scores[inc],cut[inc],affected[inc]
        for a in ADDED:
            i=COMBINED.index(a)
            for ref in ('ST','AN','AP192'):
                j=COMBINED.index(ref)
                row=readout6._attribution(s[:,i],s[:,j],c[:,i],c[:,j],m[:,i],m[:,j],subset)
                require(row['score_term']+row['threshold_term']==row['alarm_delta'],'count balance')
                yield dict(dataset=ds,left=a,right=ref,subset=subset,n=len(s),**row)


def validate(ds,stats):
    nprod=len(stats['by_product'])//len(COMBINED)
    q=keyed(stats['quality'],'arm')
    parents=keyed([r for r in csv_rows(HERE/'results/quality.csv') if r['dataset']==ds],'arm')
    require(tuple(q)==COMBINED and tuple(parents)==ALL,'quality columns')
    for a,r in parents.items():
        for k in r.keys()-{'arm','dataset','category'}:
            require(abs(float(r[k])-q[a][k])<1.e-12,'parent '+str((ds,k,a)))
    require(len(stats['paired_intervals'])==len(PAIRS) and
            len(stats['product_paired_intervals'])==len(PAIRS)*nprod and
            len(stats['familywise_intervals'])==155*3*2 and
            len(stats['factor_effects'])==93*5 and len(stats['factor_background'])==927 and
            len(stats['transitions'])==3*len(PAIRS),'unexpected contrast count')
    pairs=keyed(stats['paired_intervals'],'left','right')
    require(set(pairs)==set(PAIRS),'unexpected pairs')
    for (a,b),r in pairs.items():
        for k in contrasts.METRICS:
            require(abs(q[a][k]-q[b][k]-r[k+'_delta'])<1.e-12,'paired estimate')
    for r in stats['familywise_intervals']:
        require(r['family_size']==465 and r['point']==pairs[r['left'],r['right']][r['metric']+'_delta'],
                'family size or direction')
    for r in stats['factor_effects']:
        require(r['order']==1 or r['family_size']==73,'interaction family')
    paired=keyed(stats['transitions'],'left','right','subset')
    for r in stats['factor_readout']:
        ref=paired[r['left'],r['right'],r['subset']]
        require(all(ref[k]==r[k] for k in ('rescued','lost','net_correct','alarm_delta')),'transition drift')
    if ds=='VisA':
        screen=[r for r in stats['screening'] if r['omitted']=='ALL']
        require(len(screen)==46+len(ADDED) and len([r for r in screen if
                r['arm'] in ALL and r['status']=='pass'])==5,'parent screen')


def statistics(ds,cq,cs,tq,ts,cuts):
    start=time.time()
    args=(ds,cq,cs,tq,ts,COMBINED,cuts)
    stats=extra_stats.analyze(*args,PAIRS)
    print('pair tables',ds,time.time()-start,len(stats['paired_intervals']),flush=True)
    stats.update(contrasts.summarize(*args,CELLS))
    print('cross effects',ds,time.time()-start,flush=True)
    # Additional descriptive D x A x weight effects, with suppression states
    # given equal weight. Rebuild from the frozen bootstrap and check the
    # point and marginal interval of every common first/second-order effect.
    cal,test=(statistics6._prepare(ds,p,q,x,COMBINED,None)
              for p,q,x in (('cal',cq,cs),('test',tq,ts)))
    used=tuple(CELLS[k] for k in contrasts.FACTOR_CELLS)
    est=contrasts._bootstrap(cal,test,used,cuts)
    more=dev_contrasts.tables({k:est[k] for k in contrasts.METRICS},ds,phase='test')
    lookup=keyed(more['effects'],'effect_id','metric')
    for r in stats['factor_effects']:
        alt=lookup[r['effect_id'],r['metric']]
        for k in (('point','low','high','joint_low','joint_high') if r['order']==2 else ('point','low','high')):
            require(abs(r[k]-alt[k])<1.e-12,'descriptive/frozen contrast drift')
    stats.update(factor_residual=more['residual'],factor_third=more['third'],
                 factor_readout=list(diagnostics(ds,tq,ts,cuts)))
    validate(ds,stats)
    return {k:v for k,v in stats.items() if v}


def mechanisms(ds,q,scores,cuts,stamp,base,phase='test'):
    sys.path.insert(0,str(DIR/'adaptive'))
    from cache_maps import open_column, ORDERS
    parent=parent_index(original(phase,ds),base)
    index=read_index(phase,ds,stamp)
    require(set(index)==set(parent)=={s['id'] for s in q},'row keys')
    maps=Localization(ds,q,open_column(ds,phase,'input'))
    def rows():
        for i,s in enumerate(q):
            r=read_row(index[s['id']])
            require(r['experiment']==stamp and r['parent_row']==parent[s['id']]['sha'],'row stamp')
            maps.update(r)
            yield r
            if (i+1)%200==0:
                print('checked raw rows',ds,i+1,time.time(),flush=True)
    old=(read_row(parent[s['id']]) for s in q)
    stats=factor_mechanism.analyze(ds,q,scores,cuts,rows(),open_column(ds,phase,'order'),ORDERS,parent_rows=old)
    stats.update(maps.tables(compare=phase=='test'))
    expected=len(q)
    checks=stats['factor_mechanism_audit'][0]
    require(checks['bound_new_scores']==expected*155 and checks['parent_rows_replayed']==expected
            and checks['original_coverage_checks']==expected*len(NEW),'mechanism checks')
    require(len(stats['factor_coverage'])==155*2*3 and len(stats['factor_selection_order'])==155*3*3,
            'prefix coverage')
    return stats


def run(ds,kind,verify):
    require(not os.environ['CUDA_VISIBLE_DEVICES'],'CPU only')
    start,cpu=time.time(),time.process_time()
    base=install()
    stamp=check()
    src=identity()
    parents=provenance(ds)
    cq,cs=load_scores('cal',ds,stamp)
    tq,ts=load_scores('test',ds,stamp)
    cal=statistics6.read_calibration(run_dir(tag('cal',ds))/'cuts.json')
    require(cal.arm_ids==COMBINED and cal.digest==load(run_dir(tag('cal',ds))/'accepted.json')['calibration_sha256'],
            'cutoff stamp')
    cfg=dict(experiment=stamp,dataset=ds,kind=kind,receipts=parents,sources=src,calibration=cal.digest)
    path=(run_dir(name(ds,kind)) if verify else
          allocate(name(ds,kind),[run_dir(k).name for k in parents],**cfg))
    require(load(path/'config.json')['scope']==cfg,'analysis config')
    result=(statistics(ds,cq,cs,tq,ts,cal.cuts) if kind=='statistics' else
            mechanisms(ds,tq,ts,cal.cuts,stamp,base))
    files={n:checked_csv(path/(n+'.csv'),v,verify) for n,v in result.items()}
    require(src==identity() and parents==provenance(ds) and check()==stamp,'source drift during analysis')
    meta=dict(run=path.name,experiment=stamp,dataset=ds,kind=kind,sources=src,parents=parents,files=files,
              keys=keyset(tq),configuration=hashfile(path/'config.json'),calibration=cal.digest)
    dest=path/'accepted.json'
    if not dest.exists() and not verify:
        put(dest,dict(**meta,start=start,end=time.time(),cpu_seconds=time.process_time()-cpu),pretty=True)
    require(all(load(dest)[k]==v for k,v in meta.items()),'derived evidence drift')
    print('verified',path.name,ds,kind,digest(meta),len(files),time.process_time()-cpu,time.time()-start,flush=True)


def trial():
    """No release writes. Exercise serialization on real dev rows and simulated extension scores."""
    base=install()
    stamp=check()
    q,x=load_scores('dev','KSDD2',stamp)
    cuts={'surface':dict.fromkeys(COMBINED,0.)}
    out=mechanisms('KSDD2',q,x,cuts,stamp,base,'dev')
    print('development interfaces only',out['factor_mechanism_audit'],flush=True)
    for rows in out.values():
        tabulate(rows)
    extra_stats.REPS=contrasts.REPS=9
    rng=np.random.default_rng(42)
    for ds in DS:
        def sample(phase):
            q,s=parent_scores(original(phase,ds),base)
            extra=s[:,np.arange(155)%len(ALL)]+rng.normal(size=(len(q),155))*.01
            return q,np.column_stack([s,extra])
        cq,cs=sample('cal')
        tq,ts=sample('test')
        cuts=extra_stats.calibrate(ds,cq,cs,COMBINED)
        raw=statistics(ds,cq,cs,tq,ts,cuts)
        print(ds,'simulated rows only',len(raw),sum(len(tabulate(x)) for x in raw.values()),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('what',choices=(*KINDS,'trial'))
    parser.add_argument('dataset',nargs='?',choices=DS)
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    require(os.environ['CUDA_VISIBLE_DEVICES']=='','CPU only')
    if args.what=='trial':
        trial()
    else:
        run(args.dataset,args.what,args.verify)
