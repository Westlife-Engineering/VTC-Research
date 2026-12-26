"""Self-acceptance and the non-adaptive holdout lock. Decisions are derived from files."""
from __future__ import annotations
import argparse
from collections import Counter
from fractions import Fraction
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd

from .provenance import ROOT, HERE, ARMS, BASE, read, write, sha, checked, digest, stamp, new_id, capture
from .prepare import manifest
from .catalog import catalog, suite, timing_suite, invariants
from .dispatch import STAGES, META, TIMING_GPU, active, gate, verify_lock
from .statistics import FAMILIES, frozen_comparisons
from .validate import plans


def crosscheck(stage):
    path=STAGES/stage/'cross'
    rec=read(path/'cross.json')
    assert rec['stage']==stage
    if rec['status']=='accepted_parent_pending':
        assert stage!='P2a'
        return dict(status=rec['status'],receipt=sha(path/'cross.json'))
    assert rec['status']=='passed' and not rec['e002_issues'],rec.get('e002_issues')
    assert rec['score_files']=={m:sha(STAGES/stage/'scored'/m) for m in ['images.pkl','regions.pkl']}
    for k,v in rec['files'].items():
        checked(path/k,v)
    issues=rec['e001_issues']
    assert not any('conflict' in k or 'duplicate' in k for k in issues),issues
    return dict(receipt=sha(path/'cross.json'),
                **{k:rec[k] for k in ('status','expected_signal','image_pairs','joint_success',
                                     'spatial_pairs','region_pairs','model_status_counts','e001_issues')})


def check_timer(stage):
    by_group={}
    sessions={}
    jobs={}
    sampled=0
    for job in plans(stage,'timer'):
        p=active(job)
        done=read(p/'done.json')
        assert len(done['pids'])==1
        key=job['arm']+job['methods'][0][0]
        assert done['gpu']==TIMING_GPU[key]
        assert by_group.setdefault(key,done['uuid'])==done['uuid']
        g=done['uuid']
        session=done['session']
        if session not in sessions:
            snap=ROOT/'logs'/session
            log=snap/'gpu-processes.jsonl'
            sessions[session]=[json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
            assert read(snap/'start.json')['devices'][str(done['gpu'])]==g
        t=read(p/'launch.json')['time']['wall']
        until=t+done['time']['seconds']
        n=0
        for rec in sessions[session]:
            if t<=rec['at']<=until:
                assert 'error' not in rec
                apps=[int(parts[1]) for parts in (line.split(', ') for line in rec['pids'].splitlines()) if parts[0]==g]
                if apps!=done['pids']:
                    raise ValueError(f"Concurrent process at timing sample {rec['utc']} on {g} {apps}")
                n+=1
        sampled+=n
        jobs[job['task']]=sha(p/'done.json')
    return dict(jobs=jobs,devices=by_group,extra_process_checks=sampled)


def independent_rank(scored,summary):
    """Rebuild exact rational class and dataset weights from primary per-image outcomes."""
    timer=pd.read_csv(scored/'timing.csv').groupby(['arm','method']).ms.median().to_dict()
    r=pd.read_csv(summary/'rankings.csv')
    data=pd.read_pickle(scored/'images.pkl')
    u=data[(data.kind=='tiny')&(data.ref=='main')&(data.area==10)&(data.hot==1)&data.method.isin(BASE)].copy()
    weights={}
    for (arm,m),group in u.groupby(['arm','method']):
        count=group.groupby(['db','category','group']).size()
        groupcounts=count.groupby(level=[0,1]).size()
        classes=groupcounts.groupby(level=0).size()
        cover=Fraction(0)
        miss=Fraction(0)
        assert len(classes)==2
        for row in group.itertuples(index=False):
            n=row.regions
            num=round(row.coverage*n)
            assert abs(row.coverage-num/n)<1e-13 and row.miss in (0,1)
            divisor=int(count[row.db,row.category,row.group]*groupcounts[row.db,row.category]*classes[row.db]*2)
            cover+=Fraction(num,n*divisor)
            miss+=Fraction(int(row.miss),divisor)
        weights[arm,m]=(-cover,miss,timer[arm,m],m)
    assert len(weights)==len(r)==128 and not r.duplicated(['arm','method']).any()
    for row in r.itertuples(index=False):
        score,miss,ms,_=weights[row.arm,row.method]
        assert abs(float(score)+row.coverage)<1e-12 and abs(float(miss)-row.miss)<1e-12
    expected=[]
    for a in ARMS:
        for family,(methods,controls) in FAMILIES.items():
            key=lambda m:weights[a,m]
            top=sorted([m for m in BASE if m.startswith(family)],key=key)
            actual=r[(r.arm==a)&(r.family==family)].sort_values('rank').method.tolist()
            assert top==actual,(a,family,top,actual)
            expected.append((a,family,min(methods,key=key),min(controls,key=key)))
    return expected


def verify_scores(stage,lock):
    d=STAGES/stage
    scored=d/'scored'
    tables=d/'tables'
    score=read(scored/'score.json')
    assert score['phase']=='time' and score['stage']==stage and score['protocol']==digest(invariants())
    assert digest(read(META/'inputs.json'))==score['inputs']
    for k,v in score['files'].items():
        checked(scored/k,v)
    meta=read(META/'inputs.json')['stages'][stage]
    queries={uid for spec in meta.values() for uid in spec['queries']}
    n=len(queries)
    roster=pd.read_csv(scored/'roster.csv',dtype={'uid':str})
    assert set(roster.uid)==queries and len(roster)==n
    assert not roster.groupby('group').stratum.nunique().gt(1).any()
    assert (roster.pixels.gt(0)==roster.regions.gt(0)).all()
    class_table=pd.read_csv(tables/'class_metrics.csv')
    assert class_table.images_available.eq(class_table.images_expected).all()
    assert class_table.tiny_images_scored.eq(class_table.tiny_images_expected).all()
    assert class_table.tiny_regions_scored.eq(class_table.tiny_regions_expected).all()
    core=class_table[(class_table.area==10)&(class_table.hot==1)&
                     (class_table.method.str.match(r'^[QR]'))]
    assert core.ap.between(0,1).all() and core.iauroc.between(0,1).all()
    assert core.normal_images_calibrated.eq(core.normal_images_expected).all()
    assert core.tiny_images_calibrated.eq(core.tiny_images_expected).all()
    pixel=pd.read_csv(scored/'pixel.csv')
    assert len(core)==len(pixel)
    assert sum(pixel.images)==read(d/'quality-verified.json')['counts']['method_queries']
    evidence=read(d/'supplement/verified.json')
    for k,v in evidence['files'].items():
        checked(d/'supplement'/k,v)
    for k,v in evidence['inputs'].items():
        checked(scored/k,v)
    comparisons=pd.read_csv(tables/'main_comparisons.csv')
    assert len(comparisons)==8
    assert not comparisons.duplicated(['arm','family']).any()
    if stage!='P3':
        expected=independent_rank(scored,tables)
        assert expected==list(comparisons[['arm','family','candidate','opponent']].itertuples(index=False,name=None))
        if stage=='P2b':
            draft=read(tables/'candidate-lock.json')
            assert draft['m']==8
            frozen=frozen_comparisons(draft)
            assert expected==[(p['arm'],p['family'],p['candidate'],p['opponent']) for p in frozen]
            assert not any(c['status']!='eligible' for c in draft['slots'])
        else:
            assert comparisons.confirmation.eq('descriptive-development').all()
    else:
        assert not (tables/'rankings.csv').exists() and not (tables/'candidate-lock.json').exists()
        frozen=frozen_comparisons(lock)
        assert {(p['arm'],p['family'],p['candidate'],p['opponent']) for p in frozen}==set(
            comparisons[['arm','family','candidate','opponent']].itertuples(index=False,name=None))
        assert comparisons.fixed_roster_complete.all()
        assert comparisons.bonferroni_m.eq(lock['m']).all()
        # In mixed groups a stratum can lose all tiny images in a draw.
        # A homogeneous, complete roster must retain all 2,000 replicates.
        assert comparisons.coverage_bootstrap_valid.between(0,2000).all()
        if roster.groupby('group').kind.nunique().eq(1).all():
            assert comparisons.coverage_bootstrap_valid.eq(2000).all()
        assert comparisons.confirmation.eq('confirmed').equals(
            comparisons.coverage_simultaneous_low.gt(1e-12) & comparisons.miss_delta.le(1e-12) &
            comparisons.coverage_change_groups.ge(5))
    expected_timing=sum(len(s['timed'])*4*len(timing_suite(stage,a,lock)) for a in ARMS for s in meta.values())
    assert len(pd.read_csv(scored/'timing.csv'))==expected_timing
    return dict(queries=n,groups=roster.group.nunique(),tiny_images=int((roster.kind=='tiny').sum()),
                tiny_groups=roster[roster.kind=='tiny'].group.nunique(),tiny_regions=int(roster[roster.kind=='tiny'].regions.sum()),
                timing_repeats=expected_timing,scored_panels=len(core),ap_pixels=int(pixel.pixels.sum()),
                score=sha(scored/'score.json'),tables={p.name:sha(p) for p in tables.glob('*')},
                supplement=sha(d/'supplement/verified.json'))


def accept(stage):
    lock=gate(stage)
    d=STAGES/stage
    tested=read(d/'quality-verified.json')
    assert tested['stage']==stage and tested['protocol']==digest(invariants())
    assert sha(d/'thresholds.json')==tested['thresholds']
    for job in plans(stage,'quality'):
        checked(ROOT/'tasks'/job['task']/'accepted.json',tested['tasks'][job['task']])
    timing=check_timer(stage)
    metrics=verify_scores(stage,lock)
    cross=crosscheck(stage)
    rec=dict(stage=stage,status='passed',protocol=tested['protocol'],quality=sha(d/'quality-verified.json'),
             counts=tested['counts'],timing=timing,cross=cross,metrics=metrics,source=capture(new_id()),at=stamp())
    if (d/'accepted.json').exists():
        raise FileExistsError('A frozen decision exists. Use a separate post-acceptance audit.')
    write(d/'accepted.json',rec)
    print(stage,rec['status'],rec['counts'],metrics['timing_repeats'],cross['status'],flush=True)


def freeze():
    """Publish the candidate set and the confirmation support before loading any P3 RGB."""
    p=STAGES/'P2b'
    if (p/'freeze.json').exists():
        return verify_lock()
    assert not (META/'confirm-pixels.json').exists()
    previous=read(p/'accepted.json')
    assert previous['status']=='passed' and previous['protocol']==digest(invariants())
    draft=p/'tables/candidate-lock.json'
    checked(draft,previous['metrics']['tables'][draft.name])
    lock=read(draft)
    ids,cfg=manifest()
    assert digest(cfg)==digest(read(META/'inputs.json'))
    support={}
    seen={}
    cohorts={}
    for stage in ('P2b','P3'):
        cohort={u for s in cfg['stages'][stage].values() for u in s['queries']}
        cohorts[stage]={ids[u]['group'] for u in cohort}
        seen[stage]=dict(groups=len(cohorts[stage]),images=len(cohort),prior=dict(Counter(ids[u]['historical_exposure'] for u in cohort)))
    assert not cohorts['P2b'] & cohorts['P3']
    for c,s in cfg['stages']['P3'].items():
        assert len(s['cal'])>=19
        eligible=[ids[u] for u in s['queries'] if ids[u]['tiny']]
        support[c]=dict(db=s['db'],query_sha=digest(s['queries']),queries=len(s['queries']),
                        tiny_groups=len({r['group'] for r in eligible}),tiny_images=len(eligible),
                        primary_ref=s['refs']['ref'],calibration_ids=s['cal'],timing_ids=s['timed'])
    available=Counter(v['db'] for v in support.values() if v['tiny_groups'])
    assert all(available[db]>=2 for db in ('a2','real'))
    lock.update(confirmation_independence=True,
                definition='Disjoint E002 query groups. Prior E010/other exposure means this is not an external blind test.',
                split_history=seen,selection_evidence=previous['metrics']['tables']['rankings.csv'],
                group_overlap=0,confirmation_support=support,confirmation_manifest=cfg['dataset']['sha256']['confirmation.jsonl'],
                reference='first reserved E001 training normal, same effective tier',
                primary_area=10,primary_hot=1.,
                rules='No retuning. Stratified paired group bootstrap. Simultaneous lower bound > 0; complete miss delta <= 0. Gates per PLAN §5.',
                plan=cfg['plan'],time=stamp())
    assert len(frozen_comparisons(lock))==lock['m']
    lock['run_methods']={a:suite('P3',a,'main',lock) for a in ARMS}
    write(p/'candidate-lock.json',lock)
    rec=dict(stage='P2b',lock_sha=sha(p/'candidate-lock.json'),p2b=sha(p/'accepted.json'),
             protocol=digest(invariants()),confirmation_ids=digest(cfg['stages']['P3']),
             statistics=sha(HERE/'signalops/statistics.py'),at=stamp(),command=sys.argv,
             pipeline={k:sha(HERE/'signalops'/k) for k in
                       ['prepare.py','dispatch.py','validate.py','score.py','statistics.py','stage.py','supplement.py','worker.py']})
    write(p/'freeze.json',rec)
    assert verify_lock()==lock
    print('P3 locked',rec['lock_sha'],lock['run_methods'],flush=True)
    return lock


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('stage',choices=('P2a','P2b','P3','freeze'))
    args=a.parse_args()
    if args.stage=='freeze':
        freeze()
    else:
        accept(args.stage)
