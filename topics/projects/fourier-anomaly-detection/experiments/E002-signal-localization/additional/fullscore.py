"""Normalize the E001 label spelling at the full-development scorer boundary only."""
from __future__ import annotations
from contextlib import nullcontext
from pathlib import Path
import argparse
import fcntl
import importlib
import shutil
import sys
import pandas as pd
from signalops import statistics as st
from signalops.prepare import identities
from signalops.provenance import ROOT,HERE,sha,checked,read,write,digest,t0,elapsed,new_id
from expansion import score
from explore.runner import BASE

FROZEN = '408182cbd78c67895f235128154cac3985e5a464de53f8e46a2b640144e31cfe'
LABEL = {'normal':'normal','tiny':'tiny','other_anomaly':'other'}
SUITES = dict(frequency='explore',mechanism='mechanism',sifting='sifting',dispersion='dispersion',binding='binding')
ORIGINAL = score.image_info


def canonical_info(row,uid,gt,kinds):
    d = ORIGINAL(row,uid,gt,kinds)
    assert row['role']=='dev' and row['group_stratum']==d['stratum']
    d['stratum'] = LABEL[d['stratum']]
    return d


def independent_roster():
    baseline = st.load_roster(checked(BASE/'stages/P2b/scored/roster.csv',FROZEN))
    rows = identities()
    groups = {u:rows[u] for u in baseline.index}
    assert len(groups)==926 and all(r['role']=='dev' for r in groups.values())
    labels = pd.Series({u:r['group_stratum'] for u,r in groups.items()})
    assert set(labels)==set(LABEL)
    assert (labels.map(LABEL)==baseline.stratum).all()
    changed = labels.eq('other_anomaly')
    assert changed.sum()==179 and baseline.loc[changed,'group'].nunique()==40
    assert baseline.kind.value_counts().to_dict()==dict(tiny=388,normal=359,other=179)
    return baseline


def audit_existing(scored,baseline):
    before = read(scored/'score.json')
    for k,h in before['files'].items():
        checked(scored/k,h)
    roster = pd.read_csv(scored/'roster.csv').set_index('uid',verify_integrity=True).sort_index()
    assert (roster.stratum=='other_anomaly').sum()==179
    roster['stratum'] = roster.stratum.map(LABEL)
    pd.testing.assert_frame_equal(roster,baseline,check_dtype=False)
    return before


def compare(previous,current):
    for p in previous.iterdir():
        if p.name in ('score.json','roster.csv'):
            continue
        if p.name=='images.pkl':
            before = pd.read_pickle(p)
            after = pd.read_pickle(current/p.name)
            before['stratum'] = before.stratum.map(LABEL)
            pd.testing.assert_frame_equal(before,after,check_dtype=False,check_exact=True)
        else:
            checked(current/p.name,sha(p))


def normalize(study):
    start = t0()
    suite = importlib.import_module(SUITES[study]+'.runner')
    folder = ROOT/'stages'/study
    assert suite.STUDY==folder and not (ROOT/'stages/P3').exists()
    baseline = independent_roster()
    previous = ROOT/'audits/stratum-spelling'
    scored = folder/'scored'
    if scored.exists():
        assert study=='dispersion' and not previous.exists()
        assert not (folder/'tables/metrics.json').exists()
        audit_existing(scored,baseline)
        previous.mkdir()
        scored.rename(previous/'scored')
        if (folder/'tables').is_dir():
            (folder/'tables').rename(previous/'tables')
    context = nullcontext(suite) if study=='frequency' else suite.configured()
    with context as engine:
        original = engine.snapshot
        def snapshot(label):
            record = original(label)
            target = ROOT/'source'/label
            (target/'additional').mkdir(exist_ok=True)
            filename = 'additional/fullscore.py'
            shutil.copyfile(HERE/filename,target/filename)
            record['files'][filename] = sha(target/filename)
            record['source'] = digest(record['files'])
            write(target/'fingerprints.json',record['files'])
            return record
        try:
            assert score.image_info==ORIGINAL and engine.join is score
            score.image_info = canonical_info
            engine.snapshot = snapshot
            engine.score()
        finally:
            score.image_info = ORIGINAL
            engine.snapshot = original
    roster = st.load_roster(scored/'roster.csv')
    pd.testing.assert_frame_equal(roster,baseline,check_dtype=False,check_exact=True)
    data = pd.read_pickle(scored/'images.pkl')
    assert data.stratum.eq(data.uid.map(roster.stratum)).all()
    if previous.is_dir():
        compare(previous/'scored',scored)
    rec = dict(study=study,source=sha(__file__),map=LABEL,baseline=FROZEN,frames=179,groups=40,roster=sha(scored/'roster.csv'),
               input=sha(previous/'scored/score.json') if previous.is_dir() else None,
               score=sha(scored/'score.json'),cmd=sys.argv,execution=elapsed(start))
    write(folder/'strata-verified.json',rec)
    print('P2b roster verified',study,len(roster),'image rows',len(data),'replay',previous.is_dir())


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('study',choices=tuple(SUITES))
    args = parser.parse_args()
    with (ROOT/'score.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        normalize(args.study)
