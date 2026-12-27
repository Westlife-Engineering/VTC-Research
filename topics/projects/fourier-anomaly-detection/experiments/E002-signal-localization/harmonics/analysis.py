"""Re-use the original grouped estimands and audit phase and reference support after sealing."""
from __future__ import annotations

import fcntl

from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from expansion.interpret import contrasts,read_csv
from expansion.tables import summary
from redistribution import analysis as parent
from redistribution import runner as base
from redistribution.score import packet
from signalops import statistics as st
from signalops.provenance import ROOT,checked,elapsed,new_id,read,sha,t0,write
from .catalog import METHODS,PAIRS,PRIMARY,HELD
from .run import STUDY,parent_stage
from . import bridge


def features(name,d):
    if name=='K16Bis':
        assert d['pairs']==24*d['windows'] and d['operands']==2*d['pairs']
        out = {k:v for k,v in d.items() if k not in ('nearest_sha256', 'references','nominal_k',
               'windows','pairs','operands') and (k.endswith(('_mean','_mse','_fraction')) or k in
               ('match_max','match_p95','distinct_references'))}
        for block in ('matched','query'):
            for k in ('near_eps','valid_operands','valid_pairs','no_pair_windows'):
                den = 'windows' if k.endswith('windows') else 'pairs' if k.endswith('pairs') else 'operands'
                field = block+'_'+k
                out[field+'_rate'] = d[field]/d[den]
        for m,t in [('K16Bis','true'),('K16BisPermute','permute')]:
            for stage in ('','top_'):
                shift = 'top_'+t+'_xor_fraction' if stage else t+'_xor_fraction_mean'
                xor = d[m+'_'+shift] if stage else d[shift]
                common = d[m+'_top_'+t+'_common_fraction'] if stage else d[t+'_common_fraction_mean']
                rest = d[m+'_'+stage+'mse']-xor
                # Unit-modulus products may incur FP32 rounding. Keep the signed residual.
                assert -1e-5<=rest<=4*common+1e-5 and 0<=common+xor<=1+1e-12
                out[m+'_'+stage+'shared_mse_contribution'] = rest
        return out
    if name=='K16NearScale':
        out = {k:v for k,v in d.items() if k not in ('nearest_sha256','blocks','queries_exact',
               'scale_zero','both_zero','saturation','corr')}
        out['corr'] = d['corr'] if d['corr'] is not None else np.nan
        out['valid_corr'] = int(d['corr'] is not None)
        for k in ('queries_exact','scale_zero','both_zero','saturation'):
            out[k+'_rate'] = d[k]/d['blocks']
        out['shifted_delta_top'] = d['shifted_on_top']-d['shifted_mean']
        return out
    assert name in ('Harmonic','HarmonicWeight')
    return {k:v for k,v in d.items() if k not in ('harmonic_directions','harmonic_samples')}


def rollup(frame,fields):
    keys = ['arm','subset']
    assert not frame.duplicated([*keys,'uid']).any()
    assert all(np.isfinite(frame[k].dropna().to_numpy()).all() for k in fields)
    by_class = frame.groupby(keys+['db','category','group'])[fields].mean().groupby(
                                  keys+['db','category']).mean()
    assert by_class.drop(columns=["corr"],errors="ignore").notna().all().all()
    db = by_class.groupby(keys+['db']).mean()
    both = db.groupby(keys).mean()
    return pd.concat([by_class.reset_index(), db.reset_index().assign(category='all'),
                      both.reset_index().assign(db='equal-db',category='all')],ignore_index=True)


def support(jobs,cert,scope,roster,out):
    tables = {m:[] for m in (*HELD,'Harmonic','HarmonicWeight')}
    for job in jobs:
        op,c,a = job['op'],job['cat'],job['arm']
        if op not in tables:
            continue
        path,req,rows = packet(job,cert)
        n = len(req['support'])
        info = dict(arm=a,category=c,db=scope[c]['db'])
        def add(u,g,sets,d):
            values = features(op,d)
            for subset in sets:
                tables[op].append(dict(**info,uid=u,group=g,subset=subset,**values))
        for i,r in enumerate(rows):
            u = r['uid']
            if i<n:
                add(u,u,['cal'],r['meta']['diagnostics'])
            else:
                assert roster.at[u,'category']==c
                add(u,roster.at[u,'group'],['query',roster.at[u,'kind']],r['meta']['diagnostics'])
        if op in HELD:
            for r in read(path/'heldout.json'):
                add(r['uid'],r['uid'],['loo'],r['diagnostics'])
    lengths = {}
    for op,rows in tables.items():
        df = pd.DataFrame(rows)
        base = dict(query=926,cal=234,tiny=388,normal=359,other=179)
        if op in HELD:
            base.update(loo=112)
        assert df.groupby(['arm','subset']).size().to_dict()=={(a,k):n for k,n in base.items() for a in 'LMHN'}
        fields = list(df.columns.difference(['arm','category','db','uid','group','subset']))
        result = rollup(df,fields)
        result.to_csv(out/f'support_{op}.csv',index=False)
        lengths[op] = len(result)
    return lengths


def analyze():
    start = t0()
    with (ROOT/'score.lock').open('a') as lock, TemporaryDirectory(dir=STUDY) as directory:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert not (STUDY/'tables').exists()
        cert,timer = base.require('quality'),base.require('timer')
        source = base.snapshot(new_id())
        score = read(STUDY/'scored/score.json')
        assert cert['protocol']==timer['protocol']==score['protocol']
        assert sha(STUDY/'quality-accepted.json')==score['quality']
        timing = read_csv(checked(STUDY/'timing.csv',timer['files']['timing.csv']))
        assert timing.samples.eq(104).all() and timing.calls.eq(416).all()
        jobs,scope = base.plans('quality'),base.inputs()[0]
        tmp = Path(directory)
        (tmp/'scored').symlink_to((STUDY/'scored').resolve(),target_is_directory=True)
        images = summary(tmp,scope,parent.FAMILY,PAIRS,METHODS)
        out = tmp/'tables'
        pairs,focal = contrasts(out,PRIMARY)
        parent.strongest(read_csv(out/'macro_metrics.csv'),timing,pairs).to_csv(out/'strongest.csv',index=False)
        roster = st.load_roster(STUDY/'scored/roster.csv')
        lengths = support(jobs,cert,scope,roster,out)
        print('verified training, calibration and query diagnostics',lengths,flush=True)
        per_image,ranks = parent.diagnostics(images,STUDY,out,roster)
        audit = parent.replay(STUDY,out,roster,per_image,ranks)
        prior = bridge.compare(STUDY,parent_stage(),roster,out)
        print('paired prior K16 quality',prior,flush=True)
        files = {p.name:sha(p) for p in sorted(out.glob('*.csv'))}
        write(out/'metrics.json',dict(files=files,execution=elapsed(start),cmd=sys.argv,source=source,
              protocol=cert['protocol'],input=sha(STUDY/'scored/score.json'),timer=sha(STUDY/'timer-accepted.json'),
              quality=score['quality'],diagnostics=lengths,bootstrap=audit,prior=prior,pairs=len(pairs),focal=len(focal)))
        out.rename(STUDY/'tables')
        print('verified',len(files),'tables',audit,flush=True)
