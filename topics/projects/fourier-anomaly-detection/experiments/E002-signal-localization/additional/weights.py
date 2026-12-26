"""Audit image vs group weighting in the legacy cross summaries. No reruns or refits."""
from __future__ import annotations
from pathlib import Path
import tempfile
import sys

import pandas as pd
import numpy as np

from signalops.provenance import ROOT,HERE,sha,read,write,checked,new_id,elapsed,t0
from postmap.prepare import BASE,ANCHOR,archive
from postmap.late import closure,CROSS
from .export import compress

MAIN = ['comparison','db','category','arm','method','ref','model_scale','model_role']
TRANS = ['db','category','method','ref','low','high','transition']
QUANTITIES = ['score','threshold','signal_margin','model_score','model_threshold','model_margin']
EPS = 1e-12


def panel(source,name,keys,raw,mapping,coverage):
    base = pd.read_csv(source/(name+'.csv'),float_precision='round_trip').set_index(keys,verify_integrity=True)
    assert not raw.duplicated(keys+['uid']).any()
    assert set(raw.groupby(keys).groups)<=set(base.index)
    by = raw.groupby(keys,observed=True)
    assert by.size().reindex(base.index,fill_value=0).equals(base.images)
    assert by.group.nunique().reindex(base.index,fill_value=0).equals(base.groups)
    fields = {**mapping,**coverage}
    within = raw.groupby(keys+['group'],observed=True)[list(fields)].mean()
    grouped = within.groupby(level=keys).mean().reindex(base.index)
    ordinary = by[list(fields)].mean().reindex(base.index)
    different = pd.Series(False,index=base.index)
    parsed = base[['images','groups']].copy()
    for field,title in fields.items():
        expected = grouped if field in coverage else ordinary
        np.testing.assert_allclose(base[title],expected[field],rtol=0,atol=1e-12,equal_nan=True)
        if field in coverage:
            parsed[title+'_group'] = grouped[field]
        else:
            different |= (grouped[field]-ordinary[field]).abs().gt(EPS)
            parsed[title+'_image'] = ordinary[field]
            parsed[title+'_group'] = grouped[field]
    parsed['different'] = different
    if name=='transitions':
        for lab,case in [('up',within.coverage_delta.gt(EPS)),('down',within.coverage_delta.lt(-EPS))]:
            parsed['groups_'+lab] = case.groupby(level=keys).sum().reindex(base.index,fill_value=0)
        parsed['changed'] = parsed.groups_up+parsed.groups_down
        parsed['tied'] = parsed.groups-parsed.changed
        assert parsed.tied.ge(0).all()
        weak = parsed.changed.lt(5)
    else:
        weak = parsed.groups.lt(5)
    # Only counts on weak rows. Preserve original full-precision aggregates separately.
    for label in parsed.filter(regex='_(image|group)$'):
        parsed.loc[weak,label] = np.nan
    parsed['support'] = np.select([parsed.images.eq(0),weak],['empty','counts-only'],default='descriptive')
    parsed.loc[weak,'different'] = pd.NA
    return parsed.reset_index(),dict(strata=len(parsed),nonempty=int(parsed.images.gt(0).sum()),
             changed_weighting_rows=int(different.sum()),counts_only_nonempty=int((weak&parsed.images.gt(0)).sum()))


def weights(source):
    image = pd.read_pickle(source/'images.pkl')
    image = image.loc[image.joint_success].copy()
    assert not image.duplicated(MAIN+['uid']).any()
    transition = pd.read_pickle(source/'transitions_detail.pkl')
    t = {q+'_'+side:q+'_'+side+'_mean' for q in QUANTITIES for side in ('low','high')}
    tables = dict(transitions=panel(source,'transitions',TRANS,transition,t,
                  dict(coverage_low='low_half_coverage',coverage_high='high_half_coverage',coverage_delta='coverage_delta')))
    d = image[image.kind.eq('tiny')].copy()
    d['model_detection'] = d.model_opened.map({0:'missed',1:'detected'}).fillna('missing_model_threshold')
    fields = dict(score='signal_score_mean',signal_margin='signal_margin_mean',
                  model_score='model_score_mean',model_margin='model_margin_mean')
    name = 'tiny_by_model_detection'
    tables[name] = panel(source,name,MAIN+['model_detection'],d,fields,dict(coverage='signal_half_coverage'))
    tied = pd.concat([image.assign(endpoint='all_abnormal'),
                      image[image.kind.isin(['normal','tiny'])].assign(endpoint='tiny')],ignore_index=True)
    tables['thresholds'] = panel(source,'thresholds',MAIN+['endpoint'],tied,{q:q+'_mean' for q in QUANTITIES},{})
    return tables


def run():
    start = t0()
    assert ROOT.name=='20261226T022939Z-gpu41-35025f47a61042f78579df466355ae7f'
    frozen = closure()
    material = archive()
    records,counts = {},{}
    location = ROOT/'audits/weights'/new_id()
    location.mkdir(parents=True)
    target = HERE/'results/cross-weights'
    with tempfile.TemporaryDirectory(dir=target.parent,prefix='.weights-') as tmp:
        out = Path(tmp)/'cross-weights'
        # Each stage has independent strata and only the original paired IDs.
        for stage,source in [('P2a',BASE/'stages/P2a/cross'),('P2b',BASE/'stages/P2b/cross-late'),('P3',CROSS)]:
            rec = source/'cross.json'
            if stage!='P3':
                checked(rec,material[rec.relative_to(BASE).as_posix()])
            meta = read(rec)
            assert meta['stage']==stage and meta['status']=='passed'
            assert stage!='P3' or meta==frozen
            for path,value in meta['files'].items():
                checked(source/path,value)
            records[stage]=dict(source=str(rec),sha256=sha(rec))
            counts[stage]={}
            for name,(table,stats) in weights(source).items():
                path = location/(stage+'-'+name+'.csv')
                table.to_csv(path,index=False,float_format='%.13g')
                compress(path,out)
                counts[stage][name]=stats
            print(stage,counts[stage],flush=True)
        files = {p.name:sha(p) for p in sorted(out.iterdir())}
        evidence = dict(run=ROOT.name,base=BASE.name,anchor=ANCHOR,source=sha(HERE/'additional/weights.py'),
                        records=records,counts=counts,published=files)
        write(out/'evidence.json',evidence)
        if target.exists():
            assert {p.name for p in target.iterdir()}==set(files)|{'evidence.json'}
            for p in out.iterdir():
                checked(target/p.name,sha(p))
        else:
            out.rename(target)
    write(location/'receipt.json',dict(**evidence,export=sha(target/'evidence.json'),status='passed',
                                      cmd=sys.argv,execution=elapsed(start)))
    print('verified cross weighting',location,flush=True)


if __name__=='__main__':
    run()
