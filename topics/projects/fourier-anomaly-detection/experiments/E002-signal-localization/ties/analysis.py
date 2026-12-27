"""Separate paired uncertainty, tie sensitivity, optimal-score bounds and geometry."""
from __future__ import annotations

import pandas as pd
import numpy as np

from additional import resample
from harmonics.bridge import paired
from redistribution.recheck import keyed,rows,flag,close
from signalops.provenance import ARMS, read, checked, sha
from signalops.statistics import EPSILON as EPS
from .run import PUBLIC
from . import peak

KEY = ['arm','method']
METRICS = ['expected','miss_expected','gated_expected']
FIELDS = [*METRICS,'coverage','miss','gated_coverage','alternate','lo','hi','miss_lo','miss_hi',
          'joint','joint_lo','joint_hi','cap']
RAW = ['domains','geometry_gap','objective_gap','ordering_gap','joint_domains','gained','lost','changed_domains']


def summaries(data,roster):
    labeled = data.join(roster[['db','category','group']],on='uid',validate='many_to_one')
    tiny = labeled[labeled.domains.notna()].copy()
    tiny['gated_expected'] = tiny.expected*tiny.opened
    tiny['gated_coverage'] = tiny.coverage*tiny.opened
    assert np.isfinite(tiny[FIELDS].to_numpy()).all()
    cls = [*KEY,'db','category']
    local = tiny.groupby(cls+['group'])[FIELDS].mean().groupby(level=cls).mean()
    means = local.groupby(level=KEY+['db']).mean().groupby(level=KEY).mean()
    raw = tiny.groupby(KEY)[RAW].sum().astype(np.int64)
    assert raw.domains.eq(784).all() and raw.geometry_gap.nunique()==1
    summary = means.join(raw)
    levels = local.join(tiny.groupby(cls)[RAW].sum().astype(np.int64))
    for prefix,df in [('',labeled),('tiny_',tiny)]:
        info = df.assign(tied=df.ordered.gt(1),multiple=df.unordered.gt(1),
                         joint_multiple=df.joint_pairs.gt(1))
        count = info.groupby(KEY)[['tied','multiple','joint_multiple','same','swapped','different']].sum()
        summary = summary.join(count.add_prefix(prefix))
    sensitive = tiny.assign(coverage_varies=tiny.lo.ne(tiny.hi),miss_varies=tiny.miss_lo.ne(tiny.miss_hi),
                            joint_varies=tiny.joint_lo.ne(tiny.joint_hi))
    summary = summary.join(sensitive.groupby(KEY)[['coverage_varies','miss_varies','joint_varies']].sum())
    assert len(summary) in (200,216) and len(levels)==len(summary)*7
    return tiny,summary,levels


def compare(tiny,roster,comparisons):
    plan = resample.design(roster,'tiny')
    records,errors = [],[]
    for a in ARMS:
        data = tiny.loc[tiny.arm.eq(a)]
        todo = [(m,c) for arm,m,c,_ in comparisons if arm==a]
        for k in METRICS:
            frame = data.pivot(index='uid',columns='method',values=k).reindex(roster.index)
            batch = [dict(arm=a,method=m,control=c,metric=k,
                          **paired(roster,frame[m],frame[c],plan[0])) for m,c in todo]
            errors.append(resample.compare(data,roster,pd.DataFrame(batch),plan))
            records.extend(batch)
    assert max(errors)<3.e-12
    return pd.DataFrame(records),max(errors)


def preexisting():
    original,tests,decisions = {},{},{}
    for loc in PUBLIC:
        for p,entry in keyed(rows(loc/'main.csv')).items():
            if entry['role']!='geometry':
                original.setdefault(p,entry)
        decisions.update(keyed(rows(loc/'decision.csv')))
        tests.update(keyed(rows(loc/'contrasts.csv'),(*KEY,'control')))
    tests.update(keyed(rows(PUBLIC[1]/'tables/prior_comparisons.csv.gz'),(*KEY,'control')))
    return original,tests,decisions


def original_check(summary):
    original,tests,decisions = preexisting()
    assert set(original)==set(summary.index)
    for k,r in summary.iterrows():
        for name in ('coverage','miss','gated_coverage'):
            close(r[name],original[k][name])
    for row in rows(PUBLIC[0]/'readout-moves.csv'):
        r = summary.loc[(row['arm'],row['method'])]
        if row['rule']=='alternate':
            assert int(row['changed'])==r.different+r.swapped and int(row['ties'])==r.tied
            assert int(row['tiny_changed'])==r.tiny_different+r.tiny_swapped
            assert r.gained==int(row['gained']) and r.lost==int(row['lost'])
        else:
            assert r.joint_domains==int(row['gained'])+int(row['kept'])
    for row in rows(PUBLIC[0]/'readout-effects.csv'):
        if row['metric']=='coverage':
            close(summary.at[(row['arm'],row['method']),row['rule']],row['candidate_mean'])
    return original,tests,decisions


def decisions(summary,levels,results,comparisons):
    original,tests,old_decisions = original_check(summary)
    paired = results.set_index(KEY+['control','metric'],verify_integrity=True)
    rows_out = []
    for a,m,c,part in comparisons:
        p = (a,m,c)
        u,v = summary.loc[(a,m),:],summary.loc[(a,c),:]
        base,alt = original[a,m],original[a,c]
        diff = paired.loc[(*p,'expected')].to_dict()
        close(diff['delta'],u.expected-v.expected)
        for name in METRICS[1:]:
            diff[name] = paired.at[(*p,name),'delta']
        observed = u.coverage-v.coverage
        low,high = u.lo-v.hi,u.hi-v.lo
        assert low-EPS<=observed<=high+EPS and low-EPS<=diff['delta']<=high+EPS
        omission = levels.loc[(a,m),:].expected-levels.loc[(a,c),:].expected
        for omit in ('fabric','sheet_metal','vial'):
            change = omission.drop(omit,level='category').groupby(level='db').mean().mean()
            if omit=='vial':
                close(change,diff['without_vial'])
            else:
                diff['without_'+omit] = change
        diff.update(gated_actual=float(base['gated_actual'])-float(alt['gated_actual']),
                    false_open=float(base['false_open'])-float(alt['false_open']))
        if part!='diagnostic':
            b = tests[p]
            close(observed,b['delta'])
            for k in ('gated_actual','false_open'):
                close(diff[k],b[k])
                diff[k]=float(b[k])
            diff['fixed_before'] = flag(b['fixed_support'])
            diff['gated_before'] = flag(b['gated_support'])
            diff['fixed_expected'] = bool(diff['status']=='eligible' and diff['ci_low']>0 and diff['change_groups']>=5
                and min(diff[k] for k in ('a2','real','without_vial'))>EPS and diff['miss_expected']<=EPS)
            diff['gated_expected_pass'] = (diff['fixed_expected'] and diff['gated_expected']>EPS and
                                          diff['gated_actual']<=EPS and diff['false_open']<=.02+EPS)
        rows_out.append(dict(arm=a,method=m,control=c,part=part,observed=observed,
                             alternate=u.alternate-v.alternate,outer_low=low,outer_high=high,**diff))
    table = pd.DataFrame(rows_out)
    decisions = []
    for (a,m),r in old_decisions.items():
        block = table[table.arm.eq(a)&table.method.eq(m)&table.part.isin(['specified','best'])]
        assert int(r['n_controls'])==block.part.eq('specified').sum() and r['control'] in set(block.control)
        row = dict(arm=a,method=m,comparisons=len(block),opponent=r['control'])
        for key,field in [('fixed','fixed_expected'),('gated','gated_expected_pass')]:
            row[key+'_before'] = flag(r[key+'_passed'])
            assert row[key+'_before']==block[key+'_before'].all()
            row[key+'_expected'] = bool(block[field].all())
        decisions.append(row)
    assert len(decisions)==24
    return table,pd.DataFrame(decisions)


def analyze(scored,out,comparisons):
    receipt = read(scored/'receipt.json')
    def load(k):
        name = k+'.pkl'
        return pd.read_pickle(checked(scored/name,receipt['files'][name]))
    roster = load('roster')
    tiny,summary,levels = summaries(load('images'),roster)
    extra,peak_error = peak.evaluate(tiny,summary,levels,roster)
    assert len(extra['peak'])==24 and len(extra['peak_effects'])==16
    summary = summary.drop(list(peak.METHODS),level='method')
    levels = levels.drop(list(peak.METHODS),level='method')
    tiny = tiny[~tiny.method.isin(peak.METHODS)]
    pairs,error = compare(tiny,roster,comparisons)
    table,decision = decisions(summary,levels,pairs,comparisons)
    results = dict(main=summary.reset_index(),classes=levels.reset_index(),paired=pairs,contrasts=table,
                   decision=decision,**extra)
    for f,data in results.items():
        data.to_csv(out/(f+'.csv'),index=False)
    return dict(rows={k:len(v) for k,v in results.items()},bootstrap_error=error,peak_error=peak_error,draws=2000,
                fixed_changed=int((decision.fixed_before!=decision.fixed_expected).sum()),
                gated_changed=int((decision.gated_before!=decision.gated_expected).sum()),
                score=sha(scored/'receipt.json'),files={p.name:sha(p) for p in out.glob('*.csv')})
