"""Verify the two orthogonal substitutions and audit the scalar readout independently."""
from __future__ import annotations
from collections import Counter
import sys

import numpy as np
import pandas as pd

from signalops.audit import resample
from signalops.dispatch import active
from signalops.pixels import sealed_predictions
from signalops.provenance import ARMS,read,write,checked,sha,new_id,t0,elapsed
from expansion.tables import summary
from expansion.interpret import contrasts,read_csv
from .catalog import LOCATION,SWAPS,METHODS,PAIRS,PRIMARY
from .runner import STUDY,BASE,OBS,configured,inputs,snapshot
from .rank import rank_tables

PIXEL = 'aa5f6cb616641918da403990f8b34e0a7cca70e053420c419ede0a3ce5760383'
EPS = 1e-12


def inversions(pairs):
    for x,y in pairs:
        assert y==(1/(1+x) if x>0 else 0)
    ordered = sorted({(x,y) for x,y in pairs if x>0})
    assert all(u[0]<v[0] and u[1]>v[1] for u,v in zip(ordered,ordered[1:]))
    return len(ordered)


def check_maps(jobs,out):
    counters = Counter()
    results = []
    for j in jobs:
        req,preds = sealed_predictions(active(j))
        assert req['methods']==LOCATION+SWAPS and not req['reference']
        scores = []
        for pred in preds:
            diag = pred['meta']['diagnostics']
            if 'scores' in pred:
                r = pred['scores']
                counters['calibration'] += 1
            else:
                m = pred['methods']
                old = m['Q11']
                for method in LOCATION:
                    for field in ('locator_top','map_sha256','empty','windows'):
                        assert old[field]==m[method][field]
                counters['query'] += 1
                r = {k:v['score'] for k,v in m.items()}
                assert old['locator_top']==r['Q11']
                for name in ['Q11',*SWAPS]:
                    counters[name+'_flat_native'] += int(m[name]['empty'])
            assert r['Q11']==diag['d_phi_top'] and r['PhiMeanTop']==diag['d_phi_mean_top']
            assert all(r[k]==r['PhiD'] for k in SWAPS)
            for p,name in [('phi','PhiD'),('lap','LapD'),('raw','RawD')]:
                key = f'd_{p}_'
                assert r[name]==diag[key+'dispersion'] and 0<=r[name]<=1
                if diag[key+'zero']:
                    assert r[name]==0
                else:
                    expected = diag[key+'unit_mean']**2/diag[key+'unit_second']
                    assert abs(expected-r[name])<2e-6
            scores.append(r)
        a,b = [inversions([(r[m],r[n]) for r in scores]) for m,n in
                    [('Q11','PhiNegTop'),('PhiD','PhiNegD')]]
        for kind,part in [('cal',preds[:len(req['support'])]),('query',preds[len(req['support']):])]:
            d = pd.DataFrame([r['meta']['diagnostics'] for r in part])
            rec = dict(arm=j['arm'],category=j['cat'],role=kind,images=len(part),
                       unique_nonzero_top_total=a,unique_nonzero_d_total=b)
            for p in ['phi','raw','lap','q19']:
                for name in ['constant','zero']:
                    rec[p+'_'+name] = d[f'd_{p}_{name}'].sum()
            results.append(rec)
    assert counters['calibration']==234*4 and counters['query']==926*4
    pd.DataFrame(results).to_csv(out/'sources.csv',index=False)
    return dict(counters)


def check_windows(images):
    cols = ['x1','y1','x2','y2','side','window1','window2','ties1','ties2',
            'empty','coverage','miss','first','weighted','actual']
    p = images.set_index(['method','arm','uid'],verify_integrity=True).sort_index()
    for m in LOCATION:
        pd.testing.assert_frame_equal(p.loc['Q11',cols],p.loc[m,cols],check_exact=True)
    for m in SWAPS:
        a = ['score','threshold','opened']
        pd.testing.assert_frame_equal(p.loc['PhiD',a],p.loc[m,a],check_exact=True)
    def px(path,m):
        d = read_csv(path)
        keys = ['arm','db','category']
        return d[d.method.eq(m)&d.ref.eq('main')].set_index(keys,verify_integrity=True)[
                    ['images','pixels','positive','ap']].sort_index()
    current = STUDY/'scored/pixel.csv'
    parent = checked(BASE/'stages/P2b/scored/pixel.csv',PIXEL)
    reference = px(parent,'Q11')
    for m in LOCATION:
        pd.testing.assert_frame_equal(px(current,m),reference,check_exact=True,check_dtype=False)
    pd.testing.assert_frame_equal(px(current,'PhiDLocQ19'),px(parent,'Q19'),check_exact=True,check_dtype=False)
    return len(reference)*(len(LOCATION)+1)


def robust(r):
    return bool(r['status']=='eligible' and r['change_groups']>=5 and r['ci_low']>0
             and min(r[k] for k in ('a2','real','without_vial','rank_change','rank_change_without_vial'))>EPS
             and r['gated_actual']<=EPS and r['false_open']<=.02+EPS)


def light_checks(lights,method,control,arm):
    values = lights[lights.arm.eq(arm)].pivot(index=['category','light','paired_light'],
                       columns='method',values='coverage_rank')
    delta = (values[method]-values[control]).dropna().to_dict()
    contrasts = [x*delta[c,other,l] for (c,l,other),x in delta.items()
                 if l=='standard' and (c,other,l) in delta]
    return len(contrasts),sum(v<-(EPS**2) for v in contrasts)


def inspect(images,paired,ranks,out):
    macro = ranks['rank_macro']
    box = macro[macro.db.eq('equal-db')].set_index(['arm','method','scope'],verify_integrity=True).coverage_rank
    old = read_csv(OBS/'rank_macro.csv')
    expect = old[old.db.eq('equal-db') & old.method.eq('Q11')].set_index(['arm','method','scope'])
    np.testing.assert_allclose(box.loc[expect.index],expect.coverage_rank,atol=1e-12,rtol=0)
    gate = read_csv(out/'paired.csv')
    gate = gate[(gate.area==10)&gate.metric.eq('gated_coverage')].set_index(['arm','method','control'],verify_integrity=True)
    records = []
    for arm in ARMS:
        a = images[images.arm.eq(arm)].copy()
        a['value'] = a.coverage*a.opened
        y = a.pivot(index='uid',columns='method',values='value')
        roster = a.drop_duplicates('uid').set_index('uid')[['db','category','group','kind','stratum']].sort_index()
        assert y.index.equals(roster.index)
        for method,control in PAIRS:
            index = (arm,method,control)
            r,g = paired.loc[index],gate.loc[index]
            roster['effect'] = (y[method]-y[control]).where(roster.kind.eq('tiny'))
            mean,n,valid,percent = resample(roster,'effect')
            assert n==g.change_groups and valid==g.bootstrap_valid==2000
            assert abs(r.gated_coverage-g.delta)<EPS and abs(mean()-g.delta)<EPS
            if g.status=='eligible':
                np.testing.assert_allclose([percent(.025),percent(.975)],[g.ci_low,g.ci_high],rtol=0,atol=EPS)
            else:
                assert pd.isna(g.ci_low) and pd.isna(g.ci_high)
            def diff(scope):
                return box[arm,method,scope]-box[arm,control,scope]
            usable,flips = light_checks(ranks['rank_lights'],method,control,arm)
            rec = dict(arm=arm,method=method,control=control,readout=method in LOCATION and control in LOCATION,
                   candidate=g.candidate_mean,opponent=g.opponent_mean,delta=g.delta,ci_low=g.ci_low,ci_high=g.ci_high,
                   status=g.status,change_groups=n,group_increased=g.group_increased,group_decreased=g.group_decreased,
                   group_tied=g.group_tied,a2=r.a2_gated,real=r.real_gated,without_vial=mean(('a2','vial')),
                   gated_actual=r.gated_actual,false_open=r.false_open,rank_change=diff('full'),
                   rank_change_without_vial=diff('without_vial'),light_comparisons=usable,rank_reversals=flips)
            rec['readout_supported'] = rec['readout'] and robust(rec)
            records.append(rec)
    data = pd.DataFrame(records)
    data.to_csv(out/'gates.csv',index=False)
    selected = data[data.method.eq('PhiD')]
    by = selected.groupby('arm').agg(controls=('control','size'),passed=('readout_supported','sum'),
                      all_supported=('readout_supported','all'),min_delta=('delta','min'),
                      min_without_vial=('without_vial','min'),max_area=('gated_actual','max'),
                      max_false_open=('false_open','max'),reversals=('rank_reversals','sum'))
    assert by.controls.eq(len(PRIMARY['PhiD'])).all() and len(by)==4
    by.reset_index().to_csv(out/'gate_summary.csv',index=False)


def main():
    start = t0()
    source = snapshot(new_id())
    with configured() as bus:
        cert = bus.require('quality')
        tasks = bus.plans('quality')
    assert read(STUDY/'scored/score.json')['protocol']==cert['protocol']
    images = summary(STUDY,inputs()[0],dict.fromkeys(METHODS,'Q'),PAIRS,METHODS)
    out = STUDY/'tables'
    replication = check_maps(tasks,out)
    exact = check_windows(images)
    ranks = rank_tables(images,out)
    paired,fixed = contrasts(out,PRIMARY)
    assert not fixed.fixed_all.any() and paired[paired.focal].change_groups.eq(0).all()
    inspect(images,paired,ranks,out)
    files = {p.name:sha(p) for p in sorted(out.glob('*.csv'))}
    write(out/'metrics.json',dict(files=files,execution=elapsed(start),cmd=sys.argv,
          protocol=cert['protocol'],input=sha(STUDY/'scored/score.json'),source=source,
          parent_pixel=PIXEL,exact_ap=exact,precedent=replication))
    print('dispersion',replication,len(paired),'gated comparisons',elapsed(start))


if __name__=='__main__':
    main()
