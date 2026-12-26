"""Same-score-set checks, paired windows and independent non-interpolated hotspot evidence."""
from __future__ import annotations
import sys
import numpy as np
import pandas as pd
from signalops.dispatch import active
from signalops.pixels import sealed_predictions
from signalops.provenance import ROOT,checked,read,write,digest,t0,elapsed,new_id,sha
from expansion.tables import summary
from expansion.interpret import contrasts
from postmap import analysis as parent
from .prepare import STUDY,SPECS,PAIRS,POOL,snapshot,RGB
from .runner import configured
from .hotspot import hotspot_tables

KEY = ['arm','uid']
XYZ = ['x1','y1','x2','y2','side']


def query_checks(tasks,images,out):
    evidence = read(RGB)
    times,orders = [],[]
    for j in tasks:
        req,rows = sealed_predictions(active(j))
        assert digest(['postmap',req])==j['task'] and req==j['request']
        for r in rows:
            arm = req['arm']
            assert r['meta']['rgb']==evidence[r['uid']]['shapes'][arm]['rgb']
            diag = r['meta']['diagnostics']
            assert diag['full']+diag['partial']==diag['valid'] and diag['shuffle_overlap']==142
            if 'scores' in r:
                assert len(set(r['scores'].values()))==1
                continue
            assert len({z['score'] for z in r['methods'].values()})==1
            base = dict(arm=arm,category=j['cat'],uid=r['uid'])
            times.append(dict(**base,solver_ms=r['meta']['solver_ms'],
                         **{k:diag[k] for k in ['valid','invalid','full','partial','low_ac','zero_ac','rotate_equal']}))
            for method in SPECS:
                result = {k:diag[method+'_'+k] for k in ['levels','key_levels','moved','reversed','split','merged']}
                assert 0<=result['moved']<=diag['full']
                if method=='Raw':
                    assert result['moved']==0 and not any(result[k] for k in ('reversed','split','merged'))
                orders.append(dict(**base,**result,full=diag['full'],method=method))
    table = pd.DataFrame(times)
    assert len(table)==348*4 and not table.duplicated(KEY).any()
    stats = table.groupby(['arm','category'])
    aggregates = stats[['valid','invalid','full','partial','low_ac','zero_ac','rotate_equal']].sum()
    aggregates.join(stats.agg(images=('uid','size'),p50_joint_ms=('solver_ms','median'),
                         p95_joint_ms=('solver_ms',lambda s:s.quantile(.95)))).reset_index().to_csv(
                            out/'grid_cost.csv',index=False)
    data = images.merge(pd.DataFrame(orders),on=['uid','arm','category','method'],validate='one_to_one')
    assert len(data)==len(images)==len(orders)
    assert data.groupby(KEY)[['score','threshold','opened','actual']].nunique().eq(1).all().all()
    data.groupby(['arm','method','kind']).agg(images=('uid','size'),groups=('group','nunique'),
        full=('full','sum'),levels=('levels','sum'),key_levels=('key_levels','sum'),moved_cells=('moved','sum'),
        reversal_images=('reversed','sum'),tie_split_images=('split','sum'),
        tie_merge_images=('merged','sum')).reset_index().to_csv(out/'grid_rank.csv',index=False)
    parts = []
    fields = ['coverage','miss',*XYZ]
    for name,control in PAIRS:
        p = data[data.method.eq(name)]
        q = data[data.method.eq(control)]
        z = p.merge(q[KEY+fields],on=KEY,suffixes=('','_c'),validate='one_to_one')
        assert len(z)==len(table)
        z['control'] = control
        z['changed_ordered'] = (z[XYZ].to_numpy()!=z[[k+'_c' for k in XYZ]].to_numpy()).any(axis=1)
        reverse = (z[XYZ].to_numpy()==z[[k+'_c' for k in ['x2','y2','x1','y1','side']]].to_numpy()).all(axis=1)
        z['changed_set'] = z.changed_ordered&~reverse
        z['gain'] = z.coverage>z.coverage_c+1e-12
        z['loss'] = z.coverage<z.coverage_c-1e-12
        z['miss_averted'] = z.miss<z.miss_c
        z['new_miss'] = z.miss>z.miss_c
        assert not z.loc[~z.changed_set,['gain','loss','miss_averted','new_miss']].any().any()
        parts.append(z)
    combined = pd.concat(parts,ignore_index=True)
    counts = ['changed_ordered','changed_set','gain','loss','miss_averted','new_miss']
    for keys,path in [(['arm','kind','method','control'],'windows'),
                      (['arm','db','category','kind','method','control'],'windows_class')]:
        g = combined.groupby(keys)
        g.agg(images=('uid','size'),groups=('group','nunique')).join(g[counts].sum()).reset_index().to_csv(
                out/(path+'.csv'),index=False)


def evidence(paired,hotspot):
    spatial = hotspot[hotspot.db.eq('equal-db')].set_index(['arm','method'],verify_integrity=True)
    d = paired.reset_index()
    result = d[d.method.eq('DctJoin')].copy()
    assert result.groupby('arm').size().eq(8).all() and len(result)==32
    assert d.false_open.eq(0).all() and d.gated_actual.eq(0).all() and d.tiny_open.eq(0).all()
    result['no_interpolation_delta'] = [spatial.loc[(r.arm,r.control),'dct_minus_method'] for r in result.itertuples()]
    result['supported'] = result.fixed_support & result.no_interpolation_delta.gt(1e-12)
    result['all_controls'] = result.groupby('arm').supported.transform('all')
    return result[['arm','method','control','fixed_support','delta','ci_low','ci_high',
                   'no_interpolation_delta','supported','all_controls']]


def main():
    start = t0()
    source = snapshot(new_id())
    with configured() as service:
        cert = service.require()
        tasks = service.jobs()
    assert read(STUDY/'scored/score.json')['protocol']==cert['protocol']
    out = STUDY/'tables'
    images = summary(STUDY,read(checked(ROOT/'meta/pool.json',POOL)),dict.fromkeys(SPECS,'regrid'),PAIRS,SPECS)
    previous = parent.STUDY
    try:
        parent.STUDY = STUDY
        replay = parent.replay_raw(images)
    finally:
        parent.STUDY = previous
    print('reference windows and archive checks',replay['n'],flush=True)
    query_checks(tasks,images,out)
    paired,_ = contrasts(out,{'DctJoin':SPECS['DctJoin']['controls']})
    hot = hotspot_tables(tasks,out)
    evidence(paired,hot).to_csv(out/'conditions.csv',index=False)
    files = {p.name:sha(p) for p in sorted(out.glob('*.csv'))}
    write(out/'metrics.json',dict(files=files,execution=elapsed(start),cmd=sys.argv,
          protocol=cert['protocol'],input=sha(STUDY/'scored/score.json'),source=source,raw=replay))
    print('finished',len(files),'files',elapsed(start))


if __name__=='__main__':
    main()
