"""Model-grid readouts are evaluated separately from every pre-model signal."""
from __future__ import annotations
import sys

import numpy as np
import pandas as pd

from signalops.dispatch import active
from signalops.pixels import sealed_predictions
from signalops.provenance import checked,read,write,sha,new_id,t0,elapsed,digest,ARMS,ROOT
from expansion.interpret import contrasts
from expansion.tables import summary
from .runner import jobs,require
from .prepare import STUDY,BASE,POOL,SPECS,PAIRS,archive,snapshot

RAW_KEYS = ['arm','uid']
COORD = ['x1','y1','x2','y2','side']


def replay_raw(images):
    """Check E001 scores on the E001 definition and E002 windows on the E002 definition."""
    name = 'stages/P2b/cross-late/images.pkl'
    parent = pd.read_pickle(checked(BASE/name,archive()[name]))
    mask = (parent.comparison.eq('fixed_model_M') & parent.model_scale.eq('M') & parent.model_role.eq('ref')
            & parent.method.eq('Q01') & parent.ref.eq('main') & parent.uid.isin(images.uid.unique()))
    parent = parent[mask].set_index(RAW_KEYS,verify_integrity=True).sort_index()
    assert parent.spatial_success.all()
    raw = images[images.method=='Raw'].set_index(RAW_KEYS,verify_integrity=True).sort_index()
    assert raw.index.equals(parent.index) and len(raw)==348*len(ARMS)
    for field in [*COORD,'coverage','miss']:
        np.testing.assert_array_equal(raw[field].to_numpy(),parent['model_'+field].to_numpy())
    ingested = pd.DataFrame(read(STUDY/'input-audit.json')['imported'])
    grids = ingested[ingested.role.eq('queries')].set_index(RAW_KEYS,verify_integrity=True).sort_index()
    assert grids.index.equals(raw.index)
    for a,b in [('reference','model_ref_uid'),('file','source_file'),('sha256','source_sha256'),
                ('attempt','attempt'),('from_stage','from_stage')]:
        np.testing.assert_array_equal(grids[a],parent[b])
    np.testing.assert_array_equal(np.asarray(grids.scores.to_list()),parent[['model_score','model_peak_score']].to_numpy())
    return dict(file=name,parent=archive()[name],n=len(raw),uids=raw.index.get_level_values('uid').nunique(),
                fields=COORD+['coverage','miss','reference','file','sha256','attempt','from_stage','model_score','model_peak_score'])


def diagnostics(tasks,images,out):
    rows,wall = [],[]
    for j in tasks:
        req,all_rows = sealed_predictions(active(j))
        assert digest(['postmap',req])==j['task']
        for query in all_rows[len(req['support']):]:
            base = dict(arm=j['arm'],category=j['cat'],uid=query['uid'])
            diag = query['meta']['diagnostics']
            wall.append(dict(**base,solver_ms=query['meta']['solver_ms'],valid=diag['valid'],
                             invalid=diag['invalid'],fallback=diag['axis_fallback'],
                             hot_quota=diag['hot_quota'],hot_count=diag['hot_count']))
            for method in SPECS:
                row = {field:diag[method+'_'+field] for field in ('levels','moved','reversed','split','merged')}
                assert 0<=row['moved']<=diag['valid']
                rows.append(dict(**base,method=method,valid=diag['valid'],**row))
    costs = pd.DataFrame(wall)
    costs.groupby(['arm','category']).agg(images=('uid','size'),valid=('valid','sum'),invalid=('invalid','sum'),
           hot_count=('hot_count','sum'),hot_quota=('hot_quota','sum'),fallback=('fallback','sum'),
           p50_joint_ms=('solver_ms','median'),p95_joint_ms=('solver_ms',lambda s:s.quantile(.95))).reset_index().to_csv(
           out/'grid_cost.csv',index=False)
    table = images.merge(pd.DataFrame(rows),on=['uid','arm','category','method'],validate='one_to_one')
    assert len(table)==len(images)==len(rows)
    baseline = table[table.method.eq('Raw')]
    assert baseline.moved.eq(0).all() and not baseline[['reversed','split','merged']].any().any()
    assert not table[table.method.eq('Hot')].reversed.any()
    parts = []
    for name,ref in [('Raw','Raw'),('Connect','Density'),('Line','Bend'),('Demean','Smooth')]:
        sub = table if name=='Raw' else table[table.method.eq(name)]
        peer = table[table.method.eq(ref)][RAW_KEYS+COORD+['coverage','miss']]
        z = sub.merge(peer,on=RAW_KEYS,suffixes=('','_peer'),validate='many_to_one')
        z['control'] = ref
        z['changed_ordered'] = (z[COORD].to_numpy()!=z[[k+'_peer' for k in COORD]].to_numpy()).any(axis=1)
        exchanged = (z[COORD].to_numpy()==z[[k+'_peer' for k in ['x2','y2','x1','y1','side']]].to_numpy()).all(axis=1)
        z['changed_set'] = z.changed_ordered&~exchanged
        z['gain'] = z.coverage>z.coverage_peer+1e-12
        z['loss'] = z.coverage<z.coverage_peer-1e-12
        z['miss_averted'] = z.miss<z.miss_peer
        z['new_miss'] = z.miss>z.miss_peer
        assert z.loc[~z.changed_set,['gain','loss','new_miss','miss_averted']].sum().sum()==0
        parts.append(z)
    result = pd.concat(parts,ignore_index=True)
    cols = ['changed_ordered','changed_set','gain','loss','miss_averted','new_miss']
    raw = result[result.control.eq('Raw')]
    rank = raw.groupby(['arm','method','kind']).agg(images=('uid','size'),groups=('group','nunique'),
           cells=('valid','sum'),levels=('levels','sum'),moved_cells=('moved','sum'),
           reversal_images=('reversed','sum'),tie_split_images=('split','sum'),tie_merge_images=('merged','sum'))
    rank.reset_index().to_csv(out/'grid_rank.csv',index=False)
    for grouping,fname in [(['arm','kind','method','control'],'windows'),
                           (['arm','db','category','kind','method','control'],'windows_class')]:
        by = result.groupby(grouping)
        r = by.agg(images=('uid','size'),groups=('group','nunique')).join(by[cols].sum())
        r.reset_index().to_csv(out/(fname+'.csv'),index=False)


def main():
    start = t0()
    source = snapshot(new_id())
    cert = require()
    assert read(STUDY/'scored/score.json')['protocol']==cert['protocol']
    out = STUDY/'tables'
    images = summary(STUDY,read(checked(ROOT/'meta/pool.json',POOL)),{m:'postmap' for m in SPECS},PAIRS,SPECS)
    replay = replay_raw(images)
    print('raw coordinate and parent trace matches',replay['n'],flush=True)
    diagnostics(jobs(),images,out)
    contrasts(out,{m:v['controls'] for m,v in SPECS.items() if v['controls']})
    files = {p.name:sha(p) for p in sorted(out.glob('*.csv'))}
    write(out/'metrics.json',dict(files=files,execution=elapsed(start),cmd=sys.argv,
          protocol=cert['protocol'],input=sha(STUDY/'scored/score.json'),source=source,raw=replay))
    print('verified',len(files),elapsed(start),flush=True)


if __name__=='__main__':
    main()
