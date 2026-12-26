"""Post-R sensitivity addendum. Retain the original R outputs and all original controls."""
from __future__ import annotations

import numpy as np

from aggregation import grids,peaks
from redistribution import joint
from redistribution.recheck import REPO,keyed,rows,flag,close
from signalops.provenance import ARMS,HERE,ROOT,checked,digest,read,sha

BASE = ('Q01','Q11')
RULES = ('Peak','Mean')
METHODS = {m+'_'+r:(m,r) for m in BASE for r in RULES}
PAIRS = [(a,m+'_Peak',c,'peak') for a in ARMS for m in BASE for c in (m,m+'_Mean')]
PUBLIC = HERE/'results/aggregation'
RUN = '20261226T083005Z-gpu39-b793e996f4be4dd7807c0d765f11fedf'
STAGE = ROOT.parent/RUN/'stages/aggregation'
REUSED = ('aggregation/__init__.py','aggregation/grids.py','aggregation/axes.py',
          'aggregation/peaks.py','aggregation/score.py','additional/export.py')


def evidence(parent):
    rec = HERE/'results/runs'/(RUN+'.json')
    old = read(rec)
    item = read(checked(PUBLIC/'evidence.json',old['acceptance']['evidence_sha256']))
    assert item['run']==RUN==old['run_id'] and item['status']==old['status']=='passed'
    assert item['parent']==parent and old['parent_run_ids']==[parent] and item['development_only']
    assert item['protocol']==old['config_hash'] and tuple(item['rules'])==grids.RULES
    lock = read(STAGE/'lock.json')
    assert lock['hash']==digest(lock['protocol'])==item['protocol']
    for f,h in item['published'].items():
        checked(PUBLIC/f,h)
    pinned = read(PUBLIC/'sources.json')
    for f in REUSED:
        path = HERE/f
        checked(path,pinned[path.relative_to(REPO).as_posix()])
    for name,h in item['receipts'].items():
        info = read(checked(STAGE/name/'receipt.json',h))
        assert info['protocol']==item['protocol'] and info['stage']==name and info['status']=='passed'
    focus = [v for v in rows(PUBLIC/'decision.csv') if flag(v['fixed_all'])]
    assert [(r['arm'],r['method'],r['rule']) for r in focus]==[('N','Q01','Peak_G')]
    return dict(run=RUN,protocol=item['protocol'],evidence=sha(PUBLIC/'evidence.json'),registered=sha(rec))


def blind_records(j,m,req,queries,stream,seal):
    """Regenerate both integer readouts from D before any access to R scores."""
    name = f"{j['cat']}-{j['arm']}-{m}.npz"
    blind = STAGE/'blind'
    h = read(blind/'receipt.json')['files'][name]
    with np.load(checked(blind/name,h),allow_pickle=False) as f:
        assert f['ids'].tolist()==[q['uid'] for q in queries] and f['source'].item()==j['task']
        assert f['arm'].item()==j['arm'] and f['method'].item()==m and f['size'].tolist()==req['native']
        old,ties = f['indices'],f['ties']
    result = {m+'_'+r:[] for r in RULES}
    w,h = req['native']
    for i,q in enumerate(queries):
        uid = q['uid']
        _,small = grids.decode(uid,w,h,q['methods'][m],stream)
        for r,v in peaks.scores(w,h,small).items():
            pair = joint.select(uid,w,h,v,max(1,int(v.max())))
            _,idx,n,proof = seal(pair,uid)
            k = grids.RULES.index(r+'_G')
            assert np.array_equal(idx[:2],old[i,k:k+2])
            assert np.array_equal([n[1]>1,n[3]>1],ties[i,k:k+2])
            result[m+'_'+r].append((pair._values,pair.denom,idx,n,proof))
    return result


def scored_gates(data,detail,gates):
    import pandas as pd
    from .score import KEY,ROI
    full = []
    folder = STAGE/'scored'
    receipt = read(folder/'receipt.json')
    for a in ARMS:
        for m in BASE:
            f = a+'-'+m+'.npz'
            with np.load(checked(folder/f,receipt['files'][f]),allow_pickle=False) as z:
                ids = z['ids']
                uid = ids[z['positions']]
                lookup = pd.MultiIndex.from_arrays([uid,z['component']])
                assert len(lookup)==784 and lookup.is_unique
                actual = gates[gates.arm.eq(a)&gates.method.eq(m)].set_index('uid',verify_integrity=True)
                assert len(actual)==len(ids)==926 and np.array_equal(actual.loc[ids,'opened'],z['opened'])
                hits = z['hits'].sum(axis=-1)
                for rule in RULES:
                    name = m+'_'+rule
                    other = detail[detail.arm.eq(a)&detail.method.eq(name)]
                    ordered = other.set_index(ROI[2:],verify_integrity=True).reindex(lookup)
                    k = grids.RULES.index(rule+'_G')
                    assert len(other)==784 and np.array_equal(ordered.pixels,z['pixels'])
                    assert np.array_equal(ordered.original,hits[:,k]) and np.array_equal(ordered.joint,hits[:,k+1])
                    full.append(actual.reset_index().assign(method=name)[KEY+['opened']])
    new = pd.concat(full,ignore_index=True)
    assert len(new)==926*16 and len(data[data.method.isin(METHODS)])==len(new)
    return new


def evaluate(tiny,summary,levels,roster):
    from .analysis import compare,METRICS,EPS
    import pandas as pd
    panel,error = compare(tiny,roster,PAIRS)
    pairs = panel.set_index(['arm','method','control','metric'],verify_integrity=True)
    prior = keyed(rows(PUBLIC/'contrasts.csv'),('arm','method','rule','control'))
    values = keyed(rows(PUBLIC/'main.csv'),('arm','method','rule'))
    fields = []
    for a,m,c,_ in PAIRS:
        name = METHODS[m][0]
        control = 'Raw_G' if c==name else 'Mean_G'
        old = prior[a,name,'Peak_G',control]
        x,y = summary.loc[(a,m),:],summary.loc[(a,c),:]
        for v,t in ((x,'Peak_G'),(y,control)):
            original = values[a,name,t]
            for key in ('coverage','miss','gated_coverage'):
                close(v[key],original[key])
            close(v.tiny_tied,original['tiny_ties'])
        close(x.coverage-y.coverage,old['delta'])
        item = pairs.loc[(a,m,c,'expected'),:].to_dict()
        for metric in METRICS[1:]:
            item[metric] = pairs.at[(a,m,c,metric),'delta']
        diffs = levels.loc[(a,m),:].expected-levels.loc[(a,c),:].expected
        item['without_fabric'] = diffs.drop('fabric',level='category').groupby(level='db').mean().mean()
        item['unique_gain'],item['unique_loss'] = int(old['unique_gain']),int(old['unique_loss'])
        fixed = bool(item['status']=='eligible' and item['ci_low']>0 and item['change_groups']>=5 and
            min(item[k] for k in ('a2','real','without_vial','without_fabric'))>EPS and item['miss_expected']<=EPS
            and item['unique_gain']>item['unique_loss'])
        fields.append(dict(arm=a,method=m,control=c,observed=float(old['delta']),outer_low=x.lo-y.hi,
            outer_high=x.hi-y.lo,fixed_before=flag(old['fixed_support']),gated_before=flag(old['gated_support']),
            fixed_expected=fixed,gated_expected_pass=fixed and item['gated_expected']>EPS,**item))
    keep = list(BASE)+list(METHODS)
    def subset(frame):
        return frame.loc[frame.index.get_level_values('method').isin(keep)].reset_index()
    return dict(peak=subset(summary),peak_classes=subset(levels),peak_paired=panel,
                peak_effects=pd.DataFrame(fields)),error
