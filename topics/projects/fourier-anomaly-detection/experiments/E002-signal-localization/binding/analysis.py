"""Verify repeated responses against their own sealed pre-study scores and analyze all interventions."""
from __future__ import annotations
from collections import Counter
import sys

import numpy as np
import pandas as pd
from signalops.pixels import sealed_predictions
from signalops.provenance import ROOT,HERE,checked,read,write,sha,new_id,t0,elapsed,digest
from expansion.interpret import contrasts,read_csv
from expansion.tables import summary
from explore.analysis import PIXEL_PARENT

from .runner import STUDY,PRIOR,EVIDENCE,BASE,inputs,configured,snapshot
from .catalog import CONTROLS,REPEATED,METHODS,PAIRS,PRIMARY
from . import bankcheck,effects,interference

COMPACT = [*effects.COMPACT,*bankcheck.COMPACT,'interference_terms.csv']


def packet(run,j,cert):
    base = run/'tasks'/j['task']
    proof = read(checked(base/'accepted.json',cert['tasks'][j['task']]))
    path = base/proof['attempt']
    assert proof==read(path/'done.json')
    checked(path/'seal.json',proof['files']['seal.json'])
    req,rows = sealed_predictions(path)
    assert j['methods']==req['methods'] and digest(['quality',req])==j['task']
    assert req['protocol']==cert['protocol']
    return path,req,rows


def projection(run,plan,cert):
    results = {}
    for job in plan:
        want = [m for m in job['methods'] if m in REPEATED]
        if not want:
            continue
        path,request,preds = packet(run,job,cert)
        panel = {name:request[name] for name in ['arm','size','native','queries','support','reference']}
        ncal = len(panel['support'])
        raw = (path/'grid.z').read_bytes()
        for m in want:
            def projection_row(row):
                record = row['methods'][m].copy()
                offset,length = record.pop('integrals')
                content = raw[offset:offset+length]
                assert len(content)==length>0
                return (row['uid'],record,content.hex())
            key = (job['cat'],job['arm'],m)
            assert key not in results
            results[key] = (digest(panel),digest([(r['uid'],r['scores'][m]) for r in preds[:ncal]]),
                            digest([projection_row(r) for r in preds[ncal:]]))
    assert len(results)==len(REPEATED)*28
    return results


def repeat(jobs,cert):
    prior = read(checked(PRIOR/'quality-accepted.json',EVIDENCE['quality-accepted.json']))
    plan = read(checked(PRIOR/'quality-plan.json',prior['plan']))
    assert projection(PRIOR.parent.parent,plan,prior)==projection(ROOT,jobs,cert)
    old = read(checked(PRIOR/'scored/score.json',EVIDENCE['scored/score.json']))
    score = STUDY/'scored'
    current = read(score/'score.json')
    for f in ('images.pkl','pixel.csv','thresholds.csv','roster.csv'):
        checked(PRIOR/'scored'/f,old['files'][f])
        checked(score/f,current['files'][f])
    assert old['files']['roster.csv']==current['files']['roster.csv']
    def table(src,kind,names=REPEATED):
        if kind=='images':
            keys = ['arm','uid','method','ref','area','hot']
            t = pd.read_pickle(src/'images.pkl')
        else:
            keys = ['db','category','arm','method','ref']
            t = read_csv(src/(kind+'.csv')).drop(columns=['task'],errors='ignore')
        return t[t.method.isin(names)].set_index(keys,verify_integrity=True).sort_index()
    counts = {}
    for name in ('images','pixel','thresholds'):
        a,b = table(PRIOR/'scored',name),table(score,name)
        pd.testing.assert_frame_equal(a,b,check_exact=True,check_dtype=False)
        counts[name] = len(a)
    assert counts==dict(images=len(REPEATED)*926*12,pixel=len(REPEATED)*28,thresholds=len(REPEATED)*28)
    checked(BASE/'stages/P2b/scored/pixel.csv',PIXEL_PARENT)
    before = table(BASE/'stages/P2b/scored','pixel',CONTROLS)
    after = table(score,'pixel',CONTROLS)
    cols = ['ap','images','pixels','positive']
    pd.testing.assert_frame_equal(before.loc[after.index,cols],after[cols],check_dtype=False,check_exact=True)
    return counts,len(after)


def terms(jobs,cert,images,out):
    meta = images.drop_duplicates('uid').set_index('uid')[['group','kind']].to_dict('index')
    seen = {}
    duplicate = Counter()
    for j in jobs:
        if j['op'] not in ('IIncoherent','IIncoherentChromaSum'):
            continue
        _,req,rows = packet(ROOT,j,cert)
        assert len(req['reference'])==0
        for r in rows:
            d = r['meta']['diagnostics']
            assert len(d)==12 and all(np.isfinite(x) for x in d.values())
            assert d['i_cross_ratio']<=1.0001 and d['i_cross_abs_mean']+1.e-6>=abs(d['i_cross_mean'])
            key = j['arm'],j['cat'],r['uid']
            assert seen.setdefault(key,d)==d
            duplicate[key] += 1
    assert len(seen)==(926+234)*4 and set(duplicate.values())=={2}
    rows = []
    for (arm,c,uid),v in seen.items():
        info = meta.get(uid,dict(group=uid,kind='cal'))
        rows.append(dict(arm=arm,category=c,**info,**v))
    raw = pd.DataFrame(rows)
    keys = ['arm','category','kind']
    maximum = [k for k in raw.columns if k.endswith('_max_abs')]
    vals = [k for k in raw.columns if k.startswith('i_') and k not in maximum]
    agg = raw.groupby(keys+['group'])[vals].mean().groupby(keys).mean()
    stats = raw.groupby(keys).agg(images=('kind','size'),groups=('group','nunique'))
    stats.join(agg).join(raw.groupby(keys)[maximum].max()).reset_index().to_csv(out/'interference_terms.csv',index=False)
    return dict(records=len(raw),errors=raw[maximum].max().to_dict())


def main():
    start = t0()
    software = snapshot(new_id())
    with configured() as engine:
        cert = engine.require('quality')
        jobs = engine.plans('quality')
    scope,_ = inputs()
    assert read(STUDY/'scored/score.json')['protocol']==cert['protocol']
    out = STUDY/'tables'
    exact,ap = repeat(jobs,cert)
    print('exact repeated image metrics, AP and gates',exact,ap,flush=True)
    groups = {m:('Q' if not spec['k'] else f"K{spec['k']}") for m,spec in METHODS.items()}
    images = summary(STUDY,scope,groups,PAIRS,METHODS)
    paired,main = contrasts(out,PRIMARY)
    print('focal',int(main.fixed_all.sum()),int(main.gated_all.sum()),len(main),flush=True)
    phase = terms(jobs,cert,images,out)
    print('phase split',phase,flush=True)
    bank = bankcheck.gather(jobs,scope,images,out)
    print('bank checks',bank,flush=True)
    effects.phase_changes(images,pd.read_pickle(STUDY/'scored/regions.pkl'),out)
    checks = effects.estimates(pd.read_pickle(STUDY/'scored/images.pkl'),out)
    effects.means(out,checks)
    files = {p.name:sha(p) for p in sorted(out.glob('*.csv'))}
    assert set(COMPACT)<=set(files)
    write(out/'metrics.json',dict(files=files,execution=elapsed(start),cmd=sys.argv,
          protocol=cert['protocol'],input=sha(STUDY/'scored/score.json'),source=software,
          parent_pixel=PIXEL_PARENT,exact_ap=ap,precedent=exact,terms=phase,bank=bank,effects=len(checks)))
    print('verified',len(files),elapsed(start),flush=True)


if __name__=='__main__':
    main()
