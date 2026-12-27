"""Secondary P2b diagnostic on frozen counts. See READOUT.md for boundaries."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import fcntl
from functools import lru_cache
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from signalops.dispatch import active
from signalops.pixels import sealed_predictions
from signalops.provenance import (ROOT, HERE, ARMS, checked, digest, elapsed, new_id,
                                  read, sha, t0, write)
from signalops.windows import greedy
from . import joint
from .catalog import METHODS
from .runner import STUDY, require, plans, snapshot
from .space import guard

KEY = ['uid','arm','method']
ROI = [*KEY,'component']
RULES = ('greedy','joint','alternate')
CHANGES = RULES[1:]
PLAN = HERE/'redistribution/READOUT.md'


def series(j, receipt, protocol):
    path = active(j)
    proof = read(checked(path.parent/'accepted.json',receipt))
    assert proof==read(path/'done.json') and proof['kind']=='quality' and proof['task']==j['task']
    req,pred = sealed_predictions(path)
    assert digest(['quality',req])==j['task'] and req['protocol']==protocol
    assert req['arm']==j['arm'] and req['methods']==j['methods']
    return path,req,pred[len(req['support']):]


def selection(pair,uid,m,a,tied):
    # Use the same perturbation as the CPU/GPU check. No tie implies a unique ordered result.
    alt = tuple(greedy(digest(['tie-diagnostic',uid]),pair.w,pair.h,10,pair._values,
                       pair.denom)[:5]) if tied else pair.greedy
    assert (pair.joint!=pair.greedy)==(pair.joint_total>pair.greedy_total)
    return dict(uid=uid,arm=a,method=m,greedy=pair.greedy,joint=pair.joint,alternate=alt,
                greedy_total=pair.greedy_total,joint_total=pair.joint_total,denom=pair.denom,
                gain=pair.gain,tied=tied)


def blind_job(args):
    j,receipt,protocol,out = args
    path,req,pred = series(j,receipt,protocol)
    records = []
    with (path/'grid.z').open('rb') as buf:
        for q in pred:
            for m in req['methods']:
                entry = q['methods'][m]
                pair = joint.decode(buf,q['uid'],*req['native'],entry)
                records.append(selection(pair,q['uid'],m,req['arm'],max(entry['windows'][0][9:])>1))
    dest = out/(j['task']+'.pkl')
    pd.DataFrame(records).to_pickle(dest)
    return dest.name,sha(dest),len(records)


def blind(jobs,cert,out):
    work = [(j,cert['tasks'][j['task']],cert['protocol'],out) for j in jobs]
    assert len(work)==len(cert['tasks'])
    with ProcessPoolExecutor(10) as pool:
        records = list(pool.map(blind_job,work))
    assert len({r[0] for r in records})==len(jobs)
    total = sum(r[2] for r in records)
    assert total==926*len(METHODS)*len(ARMS)
    return dict(rows=total,files={r[0]:r[1] for r in records})


@lru_cache(maxsize=1)
def annotation():
    from .prepare import identities
    return identities()


@lru_cache(maxsize=400)
def layout(uid):
    from fad.data import load_mask
    from signalops.audit import sparse_components
    r = annotation()[uid]
    assert r['role']=='dev' and r['tiny']
    mask = load_mask(r)
    assert mask.sum()==r['mask_pixels']
    return tuple((x,y,joint.component(r['width'],r['height'],x,y)) for x,y in sparse_components(mask))


def covered(pair,x,y):
    a,b,c,d,s = pair
    assert max(abs(a-c),abs(b-d))>=s
    return int((((a<=x)&(x<a+s)&(b<=y)&(y<b+s)) | ((c<=x)&(x<c+s)&(d<=y)&(y<d+s))).sum())


def score_job(args):
    j,receipt,protocol,blindpath,h = args
    path,req,pred = series(j,receipt,protocol)
    output = []
    saved = pd.read_pickle(checked(blindpath,h))
    it = iter(saved.to_dict('records'))
    with (path/'grid.z').open('rb') as buf:
        for q in pred:
            u = q['uid']
            for m in req['methods']:
                entry = q['methods'][m]
                pair = joint.decode(buf,u,*req['native'],entry)
                rec = next(it)
                assert selection(pair,u,m,req['arm'],max(entry['windows'][0][9:])>1)==rec
                if not annotation()[u]['tiny']:
                    continue
                for i,(x,y,region) in enumerate(layout(u),1):
                    d = joint.diagnose(pair,region)
                    assert d['greedy_pixels']==covered(rec['greedy'],x,y)
                    assert d['joint_pixels']==covered(rec['joint'],x,y)
                    d['alternate_pixels'] = covered(rec['alternate'],x,y)
                    output.append(dict(uid=u,component=i,arm=req['arm'],method=m,**d))
    assert next(it,None) is None
    return saved, pd.DataFrame(output)


def summarize_set(args):
    from additional import resample
    from .analysis import paired_rank
    roster, data, labels = args
    panel = []
    stats = []
    checks = []
    idx = roster.index
    for rule in RULES:
        hits = data[rule+'_pixels']
        frame = pd.DataFrame(dict(uid=data.uid,coverage=(2*hits>=data.pixels).astype(float),hit=hits))
        v = frame.groupby('uid').agg(coverage=('coverage','mean'),hit=('hit','sum')).reindex(idx)
        v['miss'] = v.hit.eq(0).where(v.hit.notna()).astype(float)
        v['gated_coverage'] = v.coverage*labels.opened.reindex(idx)
        v['method'] = rule
        assert v.coverage.notna().equals(roster.kind.eq('tiny'))
        panel.append(v)
    db = pd.concat(panel).rename_axis('uid').reset_index()
    design = resample.design(roster,'tiny')
    for metric in ('coverage','miss','gated_coverage'):
        records = []
        for j,rule in enumerate(CHANGES,1):
            v = paired_rank(roster,panel[j][metric],panel[0][metric])
            records.append(dict(method=rule,control='greedy',metric=metric,**v))
        checks.append(resample.compare(db,roster,pd.DataFrame(records),design))
        stats.extend(dict(arm=data.arm.iloc[0],method=data.method.iloc[0],rule=r.pop('method'),**r)
                     for r in records)
    return stats,max(checks)


def score(jobs,cert,out):
    blindpath = STUDY/'readout-blind'
    sealed = read(blindpath/'receipt.json')
    assert sealed['quality']==sha(STUDY/'quality-accepted.json') and sealed['version']==sha(__file__)
    assert sealed['joint']==sha(joint.__file__) and sealed['plan']==sha(PLAN)
    canonical = STUDY/'scored'
    scored = read(canonical/'score.json')
    assert scored['quality']==sealed['quality'] and cert['protocol']==sealed['protocol']==scored['protocol']
    def path(name):
        return checked(canonical/name,scored['files'][name])
    work = [(j,cert['tasks'][j['task']],cert['protocol'],blindpath/(j['task']+'.pkl'),
             sealed['files'][j['task']+'.pkl']) for j in jobs]
    with ProcessPoolExecutor(10) as pool:
        selections,regions = (pd.concat(parts,ignore_index=True) for parts in zip(*pool.map(score_job,work)))
    assert len(regions)==784*4*len(METHODS) and len(selections)==sealed['rows']
    assert not regions.duplicated(ROI).any() and not selections.duplicated(KEY).any()
    from signalops.statistics import load_roster
    roster = load_roster(path('roster.csv'))
    orig = pd.read_pickle(path('regions.pkl'))
    orig = orig.loc[orig.area.eq(10)&orig.hot.eq(1)&orig.method.isin(METHODS),[*ROI,'covered','pixels']]
    regions = regions.merge(orig,on=[*ROI,'pixels'],validate='one_to_one')
    assert len(regions)==784*4*len(METHODS) and regions.greedy_pixels.eq(regions.covered).all()
    rank = pd.read_pickle(path('ranking.pkl'))
    regions = regions.merge(rank[[*ROI,'auc','top01']],on=ROI,validate='one_to_one')
    assert len(regions)==784*4*len(METHODS)
    images = pd.read_pickle(path('images.pkl'))
    images = images.loc[images.area.eq(10)&images.hot.eq(1)&images.method.isin(METHODS)]
    stats = []
    work = []
    for (a,m),sub in regions.groupby(['arm','method']):
        assert len(sub)==784
        panel = selections.loc[selections.method.eq(m)&selections.arm.eq(a)]
        assert len(panel)==926
        labels = images.loc[images.arm.eq(a)&images.method.eq(m)].set_index('uid',verify_integrity=True)
        assert len(labels)==926
        work.append((roster,sub,labels))
        tiny = panel.uid.isin(sub.uid)
        assert tiny.sum()==388
        for rule in CHANGES:
            changed = panel.greedy.ne(panel[rule])
            gain = 2*sub[rule+'_pixels']>=sub.pixels
            hit = 2*sub.greedy_pixels>=sub.pixels
            stats.append(dict(arm=a,method=m,rule=rule,queries=len(panel),tiny=int(tiny.sum()),domains=len(sub),
                ties=int(panel.tied.sum()),changed=int(changed.sum()),tiny_changed=int((changed&tiny).sum()),
                gained=int((gain&~hit).sum()),lost=int((~gain&hit).sum()),kept=int((gain&hit).sum()),
                missed_both=int((~gain&~hit).sum()),mean_objective_gain=panel.gain.mean() if rule=='joint' else np.nan))
    with ProcessPoolExecutor(6) as pool:
        samples,errors = zip(*pool.map(summarize_set,work))
    pairs = pd.DataFrame([s for group in samples for s in group])
    assert len(pairs)==len(work)*6
    pairs.to_csv(out/'effects.csv',index=False)
    pd.DataFrame(stats).to_csv(out/'moves.csv',index=False)
    assert regions.status.isin(['covered','tied','strict','unreachable']).all()
    regions['high_recall'] = (regions.top01>=.5).astype(int)
    regions['lost'] = (2*regions.joint_pixels<regions.pixels).astype(int)
    regions = regions.merge(roster[['category','db']],left_on='uid',right_index=True,validate='many_to_one')
    regions.to_pickle(out/'domains.pkl')
    for prefix,group in [('classes',['category','db']),('total',[])]:
        summary = regions.groupby(['arm','method',*group,'status']).agg(
            domains=('uid','size'),images=('uid','nunique'),high_recall=('high_recall','sum'),
            mean_density_gap=('gap','mean'),mean_top01=('top01','mean'),mean_auc=('auc','mean')).reset_index()
        assert summary.domains.sum()==len(regions)
        summary.to_csv(out/(prefix+'.csv'),index=False)
    return dict(blind=sha(blindpath/'receipt.json'),scored=sha(canonical/'score.json'),regions=len(regions),
                pairs=len(pairs),max_replay_error=max(errors),files={p.name:sha(p) for p in out.iterdir()})


def main():
    assert __debug__ and len(sys.argv)==2 and sys.argv[1] in ('blind','score')
    guard()
    start = t0()
    op = sys.argv[1]
    target = STUDY/('readout-'+op)
    with (ROOT/'readout.lock').open('a') as lock, TemporaryDirectory(dir=STUDY) as tmp:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not target.exists()
        cert = require('quality')
        out = Path(tmp)/op
        out.mkdir()
        source = snapshot(new_id())
        record = (blind if op=='blind' else score)(plans('quality'),cert,out)
        write(out/'receipt.json',dict(**record,command=sys.argv,time=elapsed(start),version=sha(__file__),
              joint=sha(joint.__file__),plan=sha(PLAN),source=source,quality=sha(STUDY/'quality-accepted.json'),
              protocol=cert['protocol']))
        out.rename(target)
        print('verified',op,{k:v for k,v in record.items() if k!='files'},flush=True)


if __name__=='__main__':
    main()
