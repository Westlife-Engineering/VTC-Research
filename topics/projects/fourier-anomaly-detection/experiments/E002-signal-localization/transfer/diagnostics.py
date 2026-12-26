"""Diagnostic checks after admission. No selection or attempt to optimize using held-out data."""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from redistribution.space import guard
from signalops.provenance import ARMS, HERE, ROOT, checked, digest, elapsed, new_id, read, sha, t0, write
from . import infer, paired, stage

ST=stage.ST


def high_recall(sets):
    """Raw region counts, conditional on a method-specific high background-relative recall."""
    labels=sets['labels'].set_index('uid',verify_integrity=True)
    reg=sets['regions'].join(labels[['db','category']],on='uid',validate='many_to_one')
    high=reg.top01.ge(.5)
    reg=reg.assign(high=high,high_covered=high&reg.covered.eq(1),high_missed=high&reg.miss.eq(1),
                   high_partial=high&reg.miss.eq(0)&reg.covered.eq(0))
    keys=['db','category','arm','method']
    by=reg.groupby(keys)
    classes=by[['covered','miss','high','high_covered','high_missed','high_partial']].sum()
    classes['regions']=by.size()
    classes['images']=by.uid.nunique()
    assert (classes.high==classes.high_covered+classes.high_partial+classes.high_missed).all()
    assert (classes.regions>=classes.covered+classes.miss).all()
    total=classes.groupby(level=['db','arm','method']).sum()
    return total.reset_index(),classes.reset_index()


def conditional(sets,methods):
    """Freeze a single reference subset per comparison and count recoveries in both directions."""
    labels=sets['labels'].set_index('uid',verify_integrity=True)
    reg=sets['regions'].loc[sets['regions'].arm=='M']
    pairs=[('Q11','Q19'),('Q11','Q06'),('Harmonic','Q19'),('Harmonic','HarmonicShift'),('Harmonic','Q06')]
    if 'RingPhase' in methods:
        pairs.extend(('RingPhase',m) for m in ['Q11','Q19','Q06','RingShift','BoxPhase','RingLap','RingChroma'])
    rows=[]
    for db,group in reg.groupby(reg.uid.map(labels.db)):
        table=group.pivot(index=['uid','component'],columns='method',values=['covered','miss','top01'])
        assert not table.isna().any().any()
        for first,second in pairs:
            for left,right in [(first,second),(second,first)]:
                target=table['top01',right]>=.5
                a=table.loc[target,('covered',left)].to_numpy()
                b=table.loc[target,('covered',right)].to_numpy()
                missed=table.loc[target,('miss',right)].to_numpy()
                rows.append(dict(db=db,method=left,reference=right,total=len(target),high=len(a),
                      gained=int(((a==1)&(b==0)).sum()),lost=int(((a==0)&(b==1)).sum()),
                      both=int(((a==1)&(b==1)).sum()),neither=int(((a==0)&(b==0)).sum()),
                      reference_missed=int(missed.sum()),recovered_from_miss=int(((missed==1)&(a==1)).sum())))
    return pd.DataFrame(rows)


def interactions(sets):
    """Matched difference in changes from the same normalization on three maps."""
    sources=dict(RingPhase='Q11',RingLap='LapEnergy',RingChroma='Q06')
    x,labels=infer.metric_table(sets)
    pairs=[('RingPhase','RingLap'),('RingPhase','RingChroma')]
    layers={db:[db] for db in sorted(labels.db.unique())}
    if set(infer.MAIN)<=set(labels.db):
        layers['main']=list(infer.MAIN)
    results=[]
    for arm in ARMS:
        part=x.loc[x.arm==arm]
        for metric in ['coverage','miss','first','top01','gated_coverage','false_open']:
            scores=part.pivot(index='uid',columns='method',values=metric).reindex(labels.index)
            diff=pd.DataFrame({a:scores[a]-scores[b] for a,b in sources.items()})
            for db,ids in layers.items():
                subset=labels.loc[labels.db.isin(ids)]
                comp=paired.compare(subset,diff.loc[subset.index],pairs)
                for r in comp:
                    results.append(dict(db=db,arm=arm,metric=metric,parent=sources[r['method']],
                                        control_parent=sources[r['control']],**r))
    return pd.DataFrame(results)


def run(name):
    from . import replicate
    clock=t0()
    guard()
    root=ST/name
    decision=read(root/'decision.json')
    assert decision['stage']==name and decision['status']=='passed' and name in ('A','B','C')
    assert decision['code']==infer.code() and not (root/'diagnostics-accepted.json').exists()
    run=new_id()
    d=root/run
    d.mkdir()
    code={f:sha(HERE/'transfer'/f) for f in ['diagnostics.py','replicate.py']}
    base=dict(stage=name,decision=sha(root/'decision.json'),attempt=run,source=stage.snapshot(run)['source'],code=code)
    write(d/'start.json',base)
    sets,methods,candidates=infer.load(decision['rounds'])
    high,classes=high_recall(sets)
    tables=dict(high=high,high_classes=classes,conditional=conditional(sets,methods))
    if 'RingPhase' in methods:
        tables['interactions']=interactions(sets)
    summary,audit=replicate.verify(sets,decision,pd.read_csv(infer.table(name,'paired'),float_precision='round_trip'))
    tables['omission']=pd.DataFrame(audit)
    files={}
    for k,table in tables.items():
        f=d/(k+'.csv')
        table.to_csv(f,index=False)
        files[f.name]=sha(f)
    assert all(sha(HERE/'transfer'/f)==fp for f,fp in code.items())
    final=dict(**base,files=files,replication=summary,time=elapsed(clock))
    write(d/'verified.json',final)
    stage.once(root/'diagnostics-accepted.json',final)
    print('verified',name,digest(final),summary,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['A','B','C'])
    run(parser.parse_args().stage)
