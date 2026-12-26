"""M-only tie and reachability diagnostics. They never change any admission decision."""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import shutil

import pandas as pd
import numpy as np

from redistribution.space import guard
from signalops.dispatch import active
from signalops.provenance import HERE, ROOT, checked, digest, elapsed, new_id, read, sha, t0, write
from . import infer, stage, tie_audit, paired

ST=stage.ST
COLS=['coverage','miss','expected_coverage','expected_miss','ambiguous','min_coverage','max_coverage',
      'min_miss','max_miss','random_coverage','random_miss','ceiling','sensitive_coverage','sensitive_miss']


def compute(arg):
    guard()
    folders,roster,methods=arg
    return tie_audit.audit(folders,roster,methods)


def plan(record):
    roster,frames=stage.data()
    classes=stage.classes(roster,record['stage'][0])
    for members in classes.values():
        for uid,row in members.items():
            row['frame']=frames[uid]
    packets=defaultdict(list)
    for name in record['rounds']:
        jobs=stage.get_jobs(name,'quality')
        proof=read(ST/name/'quality-accepted.json')
        assert stage.validate(name)==proof['protocol']
        assert stage.verify_jobs(jobs,'quality')==proof['receipts']
        for j in jobs:
            if j['arm']=='M':
                packets[j['cat']].append(active(j))
    assert packets.keys()==classes.keys()
    return [(packets[cat],members,record['methods']) for cat,members in classes.items()]


def summarize(rows,sets,methods,candidates):
    images=sets['images']
    labels=sets['labels'].set_index('uid',verify_integrity=True).sort_index()
    ref=images[(images.arm=='M') & images.uid.isin(labels.index[labels.tiny])]
    keys=['uid','method']
    reader=ref.set_index(keys,verify_integrity=True)[['coverage','miss']].sort_index()
    audited=rows.set_index(keys,verify_integrity=True)[['coverage','miss']].sort_index()
    assert reader.index.equals(audited.index)
    np.testing.assert_array_equal(reader,audited)
    assert rows.groupby('uid')[['domains','ceiling','random_coverage','random_miss']].nunique().eq(1).all().all()
    assert rows.max_coverage.le(rows.ceiling).all()
    assert (rows.random_coverage+rows.random_miss<=1+1e-12).all()
    rows['sensitive_coverage']=rows.min_coverage!=rows.max_coverage
    rows['sensitive_miss']=rows.min_miss!=rows.max_miss
    for k in ['coverage','miss']:
        lo,hi=rows['min_'+k],rows['max_'+k]
        assert ((lo<=rows[k])&(rows[k]<=hi)).all()
        expected=rows['expected_'+k]
        assert ((lo-1e-12<=expected)&(expected<=hi+1e-12)).all()
    groups=rows.join(labels[infer.KEYS],on='uid',validate='many_to_one').groupby(infer.KEYS+['method'])[COLS].mean()
    classes=groups.groupby(level=['db','category','method']).mean()
    means=classes.groupby(level=['db','method']).mean().reset_index()
    if set(infer.MAIN)<=set(labels.db):
        combined=means[means.db.isin(infer.MAIN)].groupby('method')[COLS].mean().reset_index()
        means=pd.concat([means,combined.assign(db='main')],ignore_index=True)
    pairs=infer.comparisons(methods,candidates)
    slices={k:[k] for k in sorted(labels.db.unique())}
    if 'main' in set(means.db):
        slices['main']=list(infer.MAIN)
    output=[]
    for db,ids in slices.items():
        lab=labels.loc[labels.db.isin(ids),infer.KEYS+['stratum']]
        for metric in ['expected_coverage','expected_miss']:
            values=rows.pivot(index='uid',columns='method',values=metric).reindex(lab.index,columns=methods)
            comp=paired.compare(lab,values,pairs)
            matched=means[means.db==db].set_index('method')[metric]
            for r in comp:
                a,b=r['method'],r['control']
                assert abs(r['delta']-(matched[a]-matched[b]))<1e-12
                output.append(dict(db=db,metric=metric,**r))
    return {'tie_classes':classes.reset_index(),'ties':means,'tie_comparisons':pd.DataFrame(output)}


def code():
    return {f:sha(HERE/f) for f in ['ties/geometry.py','ties/orbit.py','transfer/tie_audit.py',
            'transfer/sensitivity.py','transfer/TIE_AUDIT.md']} | {'transfer/'+k:v for k,v in infer.code().items()}


def run(name,workers):
    path=ST/name
    assert not (path/'tie-accepted.json').exists()
    record=read(path/'decision.json')
    assert record['stage']==name and record['status']=='passed' and record['code']==infer.code()
    clock=t0()
    tag=new_id()
    directory=path/tag
    directory.mkdir()
    identity=code()
    source=stage.snapshot(tag)
    for f in ['ties/geometry.py','ties/orbit.py']:
        target=ROOT/'source'/tag/HERE.name/f
        target.parent.mkdir(exist_ok=True)
        shutil.copyfile(checked(HERE/f,identity[f]),target)
        checked(target,identity[f])
    config=dict(stage=name,decision=sha(path/'decision.json'),attempt=tag,source=source['source'],code=identity)
    write(directory/'start.json',config)
    args=plan(record)
    raw=[]
    with ProcessPoolExecutor(workers) as pool:
        for i,rows in enumerate(pool.map(compute,args),1):
            raw.extend(rows)
            print('audited',i,'/',len(args),flush=True)
    sets,methods,candidates=infer.load(record['rounds'])
    rows=pd.DataFrame(raw)
    assert record['methods']==methods
    tables=summarize(rows,sets,methods,candidates)
    rows.to_pickle(directory/'tie.pkl')
    files={'tie.pkl':sha(directory/'tie.pkl')}
    for name,table in tables.items():
        filename=name+'.csv'
        table.to_csv(directory/filename,index=False)
        files[filename]=sha(directory/filename)
    assert code()==identity
    result=dict(**config,files=files,n=len(rows),time=elapsed(clock))
    write(directory/'verified.json',result)
    stage.once(path/'tie-accepted.json',result)
    print('accepted',len(raw),digest(result),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=('A','B','C'))
    parser.add_argument('--workers',type=int,default=8)
    args=parser.parse_args()
    run(args.stage,args.workers)
