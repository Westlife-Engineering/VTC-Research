"""Fixed estimands, paired comparisons and one-way admission rules for E002 transfer."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from redistribution.space import guard
from signalops.provenance import ARMS, ROOT, HERE, digest, checked, read, sha, write, t0, elapsed, new_id
from signalops.statistics import EPSILON
from signalops.windows import side
from . import stage, aggregate, paired, decide

ST=stage.ST
KEYS=['db','category','group']
MAIN=('real','visa')
PRIMARY=['coverage','miss','auc_bg','top01']
SUPPLEMENT=['region_miss','first','cov5','cov20','gated_coverage','tiny_open','false_open','gated_actual',
            'all_coverage','all_miss']
OTHERS=['actual','empty','all_open','all_gated']
REG=['covered','miss','auc_bg','top01']


def rounds(name):
    if name!='A':
        return [name]
    flags=read(ST/'A0/decision.json')
    assert flags['stage']=='A0' and flags['status']=='passed'
    return ['A0']+[k for k in ('A1','A2') if flags['trigger_'+k.lower()]]


def load(names):
    runs=[aggregate.panels(n) for n in names]
    sets={k:pd.concat([v[k] for v in runs],ignore_index=True) for k in aggregate.SETS if k!='labels'}
    labs=runs[0]['labels']
    assert all(labs.equals(v['labels']) for v in runs)
    sets['labels']=labs
    locks=[read(ST/n/'lock.json') for n in names]
    methods=[m for lock in locks for pack in lock['packs'] for m in pack]
    candidates=[lock['candidate'] for lock in locks if lock['candidate'] is not None]
    aggregate.validate(sets,methods)
    if 'AxisWeight' in methods and 'HarmonicWeight' in methods:
        for k,ident in [('images',['uid','arm']),('regions',['uid','arm','component']),
                        ('classes',['db','category','arm'])]:
            def panel(method):
                tab=sets[k]
                return tab[tab.method==method].drop(columns='method').set_index(ident).sort_index()
            assert panel('AxisWeight').equals(panel('HarmonicWeight')), 'amplitude control drift'
    return sets,methods,candidates


def metric_table(sets):
    """Define the target mask once. Outside-mask NaNs cannot change pair denominators."""
    labels=sets['labels'].set_index('uid',verify_integrity=True).sort_index()
    areas=[2*side(w,h,10)**2/(w*h) for w,h in zip(labels.width,labels.height)]
    labels['actual']=areas
    assert labels.actual.gt(0).all() and labels.actual.le(.1).all()
    x=sets['images'].join(labels,on='uid',how='left',validate='many_to_one')
    x['all_coverage']=x.coverage
    x['all_miss']=x.miss
    x['all_gated']=x.coverage*x.opened
    x['all_open']=x.opened.where(x.positive)
    for k in PRIMARY+['region_miss','first','cov5','cov20']:
        x[k]=x[k].where(x.tiny)
    x['gated_coverage']=x.coverage*x.opened
    x['tiny_open']=x.opened.where(x.tiny)
    x['false_open']=x.opened.where(~x.positive)
    x['gated_actual']=x.actual*x.opened
    for k in PRIMARY+SUPPLEMENT+OTHERS:
        mask=(~x.positive if k=='false_open' else x.positive if k.startswith('all_')
              else np.ones(len(x),bool) if k in ['gated_actual','actual','empty'] else x.tiny)
        assert np.array_equal(x[k].notna(),mask),k
        assert x.loc[mask,k].between(0,1).all(),k
    return x,labels


def means(sets,x,labels):
    metrics=PRIMARY+SUPPLEMENT+OTHERS
    keys=['db','category','arm','method']
    groups=x.groupby(keys+['group'])[metrics].mean()
    classes=groups.groupby(level=keys).mean().reset_index()
    classes=classes.merge(sets['classes'],on=keys,validate='one_to_one')
    assert len(classes)==len(sets['classes'])
    support=labels.groupby(['db','category']).size().rename('queries').to_frame()
    for field,mask in [('tiny',labels.tiny),('anomaly',labels.positive),('normal',~labels.positive)]:
        sub=labels[mask].groupby(['db','category'])
        support[field+'_images']=sub.size()
        support[field+'_groups']=sub['group'].nunique()
    support=support.fillna(0).astype(int).reset_index()
    classes=classes.merge(support,on=['db','category'],validate='many_to_one')
    assert np.array_equal(classes.n,classes.queries)
    assert np.array_equal(classes.coverage.notna(),classes.tiny_groups>0)
    db=classes.groupby(['db','arm','method'])[metrics+['ap']].mean().reset_index()
    if set(MAIN)<=set(db.db):
        matched=(db[db.db.isin(MAIN)].groupby(['arm','method'])[metrics+['ap']].sum(min_count=2)/2).reset_index()
        matched['db']='main'
        db=pd.concat([db,matched],ignore_index=True)
    return classes,db


def comparisons(methods,candidates):
    return [(lhs,rhs) for lhs in [decide.Q,decide.H,*[c['method'] for c in candidates]]
             for rhs in methods if lhs!=rhs]


def compare_one(args):
    name,db,arm,metric,lab,values,pairs,family=args
    assert values.index.equals(lab.index)
    is_primary=(name,db,arm,metric)==('C','main','M','coverage')
    out=paired.compare(lab,values,pairs,4 if is_primary else 0)
    for r in out:
        formal=is_primary and (r['method'],r['control']) in family
        if not formal:
            r.update(bonferroni_m=0,simultaneous_low=None,simultaneous_high=None)
        r.update(db=db,arm=arm,metric=metric,formal=formal)
    return out


def jobs(name,x,labels,methods,candidates):
    pairs=comparisons(methods,candidates)
    family=decide.family(candidates[0] if len(candidates)==1 else None)
    partitions={db:[db] for db in sorted(labels.db.unique())}
    if name=='C':
        assert set(partitions)=={'ad','ksdd2','visa','real'}
        partitions['main']=list(MAIN)
    lab=labels[KEYS+['stratum']]
    metrics=PRIMARY+SUPPLEMENT
    for arm in ARMS:
        wide=x.loc[x.arm==arm].pivot(index='uid',columns='method',values=metrics)
        for db,ids in partitions.items():
            chunk=lab.loc[lab.db.isin(ids)]
            for metric in metrics:
                values=wide[metric].loc[chunk.index,methods]
                yield name,db,arm,metric,chunk,values,pairs,family


def contrasts(name,x,labels,methods,candidates,macro,workers):
    args=jobs(name,x,labels,methods,candidates)
    with ProcessPoolExecutor(workers) as pool:
        rows=[row for pack in pool.map(compare_one,args,chunksize=2) for row in pack]
    target=macro.set_index(['db','arm','method'])
    for r in rows:
        k=r['metric']
        a=target.at[(r['db'],r['arm'],r['method']),k]
        b=target.at[(r['db'],r['arm'],r['control']),k]
        if r['delta'] is None:
            assert r['dbs']<r['expected_dbs'] and pd.isna(a) and pd.isna(b)
            continue
        assert abs(r['delta']-(a-b))<EPSILON and abs(r['candidate_mean']-a)<EPSILON
        assert abs(r['opponent_mean']-b)<EPSILON
    return rows


def strata(sets,labels):
    """One native descriptor per region, within-image then group means. Descriptive M arm."""
    reg=sets['regions'].loc[sets['regions'].arm=='M'].copy()
    reg=reg.join(labels[KEYS+['very_small','high_texture']],on='uid',validate='many_to_one')
    reg['multiple']=reg.groupby(['uid','method']).component.transform('size').gt(1)
    output=[]
    for attr in ['shape','edge','very_small','multiple','high_texture']:
        by=['db','category','group','uid','method',attr]
        group=reg.groupby(by)[REG].mean().reset_index().groupby(KEYS+['method',attr])[REG].mean()
        cls=group.groupby(level=['db','category','method',attr]).mean()
        key=['db','method',attr]
        summary=cls.groupby(level=key).mean()
        summary['classes']=cls.groupby(level=key).size()
        summary['groups']=group.groupby(level=key).size()
        summary['images']=reg.groupby(key).uid.nunique()
        summary['regions']=reg.groupby(key).size()
        summary=summary.reset_index().rename(columns={attr:'level','covered':'coverage','miss':'region_miss'})
        output.append(summary.assign(attribute=attr))
    return pd.concat(output,ignore_index=True)


def transitions(sets,labels,pairs):
    regions=sets['regions'].loc[sets['regions'].arm=='M']
    wide=regions.pivot(index=['uid','component'],columns='method',values='covered')
    assert not wide.isna().any().any()
    rows=[]
    for db,lab in labels.groupby('db'):
        panel=wide.loc[wide.index.get_level_values('uid').isin(lab.index)]
        for m,c in pairs:
            a=panel[m].to_numpy()
            b=panel[c].to_numpy()
            cells=np.bincount(a.astype(int)*2+b.astype(int),minlength=4)
            assert cells.sum()==len(panel)
            rows.append(dict(db=db,arm='M',method=m,control=c,regions=len(a),
                      neither=cells[0],lost=cells[1],gained=cells[2],both=cells[3]))
    return pd.DataFrame(rows)


def code():
    return {s:sha(HERE/'transfer'/s) for s in ['infer.py','decide.py','paired.py','stage.py']} | aggregate.code()


def analyze(name,workers):
    guard()
    clock=t0()
    path=ST/name
    assert not (path/'decision.json').exists()
    run_names=rounds(name)
    label=new_id()
    folder=path/label
    folder.mkdir(parents=True)
    start=dict(stage=name,rounds=run_names,attempt=label,source=stage.snapshot(label)['source'],code=code(),
               parents={n:sha(ST/n/'score-accepted.json') for n in run_names})
    if name!='A0':
        assert read(ST/'A0/decision.json')['code']==start['code'],'analysis changed after A0'
    write(folder/'start.json',start)
    sets,methods,candidates=load(run_names)
    x,labels=metric_table(sets)
    classes,macro=means(sets,x,labels)
    rows=contrasts(name,x,labels,methods,candidates,macro,workers)
    tables=dict(classes=classes,means=macro,paired=pd.DataFrame(rows),
                strata=strata(sets,labels),transitions=transitions(sets,labels,comparisons(methods,candidates)))
    files={}
    for k,table in tables.items():
        target=folder/(k+'.csv')
        table.to_csv(target,index=False,lineterminator='\n')
        files[target.name]=sha(target)
    if name=='A0':
        decision=decide.triggers(rows)
    elif name in ('A','B'):
        decision=decide.screen(rows,candidates,name)
    else:
        assert name=='C' and len(candidates)<=1
        decision=decide.final(rows,candidates[0] if candidates else None)
    assert code()==start['code']
    record=dict(**start,**decision,status='passed',files=files,methods=methods,candidates=candidates,time=elapsed(clock))
    write(folder/'verified.json',record)
    stage.once(path/'decision.json',record)
    print('accepted',name,run_names,digest(record),decision,flush=True)


def table(name,key):
    path=ST/name
    state=read(path/'decision.json')
    file=key+'.csv'
    return checked(path/state['attempt']/file,state['files'][file])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=('A0','A','B','C'))
    parser.add_argument('--workers',type=int,default=8)
    args=parser.parse_args()
    analyze(args.stage,args.workers)
