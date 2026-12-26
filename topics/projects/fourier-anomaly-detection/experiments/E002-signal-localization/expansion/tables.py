"""Matched descriptive tables. Reuse E002 estimands and paired cluster bootstrap without re-selection."""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import sys

import numpy as np
import pandas as pd

from signalops import statistics as st
from signalops.prepare import identities
from signalops.provenance import ROOT, ARMS, read, write, sha, checked, elapsed, t0, new_id
from signalops.supplement import by_scene,OP,FAMILY
from .runner import STUDY, snapshot, plans, require
from .catalog import OUTPUTS, OPS, DIAGNOSTIC_PAIRS, contrasts, permission
from .diagnostics import summarize


def strata(regions,roster,roi,configs,output):
    part=regions.loc[(regions.area==10)&(regions.hot==1)]
    df=part.merge(roi,on=['uid','component','pixels'],validate='many_to_one').merge(
        roster.drop(columns='pixels'),on='uid',validate='many_to_one')
    assert df.ge50.notna().all() and df.edge.notna().all()
    areas={c:s['width']*s['height'] for c,s in configs.items()}
    df['small_region']=400*df.pixels<df.category.map(areas)
    df['pixel_hit']=df.covered/df.pixels
    df['hit_draws']=np.rint(df.draws*df.ge50).astype('int64')
    df['untouched_draws']=np.rint(df.draws*df.untouched).astype('int64')
    df['thickness_bin']=pd.cut(df.thickness,[0,4,16,np.inf],labels=['<=4','(4,16]','>16'])
    df['short_bin']=pd.cut(df.short,[0,4,16,np.inf],labels=['<=4','(4,16]','>16'])
    df['multiplicity']=pd.cut(df.regions,[0,1,4,np.inf],labels=['1','2-4','5+'])
    df['edge_bin']=df.edge.map({0:'interior',1:'edge'})
    results=[]
    for field in ['thickness_bin','short_bin','edge_bin','light','multiplicity','small_region']:
        keys=OP+['kind',field]
        aggregate=df.groupby(keys,observed=True).agg(images=('uid','nunique'),groups=('group','nunique'),
                    regions=('uid','size'),draws=('draws','sum'),ge50_draws=('hit_draws','sum'),
                    untouched_draws=('untouched_draws','sum'),pixels=('pixels','sum'),covered_pixels=('covered','sum'))
        by_image=df.groupby(keys+['group','uid'],observed=True)[['ge50','untouched','pixel_hit']].mean().reset_index()
        part=aggregate.join(by_scene(by_image,keys,['ge50','untouched','pixel_hit'])).reset_index()
        part=part.rename(columns={field:'stratum'}).assign(axis=field)
        part['stratum']=part.stratum.astype('object')
        results.append(part)
    pd.concat(results,ignore_index=True).to_csv(output/'strata.csv',index=False)


def light_analysis(images,groups,output):
    dev=images[images.db.eq('a2') & images.method.isin(groups)].copy()
    dev['family']=dev.method.map(groups)
    dev['false_open']=dev.opened.where(dev.kind.eq('normal'))
    dev['tiny_coverage']=dev.coverage.where(dev.kind.eq('tiny'))
    dev['tiny_miss']=dev.miss.where(dev.kind.eq('tiny'))
    categories=OP+['light']
    raw=dev.groupby(categories).agg(images=('uid','size'),groups=('group','nunique'),
            false_open_images=('false_open','sum'),normal_images=('false_open','count'),
            tiny_images=('tiny_coverage','count'),missed_images=('tiny_miss','sum'))
    ordered=by_scene(dev,categories,['tiny_coverage','tiny_miss','false_open','actual'])
    raw.join(ordered).reset_index().to_csv(output/'light.csv',index=False)
    pairs=[]
    for key,x in dev[dev.kind.eq('tiny')].groupby(FAMILY):
        pivot=x.pivot(index=['group','method'],columns='light',values='coverage')
        if 'standard' not in pivot:
            continue
        for alt in sorted(set(pivot.columns)-{'standard'}):
            matched=pivot[['standard',alt]].dropna()
            if matched.empty:
                continue
            by_method=matched.groupby(level='method').mean()
            n=matched.index.get_level_values('group').nunique()
            distinct=by_method.nunique().min()>1
            rho=by_method.rank(method='average').corr().iloc[0,1] if distinct else np.nan
            pairs.append(dict(zip(FAMILY,key),other=alt,groups=n,methods=len(by_method),
                              spearman=rho,weak=n<5,mean_abs_shift=(by_method['standard']-by_method[alt]).abs().mean()))
    pd.DataFrame(pairs).to_csv(output/'light-ranking.csv',index=False)


def comparisons(roster, lookup, pairs, arm):
    values,weak,false=[],[],[]
    tiny = roster.kind.eq('tiny')
    normal = roster.kind.eq('normal')
    all_rows = roster.kind.notna()
    for area in (10,5,20):
        for m,control in pairs:
            p,q = lookup[m,area],lookup[control,area]
            key = dict(arm=arm,method=m,control=control,area=area)
            metrics = [('coverage',p.coverage,q.coverage,tiny),('miss',p.miss,q.miss,tiny)]
            if area==10:
                a,b = st.gated_values(p),st.gated_values(q)
                metrics += [('first',p['first'],q['first'],tiny),('region_miss',p.region_miss,q.region_miss,tiny)]
                metrics += [(k,a[k],b[k],subset) for k,subset in [
                    ('gated_coverage',tiny),('gated_actual',all_rows),('false_open',normal),('tiny_open',tiny)]]
                for row in st.false_open_groups(roster,p.opened,q.opened,normal):
                    false.append(dict(**key,**row))
            for name,x,y,ok in metrics:
                result,sens = st.paired_metric(roster,x,y,ok,m=0)
                assert result['paired_images']==int(ok.sum()) and result['bootstrap_valid']==2000
                assert result['paired_groups']==roster[ok].group.nunique()
                values.append(dict(**key,metric=name,**result))
                weak.extend(dict(**key,metric=name,**v) for v in sens)
    return values,weak,false


def batch_metrics(args):
    roster,panels,pixel = args
    return st.metric_records(roster,panels,pixel)


def batch_pairs(args):
    roster,subset,pairs,arm = args
    return comparisons(roster,subset,pairs,arm)


def metrics(scored,out,pairs,names):
    roster = st.load_roster(scored/'roster.csv')
    panels = st.load_panels(scored/'images.pkl',roster)
    px = pd.read_csv(scored/'pixel.csv',float_precision='round_trip')
    assert len(panels)==(len(names)+3)*len(ARMS)*3
    assert len(pairs)==len(set(pairs))
    by_arm = {a:{(m,b):v for (aa,m,_,b,hot),v in panels.items() if aa==a and hot==1} for a in ARMS}
    assert len(panels)==sum(map(len,by_arm.values()))
    tasks = [(roster,{k:v for k,v in panels.items() if (k[0],k[3])==(a,b)},px)
             for a,b in product(ARMS,(10,5,20))]
    with ProcessPoolExecutor(max_workers=12) as pool:
        metrics = [pool.submit(batch_metrics,task) for task in tasks]
        checks = []
        for a in ARMS:
            for block in range(0,len(pairs),30):
                p = pairs[block:block+30]
                need = {m for pair in p for m in pair}
                selected = {key:v for key,v in by_arm[a].items() if key[0] in need}
                checks.append(pool.submit(batch_pairs,(roster,selected,p,a)))
        cls,db = [pd.concat(cols,ignore_index=True) for cols in zip(*(job.result() for job in metrics))]
        print('class tables',len(cls),'pooled',len(db),flush=True)
        paired,weak,groups = [pd.DataFrame([v for chunk in cols for v in chunk])
                             for cols in zip(*(job.result() for job in checks))]
    assert cls.images_available.eq(cls.images_expected).all()
    assert cls.tiny_groups_expected.eq(cls.tiny_groups_scored).all()
    assert cls.loc[cls.area.eq(10)&cls.method.isin(names),'ap'].notna().all()
    assert len(paired)==len(pairs)*len(ARMS)*12
    assert len(groups)==len(pairs)*len(ARMS)*roster.category.nunique()
    assert paired[paired.change_groups.lt(5)].ci_low.isna().all()
    print('paired',len(paired),'weak sensitivity',len(weak),flush=True)
    for name,table in [('class_metrics',cls),('macro_metrics',db),('paired',paired),
                       ('weak',weak),('false_open_groups',groups)]:
        table.to_csv(out/(name+'.csv'),index=False)


def summary(folder,scope,groups,pairs,all_names):
    score = folder/'scored'
    out = folder/'tables'
    out.mkdir(exist_ok=True,parents=True)
    s = read(score/'score.json')
    for name,v in s['files'].items():
        checked(score/name,v)
    images = pd.read_pickle(score/'images.pkl')
    main = images.loc[images.area.eq(10)&images.hot.eq(1)&images.method.isin(all_names)].copy()
    light_analysis(main,groups,out)
    strata(pd.read_pickle(score/'regions.pkl'),pd.read_csv(score/'roster.csv'),
           pd.read_csv(score/'roi.csv'),scope,out)
    print('descriptive strata checked',flush=True)
    metrics(score,out,pairs,all_names)
    return main


def main():
    start = t0()
    source = snapshot(new_id())
    cert = require('quality')
    assert read(STUDY/'scored/score.json')['protocol']==cert['protocol']
    scope = read(ROOT/'meta/pool.json')
    groups = {m:{0:'Q',1:'R',4:'K4',16:'K16'}[permission(m)] for m in OPS}
    pairs = [*contrasts(),*DIAGNOSTIC_PAIRS]
    images = summary(STUDY,scope,groups,pairs,OUTPUTS)
    out = STUDY/'tables'
    summarize(plans('quality'),out,identities(),images)
    files = {p.name:sha(p) for p in sorted(out.glob('*.csv'))}
    write(out/'metrics.json',dict(files=files,execution=elapsed(start),cmd=sys.argv,
          protocol=cert['protocol'],input=sha(STUDY/'scored/score.json'),source=source))
    print('verified',len(files),elapsed(start),flush=True)


if __name__=='__main__':
    main()
