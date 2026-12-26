"""Predeclared descriptive diagnostics. No selection function depends on these tables."""
import sys
import numpy as np
import pandas as pd
from .provenance import ROOT, BASE, read, checked, sha, write, digest, t0, elapsed, new_id, capture
from .dispatch import STAGES, gate

CLASS=['db','category']
OP=CLASS+['arm','method','ref']
FAMILY=CLASS+['arm','family']


def by_scene(table,keys,metrics):
    return table.groupby(keys+['group'],observed=True)[metrics].mean().groupby(keys,observed=True).mean()


def strata(regions,roster,roi,configs,output):
    part=regions.loc[(regions.area==10)&(regions.hot==1)&(regions.ref=='main')&
                     (regions.method.isin([*BASE,'gt','random','uniform']))]
    df=part.merge(roi,on=['uid','component','pixels'],validate='many_to_one').merge(
        roster.drop(columns='pixels'),on='uid',validate='many_to_one')
    assert df.ge50.notna().all() and df.edge.notna().all()
    nr=roster[['uid','db','category','group','kind','regions']].copy()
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
        # Equal within each image, followed by independent group; no pooled-region shortcut.
        by_image=df.groupby(keys+['group','uid'],observed=True)[['ge50','untouched','pixel_hit']].mean().reset_index()
        part=aggregate.join(by_scene(by_image,keys,['ge50','untouched','pixel_hit'])).reset_index()
        part=part.rename(columns={field:'stratum'}).assign(axis=field)
        part['stratum']=part.stratum.astype('object')
        results.append(part)
    pd.concat(results,ignore_index=True).to_csv(output/'strata.csv',index=False)


def registration(folder,roster,base,output):
    df=pd.read_csv(folder/'registration.csv').merge(roster.drop(columns='regions'),on='uid',validate='many_to_one')
    assert not df.duplicated(['uid','arm','ref']).any()
    keys=CLASS+['arm','ref','kind']
    df['moved']=df.dx.ne(0)|df.dy.ne(0)
    df['outcome']=df.reason.fillna('pass')
    table=df.groupby(keys).agg(n=('uid','size'),groups=('group','nunique'),failed=('failed','sum'),
                            translated=('moved','sum'),overlap_mean=('overlap_fraction','mean'),
                            images_with_exposed_gt=('exposed_image','sum'),regions=('regions','sum'),
                            exposed_regions=('exposed_regions','sum'))
    reasons=df.groupby(keys+['outcome']).size().unstack('outcome',fill_value=0).add_prefix('n_')
    table=table.join(reasons)
    table['exposed_fraction']=table.exposed_regions/table.regions.replace(0,np.nan)
    table.reset_index().to_csv(output/'registration.csv',index=False)
    contrasts=[('R02','R01'),('R04','R04_zero'),('R05','R05_zero')]
    out=[]
    for method,control in contrasts:
        join=['uid','arm','ref']
        a=base[base.method.eq(method)][join+['coverage','miss']]
        b=base[base.method.eq(control)][join+['coverage','miss']]
        aligned=a.merge(b,on=join,validate='one_to_one',suffixes=('','_zero')).merge(df,on=join,validate='one_to_one')
        if not len(aligned):
            continue
        aligned=aligned[aligned.kind.eq('tiny')].copy()
        aligned['delta']=aligned.coverage-aligned.coverage_zero
        assert aligned.loc[~aligned.moved,'delta'].eq(0).all()
        k=CLASS+['arm','ref','failed','moved']
        vals=by_scene(aligned,k,['coverage','coverage_zero','delta','miss','miss_zero'])
        sizes=aligned.groupby(k).agg(images=('uid','size'),groups=('group','nunique'))
        out.append(vals.join(sizes).reset_index().assign(method=method,control=control))
    if out:
        pd.concat(out,ignore_index=True).to_csv(output/'registration_effect.csv',index=False)


def band_and_period(folder,roster,base,output):
    if (folder/'q15.csv').stat().st_size>2:
        q15=pd.read_csv(folder/'q15.csv').merge(roster,on='uid',validate='many_to_one')
        assert not q15.duplicated(['uid','arm','ref','width']).any()
        k=CLASS+['arm','width','kind','rarest_band','strongest_band']
        stats=q15.groupby(k).agg(images=('uid','nunique'),groups=('group','nunique'),
                                 invalid_windows=('invalid_windows','sum'),windows=('window_count','sum')).reset_index()
        stats.to_csv(output/'Q15-selection.csv',index=False)
    if (folder/'period.csv').stat().st_size>2:
        p=pd.read_csv(folder/'period.csv').merge(roster,on='uid',validate='many_to_one')
        for name in ('Q20','Q20_rot90'):
            fields=[name+'_neighbors_'+str(i) for i in (0,1,2)]
            if set(fields)<=set(p):
                p[name+'_single_fraction']=p[fields[1]]/p[fields].sum(axis=1)
                p[name+'_none_fraction']=p[fields[0]]/p[fields].sum(axis=1)
        p['length']=np.hypot(p.dx,p.dy)
        k=CLASS+['arm','kind']
        means=p.groupby(k).agg(images=('uid','nunique'),groups=('group','nunique'),
                                  mean_peak=('peak','mean'),median_peak=('peak','median'),mean_length=('length','mean'))
        means=means.join(p.groupby(k)[[c for c in p if c.endswith('_fraction')]].mean())
        means.reset_index().to_csv(output/'Q20-period.csv',index=False)


def lights(base,output):
    dev=base[base.db.eq('a2') & base.method.isin(BASE) & base.ref.eq('main')].copy()
    dev['family']=dev.method.str[0]
    dev['false_open']=dev.opened.where(dev.kind.eq('normal'))
    dev['tiny_coverage']=dev.coverage.where(dev.kind.eq('tiny'))
    dev['tiny_miss']=dev.miss.where(dev.kind.eq('tiny'))
    categories=OP+['light']
    raw=dev.groupby(categories).agg(images=('uid','size'),groups=('group','nunique'),
            false_open_images=('false_open','sum'),normal_images=('false_open','count'),
            tiny_images=('tiny_coverage','count'),missed_images=('tiny_miss','sum'))
    ordered=by_scene(dev,categories,['tiny_coverage','tiny_miss','false_open','actual'])
    raw.join(ordered).reset_index().to_csv(output/'light.csv',index=False)
    # Compare operator rankings on exactly the scenes present in both lights.
    tiny=dev.loc[dev.kind.eq('tiny')]
    pairs=[]
    for key,x in tiny.groupby(FAMILY):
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
    if pairs:
        pd.DataFrame(pairs).to_csv(output/'light-ranking.csv',index=False)


def channels(folder,roster,out):
    ch=pd.read_pickle(folder/'channels.pkl')
    if ch.empty:
        return
    data=ch.merge(roster,on='uid',validate='many_to_one')
    tiny=data[data.kind.eq('tiny')]
    means=by_scene(tiny,OP,['coverage','miss','region_miss','weighted','first'])
    counts=tiny.groupby(OP).agg(images=('uid','nunique'),groups=('group','nunique'),regions=('regions','sum'),
                                missed_images=('miss','sum'))
    all_images=data.groupby(OP).agg(query_images=('uid','size'),empty=('empty','sum'),image_score_mean=('score','mean'))
    all_images.join(means).join(counts).reset_index().to_csv(out/'channels.csv',index=False)


def per_operator(images,output):
    primary=images[images.method.isin(BASE) & images.ref.eq('main') & images.kind.eq('tiny')].copy()
    changes=[]
    eligible=images[(images.ref=='main') & (images.kind=='tiny')]
    by_op={key:sub[['uid','coverage','miss']] for key,sub in eligible.groupby(['category','arm','method'])}
    for (db,c,arm,m),x in primary.groupby(CLASS+['arm','method']):
        controls=['Q01','Q03','Q04'] if m.startswith('Q') else ['R01','R02']
        for baseline in [*controls,'uniform','random','gt']:
            other=by_op.get((c,arm,baseline))
            if other is None:
                continue
            pairs=x.merge(other,on='uid',validate='one_to_one',suffixes=('','_control'))
            assert len(pairs)==len(x)
            delta=pairs.coverage-pairs.coverage_control
            scene=delta.groupby(pairs.group).mean()
            missed=(pairs.miss-pairs.miss_control).groupby(pairs.group).mean()
            changes.append(dict(db=db,category=c,arm=arm,method=m,control=baseline,images=len(pairs),groups=len(scene),
                           images_up=int((delta>0).sum()),images_down=int((delta<0).sum()),
                           groups_up=int((scene>0).sum()),groups_down=int((scene<0).sum()),
                           delta=scene.mean(),miss_delta=missed.mean()))
    pd.DataFrame(changes).to_csv(output/'class-contrasts.csv',index=False)


def run(stage):
    clock=t0()
    gate(stage)
    s=STAGES/stage
    folder=s/'scored'
    out=s/'supplement'
    out.mkdir(exist_ok=True)
    receipt=read(folder/'score.json')
    snap=capture(new_id())
    for name in ('images.pkl','regions.pkl','channels.pkl','roi.csv','roster.csv','period.csv','registration.csv','q15.csv'):
        checked(folder/name,receipt['files'][name])
    roster=pd.read_csv(folder/'roster.csv',dtype={'uid':str})
    roi=pd.read_csv(folder/'roi.csv',dtype={'uid':str})
    images=pd.read_pickle(folder/'images.pkl')
    part=images[(images.area==10)&(images.hot==1)]
    primary=part[(part.ref=='main')&(part.method.isin(BASE))]
    assert not primary.duplicated(['uid','method','arm']).any()
    regions=pd.read_pickle(folder/'regions.pkl')
    configs=read(ROOT/'meta/inputs.json')['stages'][stage]
    strata(regions,roster,roi,configs,out)
    print('ROI and strata',flush=True)
    registration(folder,roster,part,out)
    band_and_period(folder,roster,part,out)
    lights(part,out)
    channels(folder,roster,out)
    per_operator(part,out)
    files={f.name:sha(f) for f in out.glob('*.csv')}
    write(out/'verified.json',dict(stage=stage,files=files,inputs={n:receipt['files'][n] for n in ('images.pkl','regions.pkl')},
                                   time=elapsed(clock),source=snap))
    print(stage,'supplement',len(files),elapsed(clock),flush=True)


if __name__=='__main__':
    run(sys.argv[1])
