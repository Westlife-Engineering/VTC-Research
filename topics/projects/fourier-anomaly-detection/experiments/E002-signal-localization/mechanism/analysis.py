"""Seal-to-table evidence for the equal-power direction and normal dependence hypotheses."""
from __future__ import annotations
import math
import sys

import numpy as np
import pandas as pd

from signalops.dispatch import active
from signalops.pixels import sealed_predictions
from signalops.prepare import identities,data
from signalops.provenance import ARMS,checked,read,write,sha,new_id,t0,elapsed,digest
from signalops.score import components
from expansion.interpret import contrasts,read_csv
from expansion.tables import summary
from .runner import STUDY,BASE,inputs,configured,snapshot
from .catalog import CONTROLS,METHODS,PAIRS,PRIMARY
from . import angular,dependence

PIXEL_PARENT = 'aa5f6cb616641918da403990f8b34e0a7cca70e053420c419ede0a3ce5760383'
LOSS = ['nll_full_minus_equi','nll_full_minus_diag']


def replay_ap():
    keys = ['db','category','arm','ref','method']
    def subset(path):
        p = read_csv(path)
        q = p[p.method.isin(CONTROLS)&p.ref.eq('main')]
        assert len(q)==len(CONTROLS)*7*4
        return q.set_index(keys,verify_integrity=True)[['ap','images','pixels','positive']].sort_index()
    old = subset(checked(BASE/'stages/P2b/scored/pixel.csv',PIXEL_PARENT))
    current = subset(STUDY/'scored/pixel.csv')
    pd.testing.assert_frame_equal(old,current,check_exact=True,check_dtype=False)
    return len(current)


def angular_check(d):
    for name in angular.SPECS:
        values = [d[f'a_{name}_r{i:02d}_power_rel'] for i in range(1,16)]
        assert min(values)>=0 and max(values)==d[f'a_{name}_max_power_rel']<=1e-5
    assert abs(d['a_axis_cos2'])<=1+1e-5
    for pos in ('plain','taper'):
        assert 0<=d[f'a_{pos}_max_center_error']<=1e-5
    return max(d[f'a_{name}_max_power_rel'] for name in angular.SPECS)


def dependency_check(d,k,held):
    n = k-int(held)
    assert d['references']==n and d['nominal_k']==k and d['position'] in ('Same','Align')
    assert d['registered']==(n if d['position']=='Align' else 0)
    assert 0<=d['shifted']+d['reg_failed']<=d['registered']
    assert d['reg_failed']==sum(d['reg_'+key] for key in ('shift_limit','peak_ratio','degenerate'))
    assert d['aligned_pairs']+d['edge_fallback_pairs']==d['shifted']*d['windows']
    assert d['pivot_clamps']==d['rgb_pivot_clamps']==0
    assert d['min_pivot']>0 and d['rgb_min_pivot']>0
    assert all(math.isfinite(v) for v in d.values() if isinstance(v,(int,float)))
    for peer in ('equi','diag'):
        observed = d[f'nll_full_minus_{peer}']
        expected = d['nll_full']-d['nll_'+peer]
        scale = max(abs(d['nll_full']),abs(d['nll_'+peer]),1)
        assert abs(observed-expected)<=2e-5*scale


def gather(jobs,scope,images):
    arows,drows,paired = [],[],{}
    meta = images.drop_duplicates('uid').set_index('uid')[['group','kind']].to_dict('index')
    for j in jobs:
        op = j['op']
        if op not in angular.SPECS and op not in dependence.SPECS:
            continue
        directory = active(j)
        req,rows = sealed_predictions(directory)
        assert digest(['quality',req])==j['task'] and req['methods']==j['methods']
        s = scope[j['cat']]
        k = METHODS[op]['k']
        refs = [q['uid'] for q in req['reference']]
        assert refs==s['bank'][:k]
        desc = dict(arm=j['arm'],db=s['db'],category=j['cat'])
        held = read(directory/'heldout.json')
        assert [h['uid'] for h in held]==refs
        for i,h in enumerate(held):
            assert h['train']==refs[:i]+refs[i+1:]
            d = h['diagnostics']
            dependency_check(d,k,True)
            drows.append(dict(**desc,k=k,uid=h['uid'],group=h['uid'],kind='loo',ref_index=i+1,**d))
        for i,q in enumerate(rows):
            uid = q['uid']
            hold = i<len(req['support'])
            info = dict(**desc,uid=uid,**(dict(kind='cal',group=uid) if hold else meta[uid]))
            d = q['meta']['diagnostics']
            if op in angular.SPECS:
                check = angular_check(d)
                arows.append(dict(**info,worst_relative=check,**d))
            else:
                dependency_check(d,k,False)
                drows.append(dict(**info,k=k,ref_index=-1,**d))
                key = (j['arm'],k,uid)
                # When all accepted displacements are zero, no pixel or score may change.
                evidence = q['scores'] if hold else q['methods']
                suffix = {name: evidence[f"K{k}dep{d['position']}{name}"]
                          for name in ('Full','Equi','Diag','Total','RGB')}
                if not hold:
                    suffix = {m:(r['score'],r['map_sha256'],r['windows']) for m,r in suffix.items()}
                states = paired.setdefault(key,{})
                assert d['position'] not in states
                states[d['position']] = (d['shifted'],suffix)
    assert len(paired)==(926+234)*8
    exact = 0
    for record in paired.values():
        if not record['Align'][0]:
            assert record['Same'][1]==record['Align'][1]
            exact += 1
    a,d = pd.DataFrame(arows),pd.DataFrame(drows)
    assert len(a)==(926+234)*4 and not a.duplicated(['uid','arm']).any()
    assert len(d)==(926+234)*4*4+28*2*20 and not d.duplicated(['uid','arm','k','position']).any()
    return a,d,exact


def normal_evidence(d,out):
    sums = ['windows','shifted','reg_failed','registered','aligned_pairs','edge_fallback_pairs','pivot_clamps',
            'rgb_pivot_clamps','low_query_windows','low_reference_pairs','degenerate_windows',
            'ridge_dominated_windows','unequal_windows','abs_dx_sum','abs_dy_sum']
    means = [*LOSS,'nll_full','nll_equi','nll_diag','corr_spread_mean','rho_mean']
    cell = ['arm','k','position','db','category','kind']
    grouped = d.groupby(cell+['group'])[means].mean()
    desc = d.groupby(cell).agg(images=('uid','size'),groups=('group','nunique'),
                min_pivot=('min_pivot','min'),rgb_min_pivot=('rgb_min_pivot','min'))
    stats = desc.join(d.groupby(cell)[sums].sum()).join(grouped.groupby(cell).mean()).reset_index()
    stats.to_csv(out/'normal_checks.csv',index=False)
    records = []
    for label,v in [('all',d[d.kind.eq('loo')]),('prefix_four',d[d.kind.eq('loo')&d.ref_index.le(4)])]:
        keys = ['arm','k','position','db']
        base = v.groupby(keys+['category'])[means].mean()
        db = base.groupby(keys).mean()
        for key,row in db.iterrows():
            records.append(dict(zip(keys,key),subset=label,**row.to_dict(),
                    categories=len(base.loc[key]),folds=len(v.set_index(keys).sort_index().loc[key]),
                    full_better=bool((row[LOSS]<0).all())))
    frame = pd.DataFrame(records)
    frame.to_csv(out/'normal_loss.csv',index=False)
    selected = frame[frame.subset.eq('all')]
    assert all(set(series)=={'a2','real'} and len(series)==2
               for _,series in selected.groupby(['arm','k','position']).db)
    return selected.groupby(['arm','k','position']).full_better.all()


def morph(integral,sx,sy):
    """GT-only shape diagnostic. Use pixel centers in the actual sampled geometry."""
    mask = np.diff(np.diff(integral,axis=0),axis=1)
    assert np.isin(mask,[0,1]).all()
    y,x = np.nonzero(mask)
    xx,yy = x-x.mean(),y-y.mean()
    def moments(u,v):
        a,b,c = np.mean(u*u),np.mean(v*v),np.mean(u*v)
        r = np.hypot(a-b,2*c)
        return (a+b+r)/2,max(0.,(a+b-r)/2),a-b,2*c,r
    l1,l2,_,_,_ = moments(xx,yy)
    elongated = len(x)>=9 and l1>0 and l1>=9*l2
    _,_,mx,my,n = moments(sx*xx,sy*yy)
    if n<=1e-12:
        return elongated,0.,0.
    return elongated,-mx/n,-my/n


def direction_bin(mx,my,nx,ny,elongated):
    if not elongated:
        return 'not_elongated'
    if np.hypot(mx,my)<.001 or (nx==0 and ny==0):
        return 'unclear'
    return 'aligned' if mx*nx+my*ny>0 else 'other_direction'


def angular_support(main,paired):
    result = []
    for arm in ARMS:
        a,b = [main.loc[(arm,m)] for m in ('APlus','ATaperPlus')]
        first,second = bool(a.fixed_all),bool(b.fixed_all)
        rows = [paired.loc[(arm,p+'Plus',p+'Minus')] for p in ('A','ATaper')]
        diff = [float(r.delta) for r in rows]
        reverse = [bool(r.status=='eligible' and r.ci_high<0 and r.a2<-1e-12 and r.real<-1e-12
                        and r.without_vial<-1e-12 and r.miss>=-1e-12) for r in rows]
        result.append(dict(arm=arm,fixed_plain=first,fixed_taper=second,both=first and second,
             gated_both=bool(a.gated_all and b.gated_all),boundary_sensitive=first!=second,
             plus_minus=diff[0],taper_plus_minus=diff[1],
             observed_negative=any(x < -1e-12 for x in diff),negative_evidence_plain=reverse[0],
             negative_evidence_taper=reverse[1],both_negative=all(reverse)))
    return pd.DataFrame(result)


def shape_effect(a,regions,pixels,out):
    ids = identities()
    attrs = []
    for uid in a.loc[a.kind.eq('tiny'),'uid'].unique():
        row = ids[uid]
        assert row['role']=='dev' and row['tiny']
        for info,integral in components(data.load_mask(row)):
            for arm in ARMS:
                size = pixels[uid]['shapes'][arm]
                flag,nx,ny = morph(integral,size['width']/row['width'],size['height']/row['height'])
                attrs.append(dict(uid=uid,component=info['component'],arm=arm,pixels=info['pixels'],
                                  edge=info['edge'],thin=flag,nx=nx,ny=ny))
    assert len(attrs)==4*784
    attr = pd.DataFrame(attrs).merge(a[a.kind.eq('tiny')],on=['uid','arm'],validate='many_to_one')
    assert len(attr)==len(attrs)
    keys = ['uid','component','arm','pixels']
    methods = ['Q11','Q02',*angular.SPECS]
    subset = regions[regions.method.isin(methods)&regions.area.eq(10)&regions.hot.eq(1)]
    wide = subset.pivot(index=keys,columns='method',values='ge50')
    attr = attr.merge(wide.reset_index(),on=keys,validate='one_to_one')
    assert len(attr)==len(attrs) and attr[methods].isin([0,1]).all().all()
    attr['boundary'] = attr.edge.map({0:'interior',1:'edge'})
    attr['shape'] = attr.thin.map({True:'elongated',False:'other'})
    attr['all'] = 'all'
    views = []
    for mode,prefix in [('plain','A'),('taper','ATaper')]:
        plus,minus = prefix+'Plus',prefix+'Minus'
        attr['orientation'] = [direction_bin(*v) for v in attr[[f'a_{mode}_mx',f'a_{mode}_my','nx','ny','thin']].to_numpy()]
        for other in ('Q11',minus,'Q02'):
            tab = attr.assign(delta=attr[plus]-attr[other])
            tab['win'] = tab.delta.gt(0)
            tab['loss'] = tab.delta.lt(0)
            for field in ('all','boundary','shape','orientation'):
                group = ['arm','db','category',field]
                unit = tab.groupby(group+['group','uid'])[[plus,other,'delta']].mean()
                roll = unit.groupby(group+['group']).mean().groupby(group).mean()
                values = tab.groupby(group).agg(images=('uid','nunique'),groups=('group','nunique'),
                        regions=('uid','size'),won=('win','sum'),lost=('loss','sum'))
                values = values.join(roll).rename(columns={plus:'coverage',other:'control_coverage'}).reset_index()
                views.append(values.rename(columns={field:'stratum'}).assign(axis=field,method=plus,control=other))
    frame = pd.concat(views,ignore_index=True)
    frame.to_csv(out/'directional_classes.csv',index=False)
    group = ['arm','method','control','axis','stratum']
    means = ['delta','coverage','control_coverage']
    db = frame.groupby(group+['db'])[means].mean()
    overall = db.groupby(group).mean().where(db.groupby(group).count().eq(2))
    counts = frame.groupby(group)[['groups','images','regions','won','lost']].sum()
    counts.join(overall).join(frame.groupby(group).agg(classes=('category','nunique'),libraries=('db','nunique'))).reset_index().to_csv(
                out/'directional.csv',index=False)


def main():
    start = t0()
    software = snapshot(new_id())
    with configured() as engine:
        cert = engine.require('quality')
        jobs = engine.plans('quality')
    scope,pixels = inputs()
    assert read(STUDY/'scored/score.json')['protocol']==cert['protocol']
    out = STUDY/'tables'
    exact = replay_ap()
    groups = {m:('Q' if not spec['k'] else f"K{spec['k']}") for m,spec in METHODS.items()}
    images = summary(STUDY,scope,groups,PAIRS,METHODS)
    paired,main = contrasts(out,PRIMARY)
    angular_support(main,paired).to_csv(out/'angular_support.csv',index=False)
    a,d,unchanged = gather(jobs,scope,images)
    print('unshifted complete replays',unchanged,flush=True)
    cells = ['arm','db','category','kind']
    data_cols = [v for v in a.columns if v.startswith('a_') and '_power_rel' not in v]
    means = a.groupby(cells+['group'])[data_cols].mean().groupby(cells).mean()
    stats = a.groupby(cells).agg(images=('uid','size'),groups=('group','nunique'),
                max_relative_error=('worst_relative','max'))
    stats.join(means).reset_index().to_csv(out/'angular_checks.csv',index=False)
    nll = normal_evidence(d,out)
    shape_effect(a,pd.read_pickle(STUDY/'scored/regions.pkl'),pixels,out)
    combined = []
    for arm in ARMS:
        for k in (4,16):
            for pos in ('Same','Align'):
                m = f'K{k}dep{pos}Full'
                fixed = bool(main.loc[(arm,m),'fixed_all'])
                normal = bool(nll.loc[(arm,k,pos)])
                combined.append(dict(arm=arm,method=m,k=k,position=pos,heldout_both=normal,
                                     fixed_all=fixed,mechanism=normal and fixed))
    pd.DataFrame(combined).to_csv(out/'joint_support.csv',index=False)
    files = {p.name:sha(p) for p in sorted(out.glob('*.csv'))}
    write(out/'metrics.json',dict(files=files,execution=elapsed(start),cmd=sys.argv,
          protocol=cert['protocol'],input=sha(STUDY/'scored/score.json'),source=software,
          parent_pixel=PIXEL_PARENT,exact_ap=exact,unchanged=unchanged,ring_error=a.worst_relative.max()))
    print('verified',len(files),elapsed(start),flush=True)


if __name__=='__main__':
    main()
