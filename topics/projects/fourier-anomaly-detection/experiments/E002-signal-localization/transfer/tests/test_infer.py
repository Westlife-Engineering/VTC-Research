"""Non-research synthetic panels, clustered denominators, missing classes and gate regressions."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from transfer import aggregate, decide, infer, stage


def simulated():
    methods=['Q01','Q11','Harmonic','Q19','Trial']
    images,regions,classes,labels=[],[],[],[]
    for db,nc in [('visa',2),('real',3),('ad',2),('ksdd2',1)]:
        for c in range(nc):
            cat='fruit'+str(c)
            base=db+'-'+cat
            for i in range(10):
                uid=base+str(i)
                positive=i<8
                tiny=positive and i<7 and (db,c)!=('ad',1)
                # The first two pictures form one group.
                gt=1 if tiny else 32 if positive else 0
                labels.append(dict(uid=uid,db=db,category=cat,group=base+str(max(1,i)),
                    width=100,height=100,pixels=gt,tiny=tiny,positive=positive,very_small=tiny,
                    texture=.2,texture_cut=.1,high_texture=True,
                    stratum='tiny' if tiny else 'other' if positive else 'normal'))
                for m in methods:
                    good=(m=='Q11' and (i%2 or db=='real')) or (m=='Trial' and i!=2)
                    main=float(good) if positive else None
                    miss=float(not good) if positive else None
                    rank=main if tiny else None
                    for arm in 'LMHN':
                        identity=dict(uid=uid,method=m,arm=arm)
                        images.append(dict(**identity,coverage=main,miss=miss,first=main,region_miss=miss,
                            cov5=main,cov20=main,top01=rank,auc_bg=rank,score=float(good),
                            threshold=.5,opened=int(good),empty=0))
                        if tiny:
                            regions.append(dict(**identity,component=1,pixels=gt,edge=0,shape='compact',
                                aspect=1.,thickness=1.,covered=int(good),miss=int(not good),auc_bg=rank,top01=rank))
            for m in methods:
                for arm in 'LMHN':
                    classes.append(dict(db=db,category=cat,method=m,arm=arm,ap=.35,n=10,pixels=10**5,
                        positive=sum(item['pixels'] for item in labels[-10:]),threshold=.5))
    return methods,{k:pd.DataFrame(v) for k,v in dict(images=images,regions=regions,classes=classes,labels=labels).items()}


def test_complete_transfer():
    methods,sets=simulated()
    aggregate.validate(sets,methods)
    x,labels=infer.metric_table(sets)
    classes,macro=infer.means(sets,x,labels)
    assert len(classes)==8*4*len(methods)
    assert len(macro)==5*4*len(methods)
    assert len(classes[classes.coverage.isna()])==4*len(methods)
    cand=dict(method='Trial',parent='Q11',stage='A2')
    rows=infer.contrasts('C',x,labels,methods,[cand],macro,2)
    assert len([r for r in rows if r['formal']])==4
    assert all((r['bonferroni_m']==4)==r['formal'] for r in rows)
    get=decide.lookup(rows)
    # In VisA two members of one group contribute (.0+1.)/2, and 2 wins in five remaining groups.
    assert get('Q11','Q01',db='visa')['delta']==pytest.approx(2.5/6)
    assert get('Q11','Q01',db='main')['delta']==pytest.approx((1+2.5/6)/2)
    assert get('Q11','Q01',db='ksdd2')['status']=='too-few-classes'
    assert get('Q11','Q01',db='ad')['paired_images']==7
    assert get('Q11','Q01',db='ad')['paired_groups']==6
    assert get('Q11','Q01','all_coverage',db='ad')['paired_images']==16
    assert get('Q11','Q01','false_open',db='real')['paired_groups']==6
    assert get('Q11','Q01','gated_actual',db='visa')['paired_groups']==18
    confirmed=decide.final(rows,cand)
    assert confirmed['confirm'][0]['passes']
    assert not confirmed['confirm'][1]['passes']
    assert json.loads(json.dumps(confirmed))==confirmed
    transitions=infer.transitions(sets,labels,infer.comparisons(methods,[cand]))
    assert (transitions[['neither','lost','gained','both']].sum(axis=1)==transitions.regions).all()
    assert set(infer.strata(sets,labels).attribute)=={'edge','high_texture','shape','very_small','multiple'}


def test_bad_panels_rejected():
    methods,sets=simulated()
    sets['images'].loc[0,'score']=2.
    with pytest.raises(AssertionError):
        aggregate.validate(sets,methods)
    methods,sets=simulated()
    sets['regions'].loc[0,'pixels']=5
    with pytest.raises(AssertionError):
        aggregate.validate(sets,methods)


def row(m,c,d,k='coverage',n=5,worst=.003,db='real',arm='M'):
    return dict(db=db,arm=arm,method=m,control=c,delta=d,metric=k,paired_groups=50,
                change_groups=n,worst_omission=worst)


def test_gates_cannot_promote_controls():
    candidate=dict(method='One',parent='Q11',stage='A2')
    second=dict(method='Two',parent='Harmonic',stage='A1')
    data=[row('One','Q11',.01),row('One','Q11',0.,'miss'),row('One','Q19',0.),
          row('Two','Harmonic',.05,worst=.002),row('Two','Harmonic',-.02,'miss')]
    assert decide.screen(data,[candidate,second],'A')['selected']==candidate
    data[0]['worst_omission']=0.
    assert decide.screen(data,[candidate,second],'A')['selected']==second
    assert decide.screen(data,[candidate],'B')['selected'] is None
    data[2]['delta']=.003
    assert decide.screen(data,[candidate],'B')['selected']==candidate
    data[0]['change_groups']=4
    assert decide.screen(data,[candidate],'B')['selected'] is None
    data[0]['change_groups']=5
    data[1]['delta']=.000001
    assert decide.screen(data,[candidate],'B')['selected'] is None
    with pytest.raises(ValueError):
        decide.screen(data,[candidate,second],'B')
    with pytest.raises(ValueError):
        decide.screen(data,[candidate],'C')
    assert decide.screen(data,[],'A')['selected'] is None
    assert len(decide.family(None))==2
    assert len(decide.family(dict(method='trial',parent='Q19')))==3


def test_predefined_triggers():
    data=[row(m,c,.01) for m in ('Harmonic','Q11') for c in [decide.SPATIAL,*decide.STRENGTH]]
    data.extend([row('Harmonic',decide.SHIFT,.01,'top01'),
                 row('Harmonic',decide.WEIGHT,0.,'miss'),row('Harmonic',decide.SPATIAL,0.,'miss')])
    assert not decide.triggers(data)['trigger_a1'] and not decide.triggers(data)['trigger_a2']
    data[-1]['delta']=.02
    assert decide.triggers(data)['trigger_a1'] and not decide.triggers(data)['trigger_a2']
    data[0]['delta']=-.02
    assert decide.triggers(data)['trigger_a2']
    data[-3]['delta']=0.
    assert not decide.triggers(data)['trigger_a1']
    with pytest.raises(ValueError):
        decide.triggers(data+data[:1])


def test_no_label_side_channel():
    frames=dict(uid='a'*64,width=200,height=300,sha256='f'*64,rgb='c'*64,
                arms={'M':dict(size=[135,210],effective='b'*64)})
    k=stage.key(frames,'M')
    req=stage.packet(dict(stage='A0'),'quality','real/test','M',['Q01'],[k],[k])['request']
    assert set(req)=={'round','arm','size','methods','protocol','support','queries'}
    assert set(k)=={'uid','rgb','sha256','width','height','size','effective'}
    assert req['size']==[135,210]
    assert 'real' not in str(req)


def test_class_without_tiny_keeps_numeric_missing_values():
    methods,sets=simulated()
    x=sets['images'].merge(sets['labels'][['uid','db','category']],on='uid')
    pieces=[]
    for _,table in x.groupby(['db','category','arm']):
        data=table[sets['images'].columns].astype(object)
        rows=data.where(data.notna(),None).to_dict('records')
        pieces.append(aggregate.typed_images(rows))
    sets['images']=pd.concat(pieces,ignore_index=True)
    aggregate.validate(sets,methods)
    assert sets['images'].top01.dtype==sets['images'].auc_bg.dtype==np.float64
    assert sets['images'].top01.isna().any()


def test_sensitivity_matches_scored_keys_and_preserves_weights():
    from transfer import sensitivity
    methods,sets=simulated()
    regions=sets['regions'].loc[sets['regions'].arm=='M']
    rows=regions[['uid','method','covered','miss']].rename(columns={'covered':'coverage'}).reset_index(drop=True)
    for key in ('coverage','miss'):
        for prefix in ('expected_','min_','max_'):
            rows[prefix+key]=rows[key]
    rows=rows.assign(ambiguous=False,ceiling=1.,random_coverage=.1,random_miss=.9,domains=1)
    tables=sensitivity.summarize(rows,sets,methods,[dict(method='Trial',parent='Q11',stage='A2')])
    table=tables['ties'].set_index(['db','method'])
    assert table.at[('main','Q11'),'expected_coverage']==pytest.approx((1+2.5/6)/2)
    assert not table.ambiguous.any()
    rows.loc[0,'miss']=1-rows.loc[0,'miss']
    with pytest.raises(AssertionError):
        sensitivity.summarize(rows,sets,methods,[])


def test_descriptive_double_differences_and_conditional_counts():
    from transfer import diagnostics
    methods,sets=simulated()
    variants=['RingPhase','RingShift','BoxPhase','RingLap','LapEnergy','RingChroma','Q06','HarmonicShift']
    for key in ['images','regions','classes']:
        base=sets[key]
        sets[key]=pd.concat([base]+[base[base.method==('Trial' if v=='RingPhase' else 'Q01')].assign(method=v)
                                    for v in variants],ignore_index=True)
    methods=methods+variants
    aggregate.validate(sets,methods)
    high,cl=diagnostics.high_recall(sets)
    assert high.high.sum()==cl.high_covered.sum()
    cc=diagnostics.conditional(sets,methods)
    assert (cc.high==cc[['neither','lost','gained','both']].sum(axis=1)).all()
    assert (cc.recovered_from_miss<=cc.gained).all()
    double=diagnostics.interactions(sets)
    x,labels=infer.metric_table(sets)
    _,means=infer.means(sets,x,labels)
    M=means[means.arm=='M'].set_index(['db','method'])
    expected=M.at[('main','RingPhase'),'coverage']-M.at[('main','Q11'),'coverage']
    got=double.query("db=='main' and arm=='M' and metric=='coverage'")
    assert len(got)==2 and np.allclose(got.delta,expected)


def test_product_sensitivity_does_not_reweight_by_fold_or_library_size():
    from transfer import products
    m,s=simulated()
    x,lab=infer.metric_table(s)
    classes,_=infer.means(s,x,lab)
    c=classes.assign(fold='C')
    extra=c[c.db=='real'].copy()
    a=extra.assign(fold='A',category='a'+extra.category.astype(str))
    b=extra[extra.category=='fruit0'].assign(fold='B',category='b')
    b.loc[b.method=='Q11','coverage']=0.
    # The six planned contrasts require two additional controls.
    joined=pd.concat([a,b,c],ignore_index=True)
    baseline=joined[joined.method=='Q01']
    test=pd.concat([joined]+[baseline.assign(method=k) for k in ['Q06','HarmonicShift','HarmonicWeight']])
    rows=products.panel(test)
    out=rows.query("method=='Q11' and control=='Q01' and metric=='coverage'").set_index('sample')
    assert out.at['BC-real','delta']==.75
    assert out.at['ABC-real','delta']==pytest.approx(6/7)
    assert out.at['C-main','delta']==pytest.approx((1+2.5/6)/2)
    assert out.at['C-ksdd2','draws']==0
    assert pd.isna(out.at['C-ksdd2','product_low'])
    assert (out.increased+out.decreased+out.tied==out.classes).all()
