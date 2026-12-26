"""No image IO. Synthetic balanced and broken condition rosters."""
import numpy as np
import pandas as pd
import pytest

from illumination import analysis,replay
from illumination.run import COUNTS,LEVELS


def synthetic():
    samples = []
    for c,(_,n,t,o,l) in COUNTS.items():
        for k,count in [('normal',n),('tiny',t),('other',o)]:
            for g in range(count):
                name = f'{c}-{k}-{g}'
                for light in LEVELS[:l]:
                    samples.append(dict(uid=name+'-'+light,category=c,group=name,light=light,kind=k,stratum=k,db='a2'))
    return pd.DataFrame(samples+[dict(uid=str(k),db='real') for k in range(384)]).set_index('uid')


def panel():
    data = replay.roster_check(synthetic())
    data = data[data.kind.ne('other')].reset_index()
    idx = np.arange(len(data))
    lit = data.light.ne('standard')
    tiny = data.kind.eq('tiny')
    data['arm'] = 'L'
    data['method'] = 'sim'
    data['score'] = lit.astype(float)+(idx%3)*.25
    data['threshold'] = .5
    data['opened'] = (data.score>.5).astype(int)
    data['miss'] = ((idx%3)==0).astype(float)*tiny.where(tiny).astype(float)
    data['coverage'] = np.where(tiny,(idx%3)/2,np.nan)
    data['expected'] = .25+data.coverage/2
    return data


def test_fixed_order_strict_equality_and_immutable_decisions():
    cals = [dict(scores={'X':k*1.0}) for k in range(21)]
    extra = [dict(uid=str(k),methods={'X':dict(score=v,windows=[
        [5,10,9,10,11,12,13],[10,10,0,1,2,3,4],[20,10,5,6,7,8,9]])})
        for k,v in enumerate([19.,20.,20.00001])]
    values = list(replay.decisions(cals+extra,21,'X',20.))
    assert [r[-1] for r in values]==[0,0,1]
    assert values[0][1:6]==[0,1,2,3,4]
    with pytest.raises(AssertionError):
        list(replay.decisions(cals+extra,21,'X',19.))
    extra[-1]['methods']['X']['score']=np.nan
    with pytest.raises(AssertionError):
        list(replay.decisions(cals+extra,21,'X',20.))


@pytest.mark.parametrize('error',['duplicate','mix','wrong_level','wrong_class'])
def test_scenes_cannot_change_or_duplicate_labels(error):
    t = synthetic()
    assert len(replay.roster_check(t))==542
    if error=='duplicate':
        t.iloc[0,t.columns.get_loc('light')]='shift_2'
    elif error=='mix':
        t.iloc[0,t.columns.get_loc('kind')]='tiny'
    elif error=='wrong_level':
        t.iloc[0,t.columns.get_loc('light')]='shift_4'
    else:
        t.iloc[0,t.columns.get_loc('category')]='rice'
    with pytest.raises(AssertionError):
        replay.roster_check(t)


def test_numerator_and_domain_integrity():
    images = pd.DataFrame([dict(arm='L',method='X',uid='test',kind='tiny',coverage=.5,miss=0,pixels=9,regions=2)])
    def domains(count):
        return pd.DataFrame([dict(arm='L',method='X',uid='test',draws=1,component=i,pixels=4+i,covered=h,ge50=v)
                             for i,(h,v) in enumerate([(count,1),(2,0)])])
    replay.confirm_regions(domains(2),images)
    with pytest.raises(AssertionError):
        replay.confirm_regions(domains(1),images)
    with pytest.raises(AssertionError):
        replay.confirm_regions(domains(2).iloc[:1],images)


def test_original_scenes_are_the_only_resampling_units():
    data = panel().sample(frac=1,random_state=1)
    results = analysis.lights(data)
    assert len(results)==21 and (results.normal_01==results.normal_n).all()
    cls,main = analysis.aggregates(results)
    audit = analysis.support(data,cls,main).set_index('metric')
    assert len(audit)==7 and audit.bootstrap_error.max()<1.e-12
    assert audit.loc['normal_open','groups']==27 and audit.loc['tiny_open','groups']==35
    assert audit.loc['normal_open','delta']==1 and audit.loc['tiny_open','delta']==1
    assert audit.loc['normal_open','status']=='degenerate-bootstrap' and pd.isna(audit.loc['normal_open','ci_low'])
    assert audit.loc['tiny_open','classes_up']==4
    for k in ('gated','gated_expected'):
        suffix = k[5:]
        assert abs(main.loc[('L','sim'),'gate'+suffix]+main.loc[('L','sim'),'position'+suffix]-audit.loc[k,'delta'])<1.e-12
    vals = pd.Series([0.,0.,0.,1.],index=pd.MultiIndex.from_tuples([(c,i,'tiny') for i,c in enumerate(COUNTS)],
                                                              names=analysis.SUBJECT))
    assert analysis.paired(vals)['status']=='too-few-change-groups'
