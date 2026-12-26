"""No actual labels. Exercise direction, uncertainty and gating guards for all contrasts."""
import numpy as np
import pandas as pd
import pytest
from expansion.interpret import contrasts,ENDPOINTS
from signalops.provenance import ARMS


def fake(tmp, *, veto=False):
    cats = [('a2','vial'),('a2','a'),('a2','b'),('a2','c'),('real','d'),('real','e'),('real','f')]
    pairs,classes,weak = [],[],[]
    for arm in ARMS:
        for db,cat in cats:
            for method in ('A','B','C'):
                diff = .1 if method=='A' else 0.
                values = dict.fromkeys(ENDPOINTS,0.)
                values.update(coverage=.1+diff,miss=.5-diff,gated_actual=.02,gated_coverage=diff,
                              false_open=.02 if method=='A' else 0)
                classes.append(dict(arm=arm,area=10,hot=1,category=cat,db=db,method=method,**values))
        for c in ('B','C'):
            identity = dict(arm=arm,area=10,method='A',control=c)
            change = dict.fromkeys(ENDPOINTS,0.)
            change.update(coverage=.1,miss=-.1,gated_coverage=.1,false_open=.02)
            for metric,delta in change.items():
                missing = arm=='L' and c=='C' and veto
                pairs.append(dict(**identity,metric=metric,delta=delta,ci_low=np.nan if missing else delta-.02,
                                  ci_high=np.nan if missing else delta+.02,paired_groups=20,bootstrap_valid=2000,
                                  candidate_mean=.2,opponent_mean=.1,change_groups=10,group_increased=10,
                                  group_decreased=0,group_tied=10,status='eligible'))
            weak.append(dict(**identity,category='vial',metric='coverage',paired_groups=1,without_class_delta=.1))
    for table,name in [(pairs,'paired'),(classes,'class_metrics'),(weak,'weak')]:
        pd.DataFrame(table).to_csv(tmp/(name+'.csv'),index=False)


def test_all_and_veto(tmp_path):
    for veto in (True,False):
        fake(tmp_path,veto=veto)
        p,q = contrasts(tmp_path,{'A':['B','C']})
        assert p.fixed_support.sum()==8-int(veto)
        assert q.fixed_all.sum()==q.gated_all.sum()==4-int(veto)
        assert not q.loc[('L','A'),'fixed_all']==veto
        assert q.n_controls.eq(2).all() and p.better_classes.eq(7).all()
        assert np.isnan(q.loc[('L','A'),'least_lower'])==veto


def test_comparability(tmp_path):
    fake(tmp_path)
    p,q = contrasts(tmp_path,{})
    assert q is None and len(p)==8
    v = pd.read_csv(tmp_path/'class_metrics.csv')
    v.loc[0,'coverage'] = 0.
    v.to_csv(tmp_path/'class_metrics.csv',index=False)
    with pytest.raises(AssertionError):
        contrasts(tmp_path,{})
