"""Unit tests for post-seal diagnostics, using synthetic pixels and train-only diagnostics."""
import numpy as np
import pandas as pd
import pytest
import torch

from signalops.spectral import Spectral
from mechanism import angular,dependence
from mechanism.analysis import dependency_check,angular_check,morph,direction_bin,normal_evidence


def box(mask):
    return np.pad(mask,((1,0),(1,0))).cumsum(0).cumsum(1)


def test_normal_geometry():
    for mask,expected in [(np.ones((1,15)),(-1,0)),(np.ones((15,1)),(1,0)),
                          (np.eye(15),(0,-1)),(np.eye(15)[::-1],(0,1))]:
        flag,x,y = morph(box(mask),1,1)
        assert flag
        np.testing.assert_allclose([x,y],expected,atol=1e-12)
        assert direction_bin(x,y,x,y,flag)=='aligned'
        assert direction_bin(-x,-y,x,y,flag)=='other_direction'
        assert direction_bin(0,.0001,x,y,flag)=='unclear'
    assert not morph(box(np.ones((1,8))),1,1)[0]
    assert not morph(box(np.eye(1)),1,1)[0]
    assert not morph(box(np.ones((10,10))),1,1)[0]
    flag,x,y = morph(box(np.eye(15)),2,1)
    assert flag
    np.testing.assert_allclose([x,y],[-.6,-.8],atol=1e-12)


def test_diagnostics(tmp_path):
    rng = np.random.default_rng(123)
    q,*images = [Spectral(torch.from_numpy(rng.random((3,50,70),dtype=np.float32))) for _ in range(5)]
    _,d = angular.compute(list(angular.SPECS),q)
    assert angular_check(d)<1e-5
    with pytest.raises(AssertionError):
        angular_check(dict(d,a_APlus_r03_power_rel=.02))
    refs = [dependence.prepare(f) for f in images]
    rows = []
    for pos in ('Same','Align'):
        wanted = [m for m in dependence.SPECS if m.startswith('K4dep'+pos)]
        for held in (False,True):
            _,diag = dependence.compute(wanted,q,refs[:4-int(held)])
            dependency_check(diag,4,held)
            with pytest.raises(AssertionError):
                dependency_check(dict(diag,reg_failed=50),4,held)
            if held:
                for db in ('a2','real'):
                    for c in (1,2):
                        for i in range(4):
                            rows.append(dict(**diag,arm='M',k=4,db=db,category=db+str(c),kind='loo',
                                             uid=str(i),group=str(i),ref_index=i+1))
    v = normal_evidence(pd.DataFrame(rows),tmp_path)
    assert len(v)==2
    df = pd.read_csv(tmp_path/'normal_loss.csv')
    assert df.categories.eq(2).all() and df.folds.eq(8).all()


def test_two_boundary_rules():
    from mechanism.analysis import angular_support
    items = []
    for a in 'LMHN':
        for p in ('A','ATaper'):
            passes = a=='H' or (a=='L' and p=='A')
            items.append(dict(arm=a,method=p+'Plus',control=p+'Minus',fixed_all=passes,
                              gated_all=False,delta=.01 if passes else -.01,status='eligible',
                              ci_high=-.001 if a=='N' else .03,miss=.01,
                              a2=-.01,real=-.01,without_vial=-.01))
    table = pd.DataFrame(items)
    out = angular_support(table.set_index(['arm','method']),table.set_index(['arm','method','control']))
    assert list(out.arm)=='L M H N'.split()
    assert list(out.both)==[False,False,True,False]
    assert list(out.boundary_sensitive)==[True,False,False,False]
    assert list(out.observed_negative)==[True,True,False,True]
    assert list(out.both_negative)==[False,False,False,True]
