import numpy as np
import pytest
import torch

from explore import runner as old,worker
from signalops.spectral import Spectral
from expansion import modes
from sifting import runner,operators
from sifting.analysis import classify,signature
from sifting.catalog import METHODS,BASE,PACKS,TIMERS,PAIRS,PRIMARY
from sifting.worker import configured


def test_scope():
    origin = old.METHODS,old.STUDY,worker.bands,worker.PACKS
    with pytest.raises(ArithmeticError):
        with runner.configured() as bus,configured() as svc:
            assert bus.METHODS==svc.METHODS==METHODS and svc.bands==operators
            assert set(svc.PACKS)==set(PACKS) and set(bus.TIMERS)==set(TIMERS)
            assert all(m['k']==0 for m in svc.METHODS.values())
            assert len(PAIRS)==56 and len(METHODS)==24 and len(PRIMARY)==2
            raise ArithmeticError('interrupted')
    assert origin==(old.METHODS,old.STUDY,worker.bands,worker.PACKS)


def test_controls_and_singletons():
    x = torch.from_numpy(np.random.default_rng(19).random((3,84,97),dtype=np.float32))
    with configured() as svc:
        for group in PACKS.values():
            packet,d,_ = svc.responses(group,Spectral(x.clone()),None)
            for name in group:
                one,_,_ = svc.responses([name],Spectral(x.clone()),None,audit=False)
                assert torch.equal(packet[name],one[name])
            if group[0]=='BFull':
                original,_ = modes.compute('BEMD',Spectral(x.clone()))
                assert torch.equal(original['BEMD'],packet['BFull'])
            if group[0] in BASE:
                direct = Spectral(x.clone()).maps(set(group))
                assert all(torch.equal(packet[m],direct[m]) for m in set(direct)&set(group))


def test_not_enough():
    row = dict(status='eligible',ci_low=.001)
    weak = [dict(without_class_delta=.005)]
    sides = dict(a2=.02,real=.03)
    assert classify(row,weak,sides,0)
    assert not classify(row,weak,sides,.001)
    assert not classify(row,weak,dict(a2=-.001,real=.03),-.2)
    assert not classify(dict(row,status='too-few-change-groups'),weak,sides,0)
    assert not classify(row,[dict(without_class_delta=0)],sides,0)


def test_calibration_and_query_signature():
    a = dict(effective='e',scores={'BEMD':1.})
    assert signature(a,'BEMD')==('e',1.)
    b = dict(effective='e',methods={'BFull':dict(score=1.,map_sha256='sha',empty=False,windows=[[0]],integrals=[1,2])})
    assert signature(b,'BFull')==('e',1.,'sha',False,[[0]])


def test_paired_stops():
    import pandas as pd
    from sifting.analysis import paired_stops
    rows = []
    for i,(a,b,c) in enumerate([(True,False,False),(True,True,False),
                                (True,True,True),(False,False,False)]):
        row = dict(arm='N',db='a2',category='rice',kind='tiny',group=str(i),
                   b_full_sift_limit=a,b_long_sift_limit=b,b_long_degenerate=c,
                   b_long_converged=False if b else True,extended_windows_changed=i==1)
        for p,limit in [('full',a),('long',b)]:
            row[f'b_{p}_m1_stop']='sift_limit' if limit else 'tolerance'
            row[f'b_{p}_m2_stop']='empty_mode' if p=='long' and c else 'tolerance'
            row[f'b_{p}_m3_stop']='not_run' if p=='long' and c else 'tolerance'
        rows.append(row)
    rows.append(dict(rows[-1],kind='cal',extended_windows_changed=None,b_long_converged=None,
                     b_long_degenerate=True,b_long_m3_stop='empty_mode'))
    result = paired_stops(pd.DataFrame(rows))
    g = result[result.b_full_sift_limit].iloc[0]
    assert (g.images,g.long_converged,g.long_capped,g.long_capped_complete,g.long_incomplete)==(3,1,2,1,1)
    assert g.long_m2_empty_mode==g.long_m3_not_run==g.extended_windows_changed==1
    assert result.windows_scored.sum()==4
