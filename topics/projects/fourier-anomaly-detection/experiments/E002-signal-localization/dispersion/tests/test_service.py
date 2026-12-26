import numpy as np
import pandas as pd
import pytest
import torch

from signalops.spectral import Spectral
from explore import worker,runner
from dispersion import runner as readout
from dispersion.analysis import inversions,robust,light_checks
from dispersion.catalog import PACKS,METHODS,PAIRS,TIMERS
from dispersion.worker import configured,evaluate


def test_runner_bindings():
    initial = (worker.once,worker.pilot,worker.quality,worker.METHODS,runner.METHODS)
    with pytest.raises(ValueError):
        with readout.configured() as engine,configured() as scoped:
            assert scoped.METHODS==engine.METHODS==METHODS and scoped.PACKS==PACKS
            assert engine.TIMERS==TIMERS and len(PAIRS)==12
            raise ValueError()
    assert initial==(worker.once,worker.pilot,worker.quality,worker.METHODS,runner.METHODS)


def test_constant_and_nonconstant():
    x = torch.from_numpy(np.random.default_rng(42).random((3,72,80),dtype=np.float32))
    for image in (x,torch.zeros_like(x)):
        maps,scores,d = evaluate(PACKS['PhiD'],Spectral(image))
        assert maps.keys()==scores.keys()==set(METHODS)
        assert scores['Q11']==d['d_phi_top']
        assert scores['PhiD']==d['d_phi_dispersion']


def test_gate_evidence():
    row = dict(status='eligible',change_groups=5,ci_low=.001,a2=.05,real=.002,without_vial=.006,
               rank_change=.02,rank_change_without_vial=.005,gated_actual=-.0001,false_open=.02)
    assert robust(row)
    for field in ['a2','real','without_vial','rank_change','rank_change_without_vial','ci_low','change_groups']:
        assert not robust(dict(row,**{field:0}))
    assert not robust(dict(row,gated_actual=.00001))
    assert not robust(dict(row,false_open=.0201))


def test_reversal_and_light():
    assert inversions([(0.,0.),(1.,.5),(2.,1/3),(1.,.5)])==2
    with pytest.raises(AssertionError):
        inversions([(1,.5),(2,.5)])
    rows = []
    for category,ratio in [('a',.2),('b',.5),('c',float('nan'))]:
        for name,r,s in [('PhiD',.6,ratio),('Q11',.4,.3)]:
            rows.extend([dict(category=category,arm='M',method=name,light='standard',paired_light='alt',coverage_rank=r),
                         dict(category=category,arm='M',method=name,light='alt',paired_light='standard',coverage_rank=s)])
    assert light_checks(pd.DataFrame(rows),'PhiD','Q11','M')==(2,1)
