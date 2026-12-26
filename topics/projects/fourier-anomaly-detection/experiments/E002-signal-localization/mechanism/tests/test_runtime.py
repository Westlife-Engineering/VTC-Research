"""The old roster must be restored and the existing controls must be unmodified."""
import numpy as np
import pytest
import torch

from explore import runner as old,worker
from signalops.spectral import Spectral
from signalops.relational import Relational
from mechanism import runner
from mechanism.catalog import PACKS,METHODS,PRIMARY,TIMERS,PAIRS,NORMAL,CONTROLS
from mechanism.worker import configured


def test_reset():
    runner_before = old.STUDY,old.METHODS,old.plan,old.protocol,old.snapshot
    worker_before = worker.context,worker.responses,worker.PACKS,worker.bands
    with pytest.raises(RuntimeError):
        with runner.configured() as r,configured() as w:
            assert r.METHODS is w.METHODS is METHODS
            assert r.STUDY.name=='mechanism'
            assert r.STUDY!=runner_before[0] and r.snapshot!=runner_before[-1]
            assert r.PACKS==w.PACKS==PACKS
            assert w.context.__name__=='mechanism.dependence'
            raise RuntimeError('interrupt')
    assert runner_before==(old.STUDY,old.METHODS,old.plan,old.protocol,old.snapshot)
    assert worker_before==(worker.context,worker.responses,worker.PACKS,worker.bands)


def test_permissions():
    assert len(PACKS)==13 and len(PRIMARY)==6 and len(TIMERS)==3
    assert sum(len(v) for v in PRIMARY.values())==32
    assert sum(len(v) for v in PACKS.values())==39
    assert all(METHODS[k]['k']==METHODS[r]['k'] for k,r in PAIRS)
    assert all(any(m in group and r in group for group in TIMERS.values()) for m,r in PAIRS)


@pytest.mark.parametrize('pos',['Same','Align'])
def test_identical_calls(pos):
    rng = np.random.default_rng(73)
    rgb = torch.from_numpy(rng.random((3,89,133),dtype=np.float32))
    with configured() as w:
        refs = [w.context.prepare(Spectral(torch.roll(rgb,(i%3,i%5),dims=(1,2)))) for i in range(4)]
        group = PACKS['K4dep'+pos+'Full']
        outputs,diag,_ = w.responses(group,Spectral(rgb.clone()),refs)
        assert diag['references']==4 and diag['position']==pos
        for name in group:
            single,_,_ = w.responses([name],Spectral(rgb.clone()),refs,audit=False)
            assert torch.equal(outputs[name],single[name])
        assert all(torch.isfinite(t).all() and t.min()>=0 for t in outputs.values())


def test_unchanged_controls():
    query = torch.from_numpy(np.random.default_rng(11).random((3,97,115),dtype=np.float32))
    with configured() as w:
        for names in (PACKS['Q01'],PACKS['Q11']):
            q = Spectral(query.clone())
            original = q.maps(set(names))
            original.update(Relational(q,None).maps(set(names)))
            actual,_,_ = w.responses(names,Spectral(query.clone()),None)
            assert set(actual)==set(names)
            for m in names:
                assert m in CONTROLS and m not in NORMAL
                assert torch.equal(original[m],actual[m])
        outputs,diag,_ = w.responses(PACKS['APlus'],Spectral(query.clone()),None)
        assert set(outputs)==set(PACKS['APlus']) and 'a_axis_cos2' in diag
        for m,v in outputs.items():
            single,_,_ = w.responses([m],Spectral(query.clone()),None,audit=False)
            assert torch.equal(single[m],v)
