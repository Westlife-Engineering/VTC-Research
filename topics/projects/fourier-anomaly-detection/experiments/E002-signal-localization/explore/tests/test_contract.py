"""Match all query-side computations to their single-method timing paths."""
import pandas as pd
import pytest
import torch

from signalops.spectral import Spectral
from expansion import worker as raw
from explore import catalog,context,worker
from explore.starting_points import mean


def test_equal_two_database_weighting_for_group_arrays():
    # Database A contains one rare high class and one frequent low class.
    index = [('a2','a','one')]+[('a2','b',str(i)) for i in range(10)]+[('real','c','one')]
    v = pd.Series([1]+[0]*11,index=pd.MultiIndex.from_tuples(index,names=['db','category','group']))
    assert mean(v)==0.25


def test_scope_and_contrast_closure():
    assert len(catalog.METHODS)==78 and len(catalog.PACKS)==23
    assert len(catalog.PRIMARY)==18 and len(set(catalog.PAIRS))==321
    assert set(catalog.METHODS)==set.union(*(set(v) for v in catalog.TIMERS.values()))
    for a,b in catalog.PAIRS:
        assert any(a in v and b in v for v in catalog.TIMERS.values())
        assert catalog.METHODS[a]['k']==catalog.METHODS[b]['k']


@pytest.mark.parametrize('constant',[False,True])
def test_complete_quality_timer_parity(constant):
    def sample(i):
        if constant:
            return Spectral(torch.full((3,121,179),0.5))
        return Spectral(torch.rand((3,121,179),generator=torch.Generator().manual_seed(1287+i)))
    for op,names in catalog.PACKS.items():
        k=catalog.METHODS[op]['k']
        refs=[sample(i+1) for i in range(k)]
        if op in context.SPECS:
            model=[context.prepare(r) for r in refs]
        else:
            model=raw.fit(op,refs,[str(i) for i in range(k)],False)[0]
        data,_,_=worker.responses(names,sample(0),model)
        assert set(data)==set(names)
        for m in names:
            single=worker.responses([m],sample(0),model,audit=False)[0]
            assert torch.equal(data[m],single[m]),m
            if constant:
                assert not data[m].any(),m
