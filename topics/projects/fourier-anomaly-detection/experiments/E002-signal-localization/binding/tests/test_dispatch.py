"""Anonymous dispatch and post-window estimands, without access to real sample IDs."""
import numpy as np
import pandas as pd
import pytest
import torch

from binding import catalog as c,worker,permutation as p,spectralring as s,interference as i
from binding.effects import derive,rotations
from explore import worker as old
from signalops.spectral import Spectral


def image(k):
    return Spectral(torch.rand((3,81,117),generator=torch.Generator().manual_seed(k)))


def test_restored():
    prev = (old.reference,old.responses,old.context,old.bands,old.pilot)
    with pytest.raises(ValueError):
        with worker.configured():
            with worker.select(['K4findFReadF']):
                assert old.context==s
                raise ValueError
    assert (old.reference,old.responses,old.context,old.bands,old.pilot)==prev


def test_cost_and_assignment():
    assert len(c.PACKS)==39 and len(c.PAIRS)==374
    assert sorted(m for v in c.TIMERS.values() for m in v)==sorted(c.METHODS)
    assert len(c.REPEATED)==28 and len(c.NORMAL)==6
    assert len(c.PRIMARY)==10 and all('perm' not in m for m in c.PRIMARY)
    assert len(c.CONTROLS)==7
    assert set(c.METHODS)=={x for pair in c.PAIRS for x in pair}
    assert all('perm' not in m or len(c.METHODS[m]['controls'])==2 for m in c.METHODS)


def test_packet_vs_solo():
    with worker.configured() as rt:
        refs = [image(1+j) for j in range(16)]
        models = {module:[module.prepare(v) for v in refs] for module in (p,s)}
        for m,g in c.PACKS.items():
            if m in c.NORMAL:
                continue
            k = c.METHODS[m]['k']
            with worker.select(g):
                model = models[rt.context][:k] if k else None
            query = image(100)
            maps,diag,match = rt.responses(g,query,model)
            assert set(maps)==set(g) and match is None
            assert rt.context==p
            if m in i.SINGLES or m in i.FUSIONS:
                assert len(diag)==12 and 0<=diag['i_cross_ratio']<=1.0001
            for name in g:
                individual,_,_ = rt.responses([name],image(100),model,audit=False)
                assert torch.equal(individual[name],maps[name]),name


def test_derived():
    rng = np.random.default_rng(1234)
    table = pd.DataFrame(rng.random((11,len(c.METHODS))),columns=c.METHODS)
    table.iloc[-1,:] = np.nan
    terms = derive(table)
    assert len(terms)==39
    for k in c.K:
        def effect(key,reader):
            a,b = terms[key,k,reader]
            return a-b
        for v in c.READERS:
            seq = [table[m] for m in rotations(k,v)]
            expected = table[f'K{k}ctxRing{v}']-sum(seq)/(k-1)
            np.testing.assert_allclose(effect('binding',v),expected,rtol=0,atol=1e-14)
            np.testing.assert_allclose(effect('total',v),
                 effect('shared',v)+effect('binding',v),rtol=0,atol=1e-14)
        for other in ('T','Rand'):
            for v in ('binding','shared','total'):
                np.testing.assert_allclose(effect(v+'_interaction','F-'+other),
                                            effect(v,'F')-effect(v,other),rtol=0,atol=1e-14)
