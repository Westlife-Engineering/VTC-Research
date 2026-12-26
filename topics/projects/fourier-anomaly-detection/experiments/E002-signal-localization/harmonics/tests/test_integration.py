"""CPU-only integration of the scoped worker, catalog, block indices and analysis."""
import json
import zlib

import numpy as np
import pandas as pd
import pytest
import torch

from explore import worker
from redistribution import analysis as previous_analysis
from redistribution import runner, score
from signalops.spectral import Spectral
from harmonics import analysis, catalog, run, service, verify


@pytest.fixture(scope='module',autouse=True)
def single():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def test_scoped_bindings_do_not_leak():
    fields = [runner.protocol,runner.METHODS,runner.STUDY,score.METHODS,previous_analysis.METHODS]
    with run.configured():
        assert runner.METHODS is score.METHODS is previous_analysis.METHODS is catalog.METHODS
        assert runner.STUDY==run.STUDY and set(runner.CROSSING)==set(catalog.HELD)
        assert len(catalog.PAIRS)==191 and len(catalog.PACKS)==15
        for group in catalog.TIMERS.values():
            assert len(group)==len(set(group)) and len({catalog.METHODS[m]['k'] for m in group})==1
        for m,cs in catalog.PRIMARY.items():
            assert all((m,c) in catalog.PAIRS for c in cs)
        for a,b in catalog.PAIRS:
            assert sum(a in g and b in g for g in catalog.TIMERS.values())==1
        json.dumps(catalog.METHODS,allow_nan=False)
    assert fields==[runner.protocol,runner.METHODS,runner.STUDY,score.METHODS,previous_analysis.METHODS]


def test_dispatch_every_name_with_same_winner(tmp_path):
    g = torch.Generator().manual_seed(709)
    def sample():
        return Spectral(torch.rand((3,47,67),generator=g))
    source = [sample() for _ in range(16)]
    img = sample().rgb
    models = {}
    for op in catalog.NORMAL:
        models[op] = worker.original.fit(op,source,list(range(16)),False)[0]
    models['K16Bis'] = service.blocks.fit(list(map(service.blocks.prepare,source)))
    feats = list(map(service.scale.features,source))
    models['K16NearScale'] = service.scale.fit(feats,service.scale.distances(feats))
    original = worker.responses
    with service.configured('quality'):
        assert worker.responses is service.responses
        hashes = []
        for op,names in catalog.PACKS.items():
            model = models.get(op)
            maps,diag,idx = worker.responses(names,Spectral(img.clone()),model)
            assert set(maps)==set(names)
            if op=='K16Near':
                raw = zlib.compress(idx.numpy().tobytes())
                (tmp_path/'matches.z').write_bytes(raw)
                demo = dict(uid='abc',meta={'nearest':dict(shape=list(idx.shape),index=[0,len(raw)])})
                hashes.append(dict(verify.reference_indices(tmp_path,[demo]))['abc'])
            if op in catalog.HELD:
                hashes.append(diag['nearest_sha256'])
            if op in (*catalog.HELD,'Harmonic','HarmonicWeight'):
                values = analysis.features(op,diag)
                assert values and all(np.isfinite(v) for v in values.values())
            for m in names:
                one,_,_ = worker.responses([m],Spectral(img.clone()),model,audit=False)
                assert list(one)==[m] and torch.equal(one[m],maps[m]),m
                assert torch.isfinite(maps[m]).all() and maps[m].min()>=0
                assert maps[m].dtype==torch.float32 and maps[m].shape==(47,67)
        assert len(hashes)==3 and len(set(hashes))==1
    assert worker.responses is original


def test_diagnostic_rollup_equal_images_groups_dbs():
    rows = []
    for i,(c,g,x) in enumerate([('a','u',1),('a','u',3),('a','v',6),('b','x',2),('c','z',1)]):
        rows.append(dict(arm='L',subset='loo',db='real' if c=='c' else 'a2',
                         category=c,group=g,uid=str(i),example=x))
    result = analysis.rollup(pd.DataFrame(rows),['example'])
    means = result.set_index(['db','category']).example
    assert means['a2','a']==4 and means['a2','all']==3 and means['equal-db','all']==2


def test_parent_chain_cannot_mix_accepted_attempts(tmp_path):
    from signalops.provenance import sha,write
    accepted = {}
    def save(filename,**fields):
        write(tmp_path/filename,fields)
        accepted[filename] = sha(tmp_path/filename)
        return accepted[filename]
    plan = save('quality-plan.json',n=1)
    quality = save('quality-accepted.json',plan=plan)
    timer = save('timer-accepted.json',plan=save('timer-plan.json',n=2))
    score = save('scored/score.json',quality=quality)
    blind = save('readout-blind/receipt.json',quality=quality)
    save('readout-score/receipt.json',quality=quality,scored=score,blind=blind)
    save('tables/metrics.json',quality=quality,input=score,timer=timer)
    run.crosscheck(tmp_path,accepted)
    for altered in [dict(quality='X'),dict(input='Y'),dict(timer='Z')]:
        save('tables/metrics.json',**{**dict(quality=quality,input=score,timer=timer),**altered})
        with pytest.raises(AssertionError):
            run.crosscheck(tmp_path,accepted)
