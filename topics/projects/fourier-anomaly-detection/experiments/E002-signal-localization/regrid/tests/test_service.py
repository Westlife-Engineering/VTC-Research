from types import SimpleNamespace
import numpy as np
import pandas as pd
from PIL import Image
import pytest

from fad.geometry import geometry
from postmap import blind as original, runner as runtime
from signalops.provenance import sha
from signalops.frontend import rgb_hash,resize
from regrid import blind, runner
from regrid.analysis import evidence
from regrid.operators import SPECS


def test_integration(tmp_path,monkeypatch):
    monkeypatch.setattr(blind,'ROOT',tmp_path)
    uid = '6'*64
    rng = np.random.default_rng(258)
    rgb = Image.fromarray(rng.integers(0,256,(89,145,3),dtype=np.uint8))
    monkeypatch.setattr(blind,'decoded',lambda r: rgb)
    for a in ('L','M','H','N'):
        meta = geometry(*rgb.size,a)
        dims = (meta.effective_width,meta.effective_height)
        valid = meta.valid_fractions(14)>0
        native = rng.standard_normal(valid.shape,dtype=np.float32).clip(0,2)
        f = tmp_path/'grids'/a/(uid+'.npy')
        f.parent.mkdir(parents=True)
        np.save(f,native)
        key = dict(uid=uid,effective=sha(f))
        index = {uid:dict(shapes={a:dict(width=dims[0],height=dims[1],rgb=rgb_hash(resize(rgb,dims)))})}
        maps,cuts,info = blind.resolve(key,meta,valid,index)
        assert set(maps)==set(SPECS) and len(set(cuts.values()))==1
        assert info['diagnostics']['full']==int((meta.valid_fractions(14)==1).sum())
        for grid in maps.values():
            assert np.array_equal(np.sort(native[valid]),np.sort(grid[valid]))
            assert not grid[~valid].any()
        with pytest.raises(ValueError):
            blind.resolve(dict(key,effective='c'*64),meta,valid,index)


def test_isolation():
    state = (original.SPECS,original._forward,runtime.STUDY,runtime.SPECS,runtime.collect)
    with pytest.raises(RuntimeError):
        with blind.configured({}) as a,runner.configured() as b:
            assert a.SPECS is b.SPECS is SPECS
            assert b.collect==runner.collect and b.STUDY.name=='regrid'
            raise RuntimeError()
    assert state==(original.SPECS,original._forward,runtime.STUDY,runtime.SPECS,runtime.collect)


def test_required_hotspot_direction():
    records,proof = [],[]
    for a in 'LMHN':
        for m in SPECS['DctJoin']['controls']:
            records.append(dict(arm=a,method='DctJoin',control=m,fixed_support=True,
                    delta=.08,ci_low=.02,ci_high=.12,gated_actual=0,false_open=0,tiny_open=0))
            proof.append(dict(db='equal-db',arm=a,method=m,
                       dct_minus_method=0 if (a,m)==('H','Smooth') else .0005))
    index = ['arm','method','control']
    table = evidence(pd.DataFrame(records).set_index(index),pd.DataFrame(proof))
    assert (table.all_controls==table.arm.ne('H')).all()
