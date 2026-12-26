"""Bind the archived block grid and the matching color raster, with no mask access."""
from __future__ import annotations
from contextlib import contextmanager
import io
from pathlib import Path
import time

import numpy as np

from postmap import blind as service
from signalops.frontend import decoded,resize,rgb_hash
from signalops.provenance import ROOT,read,checked,digest,sha
from .operators import SPECS,transform


def resolve(key,meta,valid,index):
    record = index[key['uid']]
    raster = decoded(record)
    assert raster.size==(meta.width,meta.height)
    shape = record['shapes'][meta.arm]
    assert (shape['width'],shape['height'])==(meta.effective_width,meta.effective_height)
    resized = resize(raster,[shape['width'],shape['height']])
    assert rgb_hash(resized)==shape['rgb']
    rgb = np.ascontiguousarray(np.asarray(resized).transpose(2,0,1),dtype=np.float32)/np.float32(255)
    path = ROOT/'grids'/meta.arm/(key['uid']+'.npy')
    data = checked(path,key['effective']).read_bytes()
    source = np.load(io.BytesIO(data),allow_pickle=False)
    assert source.shape==valid.shape and source.dtype==np.float32
    assert np.isfinite(source).all() and 0<=source.min() and source.max()<=2
    start = time.perf_counter_ns()
    maps,diag = transform(source,valid,rgb)
    ms = (time.perf_counter_ns()-start)*1e-6
    k = (int(valid.sum())+999)//1000
    values = maps['Raw'][valid]
    values.partition(-k)
    peak = float(values[-k:].mean(dtype=np.float32))
    assert set(maps)==set(SPECS) and 0<=peak<=2
    assert diag['full']==(meta.effective_height//14)*(meta.effective_width//14)
    return maps,dict.fromkeys(SPECS,peak),dict(diagnostics=diag,solver_ms=ms,rgb=shape['rgb'])


@contextmanager
def configured(index):
    old = service.SPECS,service._forward
    try:
        service.SPECS = SPECS
        service._forward = lambda key,meta,valid: resolve(key,meta,valid,index)
        yield service
    finally:
        service.SPECS,service._forward = old


def quality(directory):
    lock = read(ROOT/'stages/regrid/lock.json')
    assert lock['hash']==digest(lock['protocol'])==read(directory/'request.json')['protocol']
    record = ROOT/'meta/anonymous-rgb.json'
    index = read(checked(record,lock['protocol']['anonymous_rgb']))
    assert len(index)==582
    with configured(index) as svc:
        return svc.quality(directory)
