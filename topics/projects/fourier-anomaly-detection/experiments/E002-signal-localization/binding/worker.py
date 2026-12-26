"""Dispatch the correct cached reference representation for every individual operator."""
from __future__ import annotations
from contextlib import contextmanager
import sys

from explore import worker as runtime
from signalops.provenance import ROOT
from . import permutation,spectralring,interference
from .catalog import PACKS,METHODS,NORMAL,DIRECT

REF,RESPONSE,PILOT = runtime.reference,runtime.responses,runtime.pilot


@contextmanager
def select(names):
    # A timing group contains both matchers. Select by the individual method, even on warm-up.
    before = runtime.context
    op = names[0]
    if op in permutation.SPECS:
        assert set(names)<=set(permutation.SPECS)
        runtime.context = permutation
    elif op in spectralring.SPECS:
        assert set(names)<=set(spectralring.SPECS)
        runtime.context = spectralring
    else:
        assert op in DIRECT or op in interference.SPECS
    try:
        yield
    finally:
        runtime.context = before


def reference(req,names,diagnostic=False):
    with select(names):
        return REF(req,names,diagnostic)


def responses(names,query,model,*,audit=True):
    with select(names):
        return RESPONSE(names,query,model,audit=audit)


def pilot(path,req):
    with select(req['methods']):
        return PILOT(path,req)


@contextmanager
def configured():
    # Inside one anonymous child, process requests sequentially. No data are shared across workers.
    selected = dict(context=permutation,bands=interference,PACKS=PACKS,METHODS=METHODS,NORMAL=NORMAL,
                    BASE=DIRECT,pilot=pilot,reference=reference,responses=responses)
    previous = {name:getattr(runtime,name) for name in selected}
    try:
        for key,value in selected.items():
            setattr(runtime,key,value)
        yield runtime
    finally:
        for key,value in previous.items():
            setattr(runtime,key,value)


if __name__=='__main__':
    assert (ROOT/'stages/binding/lock.json').is_file() and not (ROOT/'stages/P3').exists()
    with configured() as worker:
        sys.exit(worker.main())
