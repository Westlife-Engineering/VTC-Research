"""Reuse the locked anonymous frontend in fresh processes with this roster only."""
from __future__ import annotations
from contextlib import contextmanager
import sys

from explore import worker as runtime
from signalops.provenance import ROOT
from . import angular,dependence
from .catalog import PACKS,METHODS,NORMAL,BASE


@contextmanager
def configured():
    # The old runner's functions resolve these module-level dependencies at call time.
    # Scope the binding to this isolated service. No class or operator implementation changes.
    selected = dict(context=dependence,bands=angular,PACKS=PACKS,METHODS=METHODS,NORMAL=NORMAL,BASE=BASE)
    previous = {name:getattr(runtime,name) for name in selected}
    try:
        for key,value in selected.items():
            setattr(runtime,key,value)
        yield runtime
    finally:
        for key,value in previous.items():
            setattr(runtime,key,value)


if __name__=='__main__':
    assert (ROOT/'stages/mechanism/lock.json').is_file()
    assert not (ROOT/'stages/frequency').exists()
    with configured() as worker:
        sys.exit(worker.main())
