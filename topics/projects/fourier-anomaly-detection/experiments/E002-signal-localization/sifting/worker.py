"""One isolated service uses the shared quality and timing implementation."""
from __future__ import annotations
import sys
from contextlib import contextmanager
from explore import worker
from signalops.provenance import ROOT
from .catalog import PACKS,METHODS,BASE
from . import operators


@contextmanager
def configured():
    settings = dict(PACKS=PACKS,METHODS=METHODS,BASE=BASE,bands=operators)
    original = {name:getattr(worker,name) for name in settings}
    try:
        for k,v in settings.items():
            setattr(worker,k,v)
        yield worker
    finally:
        for k,v in original.items():
            setattr(worker,k,v)


if __name__=='__main__':
    assert (ROOT/'stages/sifting/lock.json').exists()
    assert not any((ROOT/'stages'/s).exists() for s in ('extension','frequency','mechanism','P3'))
    with configured() as service:
        sys.exit(service.main())
