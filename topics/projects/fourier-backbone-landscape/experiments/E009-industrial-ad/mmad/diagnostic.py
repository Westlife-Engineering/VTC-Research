"""Read the DCT inputs from the two image segments without modifying Host."""
from run import lines, dump
from pathlib import Path
import sys


def observe(host, row, smoke):
    import torch
    import importlib
    operator = importlib.import_module("fourier_compressor.compress")
    from spectral import observe_dct, frequency_diagnostics

    with torch.inference_mode(), observe_dct(operator) as captures:
        records = host.run_image(row, smoke=smoke)
        # smoke recomputes each segment, checks both official crops, then encodes 5 direct inputs
        assert len(captures) == (11 if smoke else 2), len(captures)
        first = next(r for r in records if r['arm']=='C-F')
        first['spectra'] = [
            frequency_diagnostics(captures[i], operator.idct2)
            for i in (0, 3 if smoke else 1)
        ]
    return records


def parity(root):
    a = lines(root/'smoke-all/fourier-00000.jsonl')
    b = lines(root/'smoke-dct/fourier-00000.jsonl')
    ignore = {'worker', 'visual_seconds_shared', 'seconds', 'spectra'}
    clean = lambda r: {k:v for k,v in r.items() if k not in ignore}
    assert len(a)==len(b)==69 and all(clean(x)==clean(y) for x,y in zip(a,b))
    assert sum('spectra' in r for r in b) == 8
    dump(root/'parity.json', dict(requests=len(a), exact=True, excluded=sorted(ignore)))


if __name__ == '__main__':
    parity(Path(sys.argv[1]))
