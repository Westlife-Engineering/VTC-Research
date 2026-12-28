"""Publish O5 after independent reconstruction and role verification."""
import json

from .locks import ROOT, digest
from .swap_panel import OUTPUTS, verify


def release():
    if not __debug__:
        raise RuntimeError('required assertions disabled')
    base=ROOT/'scores/swap-panel-v1'
    dst=ROOT/'manifests'
    report=base/'summary.json'
    assert digest(report)=='2a047c25b8c955823573b543db4908787a7ffcba672bb546d7a68e73af1d2d60'
    assert json.loads(report.read_bytes())['outputs']==OUTPUTS
    draft=base/'draft'
    original=verify(dst,draft)
    for name,sha in OUTPUTS.items():
        path=dst/name
        if not path.exists():
            with path.open('xb') as out:
                out.write((draft/name).read_bytes())
        assert digest(path)==sha
        print(name,sha)
    assert verify(dst,dst)==original


if __name__=='__main__':
    release()
