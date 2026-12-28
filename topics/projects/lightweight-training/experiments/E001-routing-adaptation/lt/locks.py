"""Read-only model verification and stable file hashes on gpu41."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket

ROOT = Path(os.environ['LT_ROOT'])
MODEL = Path.home() / 'vtc-assets/block-local-official/Qwen2.5-VL-7B-Instruct'
REVISION = 'cc594898137f460bfe9f0759e9844b3ce807cfb5'
REAL = '6713deac4c5fb286c2139b2d674258a25af5ddde'
RECEIPT = ROOT / 'provenance/model.json'
OLD = Path.home() / 'vtc-runs/efficient-industrial-vtc/provenance/assets.json'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as file:
        for chunk in iter(lambda: file.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def disk(extra=0):
    free = shutil.disk_usage(ROOT).free
    if free < 30 * (1 << 30) + extra:
        raise RuntimeError(f'/home free {free} bytes, requested reserve {extra} plus 30 GiB')
    return free


def verify(quick=True):
    assert __debug__ and socket.gethostname() == 'gpu41'
    disk()
    assert ROOT.stat().st_dev == Path(os.environ['TMPDIR']).stat().st_dev == MODEL.stat().st_dev
    old = json.loads(OLD.read_bytes())
    assert old['model'] == REVISION
    expected = {f: v for f, v in old['files'].items() if Path(f).parent == MODEL}
    assert set(expected) == {str(p) for p in MODEL.iterdir() if p.is_file() and not p.name.startswith('.')}
    assert len([f for f in expected if f.endswith('.safetensors')]) == 5
    actual = {}
    for f, (sha, size, _) in expected.items():
        st = Path(f).stat()
        assert size == st.st_size
        if not quick:
            assert digest(f) == sha, f
            print('verified', sha, f, flush=True)
        actual[f] = [sha, size, st.st_mtime_ns]
    content = dict(files=actual, revision=REVISION, source_sha256=digest(OLD))
    if not quick and not RECEIPT.exists():
        RECEIPT.write_text(json.dumps(content, indent=2) + '\n')
    assert content == json.loads(RECEIPT.read_bytes())
    return digest(RECEIPT)


if __name__ == '__main__':
    print('model lock', verify(False))
