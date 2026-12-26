"""Recover plain RGB fingerprints for all views in the three historical Real-IAD products."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

from PIL import Image

from signalops.provenance import ROOT, canonical, checked, sha, write
from redistribution.space import guard

OLD = '20261226T063244Z-gpu39-a762e02d4e2441e7be846ec3750d4b73'
DB = Path.home()/'vtc-assets/datasets/industrial'


def item(row):
    name = 'Real-IAD/realiad_1024/'+row['image_member']
    raw = (DB/name).read_bytes()
    assert sha256(raw).hexdigest() == row['file_sha256']
    with Image.open(BytesIO(raw)) as im:
        assert im.size == (1024,1024)
        pixels = im.convert('RGB').tobytes()
    assert sha256(b'1024x1024\n'+pixels).hexdigest() == row['rgb_sha256']
    return dict(path=name, sha256=row['file_sha256'], rgb_sha256=sha256(pixels).hexdigest(),
                width=1024,height=1024)


def main():
    guard()
    src = ROOT.parent/OLD/'parent/audit'
    checked(src/'sources.json','13d63d8faa94304202a19f2c832474e72bcd4893a7c035ae3e6fe00681e8ef68')
    out = ROOT/'private/past.jsonl'
    files = sorted(src.glob('real-*.jsonl'))
    assert {f.stem[5:] for f in files}=={'mint','bottle_cap','usb_adaptor'}
    records = [json.loads(line) for f in files for line in f.read_bytes().splitlines()]
    assert len(set(r['image_member'] for r in records))==len(records)
    with ProcessPoolExecutor(6) as pool, out.with_suffix('.part').open('wb') as stream:
        for entry in pool.map(item,records,chunksize=16):
            stream.write(canonical(entry)+b'\n')
    out.with_suffix('.part').rename(out)
    evidence = dict(parent=OLD,sources={f.name:sha(f) for f in files},rows=len(records),
                    sha256=sha(out),source=sha(__file__))
    write(ROOT/'meta/past.json',evidence)
    print(evidence)


if __name__=='__main__':
    main()
