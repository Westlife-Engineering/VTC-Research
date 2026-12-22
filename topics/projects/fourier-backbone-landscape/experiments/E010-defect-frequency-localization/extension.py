"""Local-only extension. Use original test/ground_truth files, never QA labels."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from prepare import project, digest

DATA = Path.home() / 'vtc-assets/datasets/industrial'
REAL = DATA / 'Real-IAD'
DS = ('KSDD2', 'GoodsAD', 'MVTec-LOCO', 'Real-IAD')


@lru_cache(maxsize=4)
def archive(path):
    return ZipFile(path)


def read(path):
    if '::' in path:
        container, member = path.split('::')
        return archive(container).read(member)
    return Path(path).read_bytes()


def test_cases():
    base = DATA / 'KSDD2/20230928/raw'
    expected = json.loads((base.parent / 'extracted.json').read_text())['files']
    for gt in sorted(base.glob('test/*_GT.png')):
        im = gt.with_name(gt.name.replace('_GT', ''))
        for p in (im, gt):
            assert digest(p) == expected[str(p.relative_to(base))][1]
        if Image.open(gt).getbbox():
            sid = 'KSDD2/test/' + im.name
            yield dict(dataset='KSDD2', id=sid, group_id=sid, category='surface',
                       image_path=str(im), masks=[str(gt)])
    for ds in DS[1:3]:
        root = DATA / 'MMAD/images' / ds
        suffix = 'jpg' if ds == 'GoodsAD' else 'png'
        source = archive(str(DATA / 'MMAD' / (ds+'.zip')))
        files = sorted(p for p in root.glob('*/test/*/*.'+suffix) if p.parent.name != 'good')
        assert {str(p.relative_to(root.parent)) for p in files} == {
            f for f in source.namelist() if f.startswith(ds+'/') and '/test/' in f
            and '/good/' not in f and f.endswith('.'+suffix)}
        for im in files:
            sid = str(im.relative_to(root.parent))
            product, _, defect, _ = im.relative_to(root).parts
            prefix = root / product / 'ground_truth' / defect / im.stem
            masks = ([prefix.with_suffix('.png')] if ds == 'GoodsAD'
                     else sorted(prefix.glob('*.png')))
            group = f'{ds}/{product}/{im.stem.split("_")[0]}' if ds == 'GoodsAD' else sid
            yield dict(dataset=ds, category=product, id=sid, group_id=group,
                       image_path=str(im), masks=list(map(str, masks)))
    z = archive(str(REAL / 'realiad_jsons.zip'))
    for filename in sorted(z.namelist()):
        if not filename.startswith('realiad_jsons/') or not filename.endswith('.json'):
            continue
        info = json.loads(z.read(filename))
        train = {Path(s['image_path']).parent for s in info['train']}
        for s in info['test']:
            assert Path(s['image_path']).parent not in train
            assert (s['anomaly_class'] == 'OK') == (s['mask_path'] is None)
            if s['anomaly_class'] == 'OK':
                continue
            cat = s['category']
            prefix = str(REAL / 'realiad_1024' / (cat+'.zip')) + '::' + cat + '/'
            sid = 'Real-IAD/' + cat + '/' + s['image_path']
            yield dict(dataset='Real-IAD', id=sid, category=cat, group_id=str(Path(sid).parent),
                       image_path=prefix+s['image_path'], masks=[prefix+s['mask_path']])


def union(paths):
    masks = []
    for path in paths:
        with Image.open(BytesIO(read(path))) as gt:
            assert gt.mode == 'L'
            masks.append(np.asarray(gt) > 0)
    return np.logical_or.reduce(masks)


def prepare(row):
    raw = read(row['image_path'])
    src = Image.open(BytesIO(raw))
    row.update(size=list(src.size), sha256=sha256(raw).hexdigest(),
               mask_sha=[sha256(read(p)).hexdigest() for p in row['masks']])
    if not row['masks']:
        return row, None, 'missing mask'
    mask = union(row['masks'])
    if mask.shape != src.size[::-1]:
        return row, None, 'geometry mismatch'
    grid = project(mask)
    if not grid.any() or grid.all():
        return row, None, 'empty mask' if not grid.any() else 'all positive'
    return row, grid, None


def main(root):
    cfg = json.loads((Path(os.environ['BASE']) / 'config.json').read_text())
    for model in cfg['assets'].values():
        for filename, h in model['hashes'].items():
            assert digest(Path(model['path']) / filename) == h
    rows = list(test_cases())
    counts = Counter(r['dataset'] for r in rows)
    print('test anomalies', counts)
    assert counts == dict(zip(DS, [110, 1659, 993, 51329]))
    assert len({r['id'] for r in rows}) == len(rows)
    valid, grids, invalid = [], [], []
    with ProcessPoolExecutor(24) as pool:
        for i, (s, grid, reason) in enumerate(pool.map(prepare, rows, chunksize=128)):
            if reason:
                invalid.append(dict(s, reason=reason))
            else:
                valid.append(s)
                grids.append(grid)
            if i % 5000 == 0:
                print(i, 'invalid', len(invalid))
    for ds in DS:
        selected = [r for r in valid if r['dataset'] == ds]
        print(ds, len(selected), 'groups', len(set(r['group_id'] for r in selected)),
              'unique bytes', len(set(r['sha256'] for r in selected)),
              'excluded', Counter(r['reason'] for r in invalid if r['dataset'] == ds))
    (root / 'invalid.json').write_text(json.dumps(invalid, indent=2))
    (root / 'inputs.json').write_text(json.dumps(valid))
    np.savez(root / 'gt.npz', ids=[s['id'] for s in valid], grid=grids)
    cfg.update(run_id=root.name, selection='test anomalies with valid GT', manifest=str(root/'inputs.json'),
               manifest_sha256=digest(root/'inputs.json'), inputs_sha256=digest(root/'inputs.json'),
               gt_sha256=digest(root/'gt.npz'), datasets=DS, candidates=counts, images=len(valid))
    (root / 'config.json').write_text(json.dumps(cfg, indent=2))


if __name__ == '__main__':
    main(Path(os.environ['R']))
