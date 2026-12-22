"""Validate pinned inputs and derive GT independently of the encoder."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image


def digest(path):
    h = sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def project(mask):
    # Pixel and grid rectangles are half-open. The last included pixel is ceil(end)-1.
    h, w = mask.shape
    y, x = np.arange(25) * h, np.arange(25) * w
    a, b = y[:-1] // 24, (y[1:] + 23) // 24
    c, d = x[:-1] // 24, (x[1:] + 23) // 24
    sums = np.pad(mask.cumsum(0, dtype=np.int32).cumsum(1, dtype=np.int32), ((1, 0), (1, 0)))
    return (sums[np.ix_(b, d)] - sums[np.ix_(a, d)]
            - sums[np.ix_(b, c)] + sums[np.ix_(a, c)]) > 0


def check(row):
    im, gt = row['image_path'], row['mask_path']
    if not gt or not Path(gt).is_file():
        return 'missing mask', None
    if not Path(im).is_file():
        return 'missing image', None
    if digest(im) != row['sha256'] or digest(gt) != row['mask_sha']:
        return 'hash mismatch', None
    with Image.open(im) as src, Image.open(gt) as target:
        if list(src.size) != row['size'] or src.size != target.size:
            return 'geometry mismatch', None
        assert target.mode in ('L', '1'), (gt, target.mode)
        grid = project(np.asarray(target) > 0)
    if not grid.any() or grid.all():
        return ('empty mask' if not grid.any() else 'all positive'), None
    return None, grid


def main(root):
    assets = {}
    for key, filename, rev, expected in [
        ('DINO', 'model.safetensors', '47b73eefe95e8d44ec3623f8890bd894b6ea2d6c',
         '399fba97a95f22c36834418bc69373364a99af3a1153da1c0fb31db567c92e23'),
        ('CLIP', 'pytorch_model.bin', 'ce19dc912ca5cd21c8a653c79e251e808ccabcd1',
         'c6032c2e0caae3dc2d4fba35535fa6307dbb49df59c7e182b1bc4b3329b81801')]:
        path = Path(os.environ['E010_' + key])
        hashes = {p: digest(path / p) for p in (filename, 'config.json', 'preprocessor_config.json')}
        assert hashes[filename] == expected
        assets[key] = dict(path=str(path), revision=rev, hashes=hashes)
    manifest = Path(os.environ['E010_MANIFEST'])
    fingerprint = digest(manifest)
    assert fingerprint == 'b3403e19de8b472c1dcb186b93bd107830834c7e5e80bba42ead2c9db650df18'
    all_rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    fields = 'id group_id dataset category size image_path mask_path sha256 mask_sha'.split()
    rows = [{k: s[k] for k in fields} for s in all_rows if s['split'] == 'test' and s['label'] == 1]
    assert Counter(s['dataset'] for s in rows) == {'VisA': 1200, 'MVTec': 1258}
    for k in ('id', 'sha256'):
        assert len(set(s[k] for s in rows)) == len(rows)
    groups = {}
    for s in all_rows:
        group = (s['dataset'], s['category'], s['split'])
        assert s['group_id'] and groups.setdefault(s['group_id'], group) == group
    print('source groups', len(set(s['group_id'] for s in rows)), flush=True)
    valid, grids, invalid = [], [], {}
    with ThreadPoolExecutor(12) as pool:
        for s, (error, grid) in zip(rows, pool.map(check, rows), strict=True):
            if error:
                invalid[s['id']] = error
            else:
                valid.append(s)
                grids.append(grid)
    (root / 'invalid.json').write_text(json.dumps(invalid, indent=2))
    assert not invalid, Counter(invalid.values())  # review any population change before extraction
    (root / 'inputs.json').write_text(json.dumps(valid))
    np.savez(root / 'gt.npz', ids=[s['id'] for s in valid], grid=grids)
    config = dict(run_id=root.name, assets=assets, manifest=str(manifest), manifest_sha256=fingerprint,
                  selection='test label=1', inputs_sha256=digest(root / 'inputs.json'),
                  gt_sha256=digest(root / 'gt.npz'), seed=42, replicates=2000, batch=16,
                  dtype='float32', tf32=False, attention='eager', resize='PIL RGB bicubic 336x336',
                  layer='block 23 output excluding CLS', shape=[24, 24, 1024],
                  bands=[[1, 4], [5, 9], [10, 14], [15, 19], [20, 23]])
    (root / 'config.json').write_text(json.dumps(config, indent=2))
    print('valid', len(valid), 'invalid', invalid, 'positive grid range',
          np.sum(grids, (1, 2)).min(), np.sum(grids, (1, 2)).max())


if __name__ == '__main__':
    main(Path(os.environ['R']))
