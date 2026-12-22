"""Independent GT projection spot checks plus source-membership and group checks."""
from collections import Counter
from io import BytesIO
import json
import os
from pathlib import Path
from zlib import crc32

import numpy as np
from PIL import Image

from extension import DATA, archive, read
from prepare import digest


def check_grid(row, expected):
    x, y = row['size']
    mask = np.zeros((y, x), bool)
    for path in row.get('masks', [row.get('mask_path')]):
        mask |= np.array(Image.open(BytesIO(read(path)))) != 0
    ys, xs = np.nonzero(mask)
    grid = np.zeros((24, 24), bool)
    # For these images each positive pixel intersects at most two cells per axis.
    assert min(x, y) >= 24
    for a in [ys*24//y, ((ys+1)*24-1)//y]:
        for b in [xs*24//x, ((xs+1)*24-1)//x]:
            grid[a, b] = True
    np.testing.assert_array_equal(grid, expected)


def audit(root):
    cfg = json.loads((root / 'config.json').read_text())
    rows = json.loads((root / 'inputs.json').read_text())
    invalid = json.loads((root / 'invalid.json').read_text())
    assert digest(root / 'inputs.json') == cfg['inputs_sha256']
    assert digest(root / 'gt.npz') == cfg['gt_sha256']
    with np.load(root / 'gt.npz') as data:
        assert data['ids'].tolist() == [r['id'] for r in rows]
        grid = data['grid']
    assert len(rows) == len(set(r['id'] for r in rows)) == len(set(r['sha256'] for r in rows))
    products = sorted({(r['dataset'], r['category']) for r in rows})
    for prod in products:
        ids = [i for i, r in enumerate(rows) if (r['dataset'], r['category']) == prod]
        for i in [ids[0], ids[-1]]:
            check_grid(rows[i], grid[i])
    for r in invalid:
        assert r['reason'] in ('empty mask', 'all positive')
        check_grid(r, np.full((24, 24), r['reason'] == 'all positive'))
    print('checked GT geometry', 2*len(products), 'valid and', len(invalid), 'excluded')
    if 'datasets' in cfg:
        assert Counter(r['dataset'] for r in rows+invalid) == cfg['candidates']
        for ds in ('GoodsAD', 'MVTec-LOCO'):
            z = archive(str(DATA / 'MMAD' / (ds+'.zip')))
            used = set()
            for s in rows+invalid:
                if s['dataset'] == ds:
                    for p in [s['image_path'], *s['masks']]:
                        member = str(Path(p).relative_to(DATA / 'MMAD/images'))
                        assert member not in used
                        used.add(member)
                        assert crc32(read(p)) == z.getinfo(member).CRC
            assert {p for p in used if '/ground_truth/' in p} == {
                p for p in z.namelist() if p.startswith(ds+'/') and '/ground_truth/' in p
                and p.endswith('.png')}
            print(ds, 'test image and GT archive members matched', len(used))
    print('products', len(products), 'valid IDs', len(rows))


if __name__ == '__main__':
    audit(Path(os.environ['R']))
