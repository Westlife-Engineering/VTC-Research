"""Derive native-area mask intersections from the locked MMAD archives, offline."""
from collections import defaultdict, Counter
from contextlib import ExitStack
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from data import DATASET, E001_RUN, E001_HASHES, digest
from extend import read
from run import lines, sha, dump


def members(image, folders):
    stem = image.rsplit('.', 1)[0]
    if image.startswith('DS-MVTec/'):
        return [stem.replace('/image/', '/mask/') + '_mask.png']
    base = stem.replace('/test/', '/ground_truth/')
    if image.startswith('MVTec-LOCO/'):
        return sorted(folders[base])
    return [base+'.png']


def grid(mask):
    # A pixel starting at a boundary has no area on the preceding side.
    h, w = mask.shape
    assert min(h, w) >= 24 and mask.any()
    # Exact integer spans and summed area table avoid expanding large defects into coordinates.
    cumulative = np.zeros((h+1, w+1), np.int32)
    np.cumsum(mask, axis=1, dtype=np.int32, out=cumulative[1:,1:])
    np.cumsum(cumulative, axis=0, out=cumulative)
    y, x = np.indices((24,24))
    a, b = y*h//24, x*w//24
    c, d = ((y+1)*h+23)//24, ((x+1)*w+23)//24
    counts = cumulative[c,d] - cumulative[a,d] - cumulative[c,b] + cumulative[a,b]
    return np.flatnonzero(counts).tolist()


def extract(row, archive, folders):
    name = row['id']
    with Image.open(row['image']) as im:
        width, height = im.size
    merged = np.zeros((height,width), bool)
    paths = members(name, folders)
    assert paths and len(paths) == len(set(paths))
    checksums = {}
    labels = []
    for path in paths:
        buf = archive.read(path)
        checksums[path] = digest(buf)
        with Image.open(BytesIO(buf)) as im:
            arr = np.asarray(im)
            if arr.ndim == 3:
                assert (arr[:,:,0,None] == arr[:,:,:3]).all()
                arr = arr[:,:,0]
            assert arr.shape == merged.shape, (path, arr.shape, merged.shape)
            merged |= arr > 0
            labels.append(int(arr.max()))
    if not merged.any():
        return dict(id=name, masks=checksums, reason='empty')
    ids = grid(merged)
    assert 0 < len(ids) <= 576, (name, len(ids))
    return dict(id=name, masks=checksums, maxima=labels, size=[width,height], area=float(merged.mean()),
                gt_indices=ids, gt_count=len(ids), reason='full_grid' if len(ids)==576 else None)


def main():
    cfg = read('extended.json')
    root = Path(cfg['root'])
    for name, h in E001_HASHES.items():
        assert sha(E001_RUN/name) == h
    hashes = read(E001_RUN/'audit/asset_audit.json')['archives_sha256']
    cohort = [r for r in lines(E001_RUN/'manifest.jsonl') if r['status']=='abnormal']
    assert len(cohort)==5076
    result = []
    with ExitStack() as stack:
        archives = {}
        folders = defaultdict(list)
        for filename, h in hashes.items():
            p = DATASET/filename
            assert sha(p) == h
            z = stack.enter_context(ZipFile(p))
            archives[p.stem] = z
            assert len(z.NameToInfo)==len(z.infolist())
            for key in z.namelist():
                if '/ground_truth/' in key and key.endswith('.png'):
                    folders[key.rsplit('/',1)[0]].append(key)
        print('archive hashes verified', flush=True)
        for i, row in enumerate(cohort):
            result.append(extract(row, archives[row['id'].split('/')[0]], folders))
            if i%500==0:
                print(i, row['id'], flush=True)
    out = root/'masks.jsonl'
    with out.open('x') as handle:
        for r in result:
            print(json.dumps(r), file=handle)
    summary = dict(archive_sha256=hashes, script=sha(__file__), mask_table=sha(out),
                   queries=len(result), members=sum(len(r['masks']) for r in result),
                   valid=sum(r['reason'] is None for r in result),
                   excluded=dict(Counter(r['reason'] for r in result if r['reason'])))
    dump(root/'mask-audit.json', summary)
    print(summary)


if __name__ == '__main__':
    main()
