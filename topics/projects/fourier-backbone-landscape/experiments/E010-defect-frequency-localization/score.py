"""Verify the output shards and compute per-image scores on all 576 locations."""
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score

from prepare import digest

MODELS = ('DINO', 'CLIP')
BANDS = ('1-4', '5-9', '10-14', '15-19', '20-23')


def load(root):
    cfg = json.loads((root / 'config.json').read_text())
    for path, key in [('inputs.json', 'inputs_sha256'), ('gt.npz', 'gt_sha256')]:
        assert digest(root / path) == cfg[key]
    rows = json.loads((root / 'inputs.json').read_text())
    ids = [s['id'] for s in rows]
    assert len(ids) == len(set(ids)) == cfg.get('images', 2458)
    with np.load(root / 'gt.npz') as gt:
        assert ids == gt['ids'].tolist()
        grid = gt['grid']
        assert grid.shape == (len(ids), 24, 24) and grid.dtype == bool
        assert np.all((grid.sum((1, 2)) > 0) & (grid.sum((1, 2)) < 576))
    folder = root / 'output'
    files = set()
    maps = {}
    if 'datasets' in cfg:
        assert (root / 'finished').exists()
        n = 1 + (len(rows)-len(cfg['datasets'])+cfg['batch']-1)//cfg['batch']
        assert len(list(folder.glob('batch-*.json'))) == n
        records = []
        for i in range(n):
            entry = json.loads((folder / f'batch-{i:05d}.json').read_text())
            assert set(entry['files']) == {f'{name}-{i:05d}.npz' for name in MODELS}
            records.append(entry['files'])
    else:
        ranks = len(list(folder.glob('done*')))
        assert ranks and ranks % 2 == 0
        records = [json.loads((folder / f'done{rank}').read_text()) for rank in range(ranks)]
    for rank, record in enumerate(records):
        for filename, h in record.items():
            name = filename.split('-')[0]
            if 'datasets' not in cfg:
                assert filename.startswith(f'{MODELS[rank % 2]}-{rank}-')
            assert name in MODELS and filename not in files
            path = folder / filename
            assert digest(path) == h
            files.add(filename)
            with np.load(path) as shard:
                for sid, a in zip(shard['ids'].tolist(), shard['maps'], strict=True):
                    assert (sid, name) not in maps and a.shape == (5, 24, 24)
                    assert a.dtype == np.float32 and np.isfinite(a).all() and a.min() >= 0
                    maps[sid, name] = a
    assert files == {f.name for f in folder.glob('*.npz')}
    assert set(maps) == {(sid, model) for sid in ids for model in MODELS}
    print(len(files), 'shards, verified pairs', len(maps))
    return rows, grid, maps


def metrics(y, s):
    # Average ranks give half credit for ties. AP uses the end of each tied block.
    p = y.sum()
    n = len(y) - p
    auc = (rankdata(s)[y].sum() - p*(p+1)/2) / (p*n)
    order = np.argsort(-s)
    end = np.flatnonzero(np.r_[np.diff(s[order]) != 0, True])
    tp = y[order].cumsum()[end]
    ap = (np.diff(np.r_[0, tp]) * tp / (end + 1)).sum() / p
    assert abs(auc - roc_auc_score(y, s)) < 1e-12
    assert abs(ap - average_precision_score(y, s)) < 1e-12
    bg = s[~y].mean()
    return auc, ap, s[y].mean()/bg if bg else np.nan


def score_image(args):
    s, grid, pair = args
    out = []
    for model, maps in zip(MODELS, pair, strict=True):
        for k, values in zip(BANDS, maps, strict=True):
            auc, ap, ratio = metrics(grid.ravel(), values.ravel().astype(float))
            out.append(dict(dataset=s['dataset'], product=s['category'], id=s['id'],
                            group_id=s['group_id'], model=model, band=k,
                            positive=grid.mean(), auc=auc, ap=ap, ratio=ratio))
    return out


if __name__ == '__main__':
    root = Path(os.environ['R'])
    y = np.array([True, False, False, True])
    assert metrics(y, np.ones(4)) == (.5, .5, 1)
    assert np.isnan(metrics(y, y.astype(float))[2])
    assert metrics(y, np.array([1., 1., 0., 0.]))[:2] == (.5, .5)
    rows, grids, maps = load(root)
    jobs = [(row, grid, [maps[row['id'], m] for m in MODELS])
            for row, grid in zip(rows, grids, strict=True)]
    with ProcessPoolExecutor(20 if len(rows) > 10000 else 8) as pool:
        scores = pd.DataFrame([s for block in pool.map(score_image, jobs, chunksize=16) for s in block])
    assert len(scores) == len(rows)*10 and not scores.duplicated(['id', 'model', 'band']).any()
    scores.to_csv(root / 'scores.csv', index=False)
    print('all scores checked against scikit-learn')
    print(scores.groupby(['dataset', 'model', 'band'], sort=False).agg(
        {'auc': 'mean', 'ap': 'mean', 'positive': 'mean', 'ratio': ['median', 'count']}))
