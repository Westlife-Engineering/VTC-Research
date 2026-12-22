"""Product-stratified cluster bootstrap with identical draws across all arms."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from score import BANDS, MODELS


def weights(meta, rng, reps):
    w = np.zeros((reps, len(meta)), np.int32)
    assert meta.groupby('group_id').product_name.nunique().max() == 1
    for ix in meta.groupby('product_name', sort=True).indices.values():
        groups, codes = np.unique(meta.group_id.to_numpy()[ix], return_inverse=True)
        n = len(groups)
        counts = rng.multinomial(n, np.full(n, 1/n), size=reps)
        w[:, ix] = counts[:, codes]
        assert np.all(counts.sum(1) == n)
    return w


def medians(x, w):
    order = np.argsort(x)
    order = order[np.isfinite(x[order])]
    if len(order) == 0:
        return np.full(len(w), np.nan)
    cum = w[:, order].cumsum(1, dtype=np.int32)
    n = cum[:, -1:]
    a = np.argmax(cum > (n-1)//2, axis=1)
    b = np.argmax(cum > n//2, axis=1)
    return np.where(n.ravel() > 0, (x[order[a]] + x[order[b]])/2, np.nan)


def interval(row, key, point, draws):
    row[key] = point
    row[key + '_lo'], row[key + '_hi'] = np.nanquantile(draws, [.025, .975])


def aggregate(meta, w, arms, ds, product, records, deltas):
    ix = meta.index.to_numpy()
    ww = w[:, ix]
    norm = ww / ww.sum(1, keepdims=True)
    base = dict(dataset=ds, product=product, images=len(ix), groups=meta.group_id.nunique())
    for model in MODELS:
        stats = {}
        for band in BANDS:
            arm = arms[model, band][ix]
            row = dict(base, model=model, band=band, ratio_n=np.isfinite(arm[:, 3]).sum())
            draws = norm @ arm[:, :3]
            point = arm[:, :3].mean(0)
            for j, key in enumerate(('positive', 'auc', 'ap')):
                interval(row, key, point[j], draws[:, j])
            ratio = arm[:, 3]
            med = medians(ratio, ww)
            for j in range(3):
                np.testing.assert_allclose(med[j], np.nanmedian(np.repeat(ratio, ww[j])))
            interval(row, 'ratio', np.nanmedian(ratio), med)
            records.append(row)
            stats[band] = point, draws
        # Descriptive contrasts with the lowest band. No best-band selection.
        for band in BANDS[1:]:
            row = dict(base, model=model, band=band, reference=BANDS[0])
            p, d = stats[band]
            p0, d0 = stats[BANDS[0]]
            for j, key in enumerate(('auc', 'ap'), 1):
                interval(row, key, p[j]-p0[j], d[:, j]-d0[:, j])
            deltas.append(row)


def summarize(root, dest):
    cfg = json.loads((root / 'config.json').read_text())
    rng = np.random.default_rng(cfg['seed'])
    raw = pd.read_csv(root / 'scores.csv', float_precision='round_trip')
    assert len(raw) == cfg.get('images', 2458)*10
    records, deltas = [], []
    for ds in cfg.get('datasets', ('VisA', 'MVTec')):
        frame = raw[raw.dataset == ds]
        meta = frame[['id', 'group_id', 'product']].drop_duplicates().sort_values('id')
        meta = meta.rename(columns={'product': 'product_name'}).reset_index(drop=True)
        assert meta.id.is_unique and len(meta)*10 == len(frame)
        w = weights(meta, rng, cfg['replicates'])
        for ix in meta.groupby('group_id').indices.values():
            if len(ix) > 1:
                assert (w[:, ix] == w[:, ix[:1]]).all()
        np.savez_compressed(root / f'draws-{ds}.npz', ids=meta.id.to_numpy(str), counts=w)
        arms = {}
        for (model, band), part in frame.groupby(['model', 'band']):
            part = part.sort_values('id')
            assert part.id.tolist() == meta.id.tolist()
            arms[model, band] = part[['positive', 'auc', 'ap', 'ratio']].to_numpy()
        for arm in arms.values():
            np.testing.assert_array_equal(arm[:, 0], arms[MODELS[0], BANDS[0]][:, 0])
        aggregate(meta, w, arms, ds, 'ALL', records, deltas)
        for prod, sub in meta.groupby('product_name'):
            aggregate(sub, w, arms, ds, prod, records, deltas)
    dest.mkdir(parents=True, exist_ok=True)
    full = pd.DataFrame(records)
    n = raw.dataset.nunique() + len(raw[['dataset', 'product']].drop_duplicates())
    assert len(full) == n*10 and len(deltas) == n*8
    for name, df in [('summary', full[full['product'] == 'ALL']),
                     ('products', full[full['product'] != 'ALL']), ('contrasts', pd.DataFrame(deltas))]:
        df.to_csv(dest / (name + '.csv'), index=False, float_format='%.9f')
    print(full[full['product'] == 'ALL'].to_string(index=False))


if __name__ == '__main__':
    summarize(Path(os.environ['R']), Path('results'))
