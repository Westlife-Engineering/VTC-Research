"""Equal-weight G minus U summaries from signed P14e tables."""
import argparse
import csv
from itertools import groupby, product
import os
from pathlib import Path
import sys
import time

import numpy as np

from analysis6 import keyed
from common6 import DS, csv_rows, hashfile, load, require

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from restore_sides.analyze import (CENTER, CHANGED, EPS, GRID, KINDS, LOCK, MODES, PRODUCTS, ROOT,
                                   check, fixed, install, open_run, write_table)
from authority import END
from restore_sides.restore import EFFECTS, PAIRS, SIDES, STATES, STRATA, close, decompose

OUT = Path(__file__).resolve().parent / 'results'
WINDOWS = ('center', 'full')
AUC = tuple(f'auroc_{s}' for s in STATES)
MASS = tuple(f'mass_{c}' for c in PAIRS)
WIN = tuple(f'win_{s}_{c}' for s in STATES for c in PAIRS)
OUTCOMES = (*AUC, *EFFECTS)
NUMERIC = (*OUTCOMES, *MASS, *WIN)
EXCHANGE = tuple(f'{side}_{k}' for side in SIDES for k in ('exchangeable', 'expected_switch'))
SIGN_COLUMNS = tuple(f'{label}_{key}' for key in OUTCOMES for label in ('positive', 'negative'))


def matrix(entries, stratum, kind):
    data = np.asarray([
        [[float(entries[u, str(t), m, kind, stratum][key]) for key in NUMERIC] for u, t in GRID]
        for m in MODES
    ])
    for values in (*data, data[1] - data[0]):
        auc = values[:, :len(AUC)]
        effects = values[:, len(AUC):len(OUTCOMES)]
        contributions = values[:, -len(WIN):].reshape(-1, len(STATES), len(PAIRS))
        close(effects, decompose(auc), 'point estimate decomposition')
        close(contributions.sum(-1), auc, 'point contributions sum to AUROC')
    close(data[0, :, len(OUTCOMES):len(OUTCOMES) + len(MASS)],
          data[1, :, len(OUTCOMES):len(OUTCOMES) + len(MASS)], 'U/G pair mass differs')
    return data


def summary_row(meta, gap):
    row = dict(**meta)
    out = gap.mean(0)
    close(out[len(AUC):], decompose(out[:len(AUC)]), 'window decomposition')
    row.update(dict(zip(OUTCOMES, out, strict=True)))
    row.update({f'positive_{key}': int((gap[:, j] > EPS).sum()) for j, key in enumerate(OUTCOMES)})
    row.update({f'negative_{key}': int((gap[:, j] < -EPS).sum()) for j, key in enumerate(OUTCOMES)})
    return row


def add_product(tabs, audit, inputs=None, exchange=None):
    changed = int(audit['changed'])
    names = {k: audit[k] for k in ('dataset', 'category')}
    if changed:
        info = keyed(inputs, 'signal', 't', 'mode', 'kind', 'stratum')
        activity = keyed(exchange, 'signal', 't', 'stratum')
        require(len(info) == len(GRID) * len(MODES) * len(KINDS) * len(STRATA)
                and len(activity) == len(GRID) * len(STRATA), 'incomplete product table')
    center = np.asarray([t in CENTER for _, t in GRID])
    for stratum in STRATA:
        if changed:
            x = np.asarray([[float(activity[u, str(t), stratum][k]) for k in EXCHANGE] for u, t in GRID])
            matrix_by_kind = {k: matrix(info, stratum, k) for k in KINDS}
        for window in WINDOWS:
            mask = center if window == 'center' else np.ones(len(GRID), dtype=bool)
            n = int(mask.sum())
            require(n == (120 if window == 'center' else 264), 'unexpected window size')
            meta = dict(**names, stratum=stratum, window=window, points=n, changed=changed)
            if changed:
                tabs['exchangeability'].append(dict(**meta, **dict(zip(EXCHANGE, x[mask].mean(0), strict=True))))
            for kind in KINDS:
                key = dict(**meta, kind=kind)
                if not changed:
                    tabs['by_product'].append(summary_row(key, np.zeros((n, len(OUTCOMES)))))
                    continue
                data = matrix_by_kind[kind][:, mask]
                gap = (data[1] - data[0])[:, :len(OUTCOMES)]
                tabs['by_product'].append(summary_row(key, gap))
                by_arm = data.mean(1)
                masses = by_arm[0, len(OUTCOMES):len(OUTCOMES) + len(MASS)]
                wins = by_arm[:, -len(WIN):].reshape(len(MODES), len(STATES), len(PAIRS))
                close(wins.sum(-1), by_arm[:, :len(AUC)], 'window contributions sum to AUROC')
                changes = decompose(np.swapaxes(wins[1] - wins[0], 0, 1))
                close(changes.sum(0), gap.mean(0)[len(AUC):], 'window cell restoration effects')
                for c, cell in enumerate(PAIRS):
                    row = dict(**key, cell=cell, mass=masses[c])
                    row.update({f'{s}_{m}_win': wins[i, j, c]
                                for i, m in enumerate(MODES) for j, s in enumerate(STATES)})
                    row.update({f'{s}_gap_win': wins[1, j, c] - wins[0, j, c] for j, s in enumerate(STATES)})
                    row.update(dict(zip(EFFECTS, changes[c], strict=True)))
                    tabs['pair_cells'].append(row)


def csv_groups(path):
    with path.open(newline='', encoding='utf8') as source:
        for cat, rows in groupby(csv.DictReader(source), lambda row: row['category']):
            yield cat, list(rows)


def read(ds, stamp, tabs):
    folder, scope = open_run(ds, stamp, verify=True)
    rec = load(folder / 'accepted.json')
    expected = {'checks', 'diagnostics', 'exchange'} if CHANGED[ds] else {'checks'}
    require(rec['run'] == folder.name and all(rec[k] == val for k, val in scope.items())
            and load(folder / 'config.json')['created'] <= rec['sealed'] < END
            and set(rec['outputs']) == expected
            and all(hashfile(folder / (k + '.csv')) == v['sha256'] for k, v in rec['outputs'].items()),
            'P14e output evidence drift')
    tabs['receipts'].append(dict(dataset=ds, run=folder.name, stamp=stamp,
                                 accepted=hashfile(folder / 'accepted.json')))
    audits = csv_rows(folder / 'checks.csv')
    require(len(audits) == PRODUCTS[ds] and len(keyed(audits, 'category')) == PRODUCTS[ds]
            and all(row['dataset'] == ds for row in audits)
            and sum(int(row['changed']) for row in audits) == CHANGED[ds], 'product identities')
    tabs['checks'].extend(audits)
    empty, tested = (list(row for row in audits if int(row['changed']) == flag) for flag in (0, 1))
    for row in empty:
        require(int(row['matching_choices']) == len(GRID), 'missing unchanged product equality')
        add_product(tabs, row)
    if tested:
        for row, (cat, data), (exchange_cat, ex) in zip(
                tested, csv_groups(folder / 'diagnostics.csv'), csv_groups(folder / 'exchange.csv'), strict=True):
            require(row['category'] == cat == exchange_cat
                    and len(data) == int(row['diagnostics'])
                    and all(r['dataset'] == ds for r in data)
                    and all(r['dataset'] == ds for r in ex), 'evidence groups drift')
            add_product(tabs, row, data, ex)


def collect_pooled(rows):
    pooled = []
    dataset_sizes = {**PRODUCTS, 'ALL': sum(PRODUCTS.values())}
    for ds, window, kind, stratum in product(dataset_sizes, WINDOWS, KINDS, STRATA):
        group = [row for row in rows if (ds == 'ALL' or row['dataset'] == ds)
                 and (row['window'], row['kind'], row['stratum']) == (window, kind, stratum)]
        n = dataset_sizes[ds]
        require(len(group) == n, 'missing products in equal-weight macro')
        rates = np.asarray([[row[k] for k in OUTCOMES] for row in group]).mean(0)
        close(rates[len(AUC):], decompose(rates[:len(AUC)]), 'macro decomposition')
        summary = dict(dataset=ds, window=window, kind=kind, stratum=stratum, products=n,
                       changed=sum(r['changed'] for r in group), points_per_product=group[0]['points'])
        summary.update(dict(zip(OUTCOMES, rates, strict=True)))
        summary.update({k: sum(r[k] for r in group) for k in SIGN_COLUMNS})
        pooled.append(summary)
    return pooled


def summarize(verify):
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'use E006 CPU runtime')
    if not verify:
        require(time.time() < END, 'authorization expired')
    install()
    stamp = check()
    tabs = {name: [] for name in ('receipts', 'checks', 'by_product', 'pair_cells', 'exchangeability')}
    for ds in DS:
        read(ds, stamp, tabs)
    tabs['pooled'] = collect_pooled(tabs['by_product'])
    require(len(tabs['by_product']) == 28 * len(STRATA) * len(WINDOWS) * len(KINDS)
            and len(tabs['pair_cells']) == 9 * len(STRATA) * len(WINDOWS) * len(KINDS) * len(PAIRS)
            and len(tabs['exchangeability']) == 9 * len(STRATA) * len(WINDOWS)
            and len(tabs['pooled']) == 4 * len(STRATA) * len(WINDOWS) * len(KINDS),
            'summary coverage')
    hashes = {k: write_table(OUT / (k + '.csv'), v, verify) for k, v in tabs.items()}
    require(stamp == check() and (verify or time.time() < END), 'summary provenance or authorization deadline')
    fixed(ROOT / 'summary.json', dict(stamp=stamp, protocol=hashfile(LOCK),
          inputs={r['dataset']: r['accepted'] for r in tabs['receipts']}, outputs=hashes), verify)
    for name, info in hashes.items():
        print(name, info, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--verify', action='store_true')
    summarize(parser.parse_args().verify)

