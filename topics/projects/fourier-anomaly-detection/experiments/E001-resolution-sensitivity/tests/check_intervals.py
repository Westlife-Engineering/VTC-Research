"""Verify the main paired CIs independently from image-level indicators and group counts."""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np

from audit_results import audit, predictions, read, require


def counts(rows, ids, dataset, cat):
    groups = sorted({rows[i]['group'] for i in ids})
    max_ratio = {g: max(rows[i]['mask_pixels']/(rows[i]['width']*rows[i]['height'])
                        for i in ids if rows[i]['group'] == g) for g in groups}
    band = np.array([int(max_ratio[g] > 0) + int(max_ratio[g] >= .0025) for g in groups])
    salt = hashlib.sha256((dataset+'/'+cat).encode()).digest()
    rng = np.random.default_rng([42, int.from_bytes(salt[:8], 'little')])
    draws = np.zeros((2001, len(groups)), dtype=np.int64)
    draws[0] = 1
    for b in range(3):
        n = int((band == b).sum())
        if n:
            draws[1:, band == b] = rng.multinomial(n, np.full(n,1/n), size=2000)
    return draws[:, [groups.index(rows[i]['group']) for i in ids]]


def compare(summary, samples):
    point = samples[0]
    lo, hi = np.quantile(samples[1:], [.025, .975])
    error = np.abs(np.asarray([point, lo, hi]) - [summary['delta'], *summary['ci']])
    require(error.max() < 1e-10 and summary['valid_resamples'] == 2000, point, lo, hi, summary)
    return float(error.max())


def check(stage, data, rows):
    effects = {}
    out = []
    for cat, spec in data['specs'].items():
        ids, ds = spec['queries'], spec['dataset']
        weights = counts(rows, ids, ds, cat)
        pred, _ = predictions(data['jobs'], spec)
        report = read(data['scores']/cat/'class.json')
        tests = {
            'tiny_recall': np.array([rows[i]['tiny'] for i in ids]),
            'fpr': np.array([not rows[i]['label'] for i in ids]),
            'recall': np.array([bool(rows[i]['label']) for i in ids]),
        }
        for branch in ('16','lang'):
            alarm = {}
            for a in 'LMHU':
                key = a+'.M.ref.'+branch
                cal = sorted(pred[key][i] for i in spec['cal'])
                threshold = cal[(95*(len(cal)+1)+99)//100-1]
                alarm[a] = np.array([int(pred[key][i]>threshold) for i in ids])
            for pair in ('H-M','H-U','L-M','U-M'):
                key = branch+'/'+pair
                diff = alarm[pair[0]] - alarm[pair[-1]]
                for metric, keep in tests.items():
                    if not keep.any():
                        continue
                    aspect = weights[:, keep]
                    changes = (aspect @ diff[keep])/aspect.sum(axis=1)
                    err = compare(report['comparisons'][key]['metrics'][metric], changes)
                    effects.setdefault((key,metric), {}).setdefault(ds, []).append(changes)
                    out.append((stage,cat,key,metric,err))
    for (key, metric), populations in effects.items():
        source = data['report']['aggregate'][key]
        by_data = {ds: np.mean(v, axis=0) for ds,v in populations.items()}
        for ds, array in by_data.items():
            out.append((stage, ds, key, metric, compare(source['by_dataset'][ds][metric], array)))
        for mode, arrays in [('equal_dataset',list(by_data.values())),
                             ('equal_class',[a for v in populations.values() for a in v])]:
            out.append((stage, mode, key, metric, compare(source[mode][metric], np.mean(arrays,axis=0))))
    return out


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('campaign', type=Path)
    cli.add_argument('out', type=Path)
    cli.add_argument('--through', choices=['P2b','P3'], default='P3')
    args = cli.parse_args()
    rows, _, stages, _ = audit(args.campaign, args.through)
    with args.out.open('x', encoding='utf-8', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['stage','scope','pair','metric','max_abs_error'])
        for stage, data in stages.items():
            if stage in ('P2b','P3'):
                results = check(stage,data,rows)
                writer.writerows(results)
                print(stage, len(results), 'comparisons', max(v[-1] for v in results), 'max error')
